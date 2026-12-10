// Time-multiplexed CNN engine. Arithmetic, memory layout and flash format are defined by
// model.py; the layer table comes from the generated layers.vh on the include path.
//
// Per layer, per group of P output channels: for every output pixel walk the taps (one
// feature-map byte per cycle against P weights), shift, clamp, 2x2 max-pool if the layer pools,
// and write P bytes. Feature maps ping-pong between two byte RAMs: A holds the input image,
// layer 0 writes B.
// Weights and biases: a loader reads the flash stream into one of two filter banks while the
// compute side works from the other, so loading group g+1 overlaps computing group g (also
// across layer boundaries). Each bank holds one group's weights, biases and the layer's shift.
module ram_sp #(parameter AW = 15, parameter DW = 8, parameter DEPTH = 1 << AW) (
    input wire clk, input wire we, input wire [AW-1:0] addr, input wire [DW-1:0] din, output reg [DW-1:0] dout);
    reg [DW-1:0] mem [0:DEPTH-1];
    always @(posedge clk) begin
        if (we) mem[addr] <= din;
        dout <= mem[addr];
    end
endmodule

// Simple dual-port RAM: one write port, one read port, same clock.
module ram_sdp #(parameter AW = 12, parameter DW = 8, parameter DEPTH = 1 << AW) (
    input wire clk, input wire we, input wire [AW-1:0] waddr, input wire [DW-1:0] din,
    input wire [AW-1:0] raddr, output reg [DW-1:0] dout);
    reg [DW-1:0] mem [0:DEPTH-1];
    always @(posedge clk) begin
        if (we) mem[waddr] <= din;
        dout <= mem[raddr];
    end
endmodule

module yolo_core #(parameter P = 16, parameter AW = 15, parameter FAW = 11, parameter [23:0] FLASH_ADDR = 0) (
    input  wire          clk,
    input  wire          rst,
    input  wire          start,       // pulse while idle
    output wire          busy,
    output reg           done,        // set when a result is ready, cleared by start
    // flash byte stream (flash_stream.v)
    output reg           f_start,
    output wire [23:0]   f_addr,
    output wire [23:0]   f_len,
    input  wire [7:0]    f_data,
    input  wire          f_valid,
    output wire          f_ready,
    // image load, while idle
    input  wire          img_we,
    input  wire [AW-1:0] img_addr,
    input  wire [7:0]    img_data,
    // result read, while idle (data one cycle after address)
    input  wire [AW-1:0] res_addr,
    output wire [7:0]    res_data
);
    `include "layers.vh"
    localparam S_IDLE = 0, S_CFG = 1, S_WAITW = 2, S_PIX = 5, S_MAC = 6,
               S_DRAIN = 7, S_POST = 8, S_WRITE = 9, S_GROUP = 10;
    localparam LD_IDLE = 0, LD_CFG = 1, LD_SHIFT = 2, LD_WAIT = 3, LD_W = 4, LD_B = 5;
    reg [3:0]  st;
    reg [3:0]  l;
    reg        src_b;                        // 1: read B, write A
    reg [15:0] cin, cout, h, w, hw, nt, ho, wo, howo;
    reg        k3, pool, last;
    reg [4:0]  shift;
    reg [15:0] g_end;                        // output channels finished after this group
    reg [AW-1:0] ocg_base;                   // output address of this group's first channel
    reg [15:0] t, ic, py, px, y, x;
    reg [1:0]  ky, kx, sub;
    reg        cb;                           // filter bank the compute side reads
    reg [2:0]  drain;
    reg [7:0]  j;
    reg [AW-1:0] ic_base, waddr;
    // loader
    reg [2:0]  lst;
    reg [3:0]  ll;
    reg [15:0] lnt, lcout, lg_end, lt;
    reg [7:0]  lj;
    reg [1:0]  lbc;
    reg        lbank;                        // filter bank the loader fills
    reg [1:0]  full;                         // bank holds a complete group not yet computed
    reg [4:0]  lshift;
    reg [4:0]  shiftb [0:1];
    reg [P*8-1:0] wword;
    reg [31:0] bword;
    reg signed [31:0] biasb [0:2*P-1];       // bank b, channel i at b*P + i
    reg signed [31:0] acc  [0:P-1];
    reg signed [16:0] prod [0:P-1];
    reg [7:0]  pmax [0:P-1];
    reg        v1, v2, v3, v4, inb0, inb1, inb2;
    reg [AW-1:0] src_addr_r;                 // tap address, registered before the RAM
    reg [7:0]  xd;                           // feature-map byte, registered after the RAM
    reg [P*8-1:0] wd, wd2;                   // the matching weights, delayed to stay aligned
    integer    i, m;

    assign busy    = st != S_IDLE;
    assign f_addr  = FLASH_ADDR;
    assign f_len   = TOTAL_LEN;
    assign f_ready = lst == LD_SHIFT || lst == LD_W || lst == LD_B;

    // Tap position in the input map; out-of-range taps are zero padding.
    wire signed [16:0] yy = $signed({1'b0, y}) + $signed({15'b0, ky}) - (k3 ? 17'sd1 : 17'sd0);
    wire signed [16:0] xx = $signed({1'b0, x}) + $signed({15'b0, kx}) - (k3 ? 17'sd1 : 17'sd0);
    wire inb = yy >= 0 && yy < $signed({1'b0, h}) && xx >= 0 && xx < $signed({1'b0, w});
    wire [AW-1:0] src_addr = ic_base + yy[7:0] * w[7:0] + xx[AW-1:0];

    wire [P*8-1:0] wword_next = {f_data, wword[P*8-1:8]};
    wire           filt_we    = lst == LD_W && f_valid && lj == P - 1;
    wire [P*8-1:0] filt_dout;
    ram_sdp #(.AW(FAW + 1), .DW(P*8)) filt (.clk(clk), .we(filt_we), .waddr({lbank, lt[FAW-1:0]}), .din(wword_next),
                                           .raddr({cb, t[FAW-1:0]}), .dout(filt_dout));

    wire          dst_we = st == S_WRITE;
    wire [7:0]    a_dout, b_dout;
    wire [7:0]    src_dout = src_b ? b_dout : a_dout;
    wire [AW-1:0] a_addr = busy ? (src_b ? waddr : src_addr_r) : (img_we ? img_addr : res_addr);
    wire [AW-1:0] b_addr = busy ? (src_b ? src_addr_r : waddr) : res_addr;
    ram_sp #(.AW(AW), .DEPTH(BUF_A_BYTES)) buf_a (.clk(clk), .we(busy ? (src_b && dst_we) : img_we), .addr(a_addr),
                             .din(busy ? pmax[j[3:0]] : img_data), .dout(a_dout));
    ram_sp #(.AW(AW), .DEPTH(BUF_B_BYTES)) buf_b (.clk(clk), .we(busy && !src_b && dst_we), .addr(b_addr), .din(pmax[j[3:0]]), .dout(b_dout));
    assign res_data = RESULT_IN_B ? b_dout : a_dout;

    function [7:0] post(input signed [31:0] a, input [4:0] sh, input is_last);
        reg signed [31:0] v;
        begin
            v = a >>> sh;
            if (is_last) post = v > 127 ? 8'd127 : v < -128 ? 8'h80 : v[7:0];
            else         post = v > 255 ? 8'd255 : v < 0 ? 8'd0 : v[7:0];
        end
    endfunction

    // Multiply-accumulate pipeline, one tap per clock:
    //   S_MAC: tap address computed; filter RAM addressed by t
    //   +1: tap address registered and presented to the feature-map RAM; filter RAM data out
    //   +2: feature-map RAM data out
    //   +3: data and (twice-delayed) weights registered; product computed
    //   +4: product registered; accumulated
    // The address register keeps the tap arithmetic out of the RAMs' address and write-enable
    // decode, and the data register keeps the read multiplexer (one input per block RAM of the
    // buffer) out of the multiplier's path.
    always @(posedge clk) begin
        src_addr_r <= src_addr;
        v1 <= st == S_MAC; v2 <= v1; v3 <= v2; v4 <= v3;
        inb0 <= inb; inb1 <= inb0; inb2 <= inb1;
        xd <= src_dout; wd <= filt_dout; wd2 <= wd;
        for (i = 0; i < P; i = i + 1) begin
            prod[i] <= inb2 ? $signed({1'b0, xd}) * $signed(wd2[8*i +: 8]) : 17'sd0;
            if (st == S_PIX) acc[i] <= biasb[cb * P + i];
            else if (v4) acc[i] <= acc[i] + prod[i];
        end
    end

    // Loader: walks the flash stream (per layer: shift byte; per group: nt words of P weights,
    // then P 32-bit biases) and fills the free bank. The compute side frees a bank in S_GROUP.
    always @(posedge clk) begin
        if (st == S_GROUP) full[cb] <= 0;
        if (rst) begin lst <= LD_IDLE; full <= 0; end
        else case (lst)
        LD_IDLE: if (st == S_IDLE && start) begin ll <= 0; lbank <= 0; full <= 0; lst <= LD_CFG; end
        LD_CFG: begin lnt <= L_NT(ll); lcout <= L_COUT(ll); lg_end <= P; lst <= LD_SHIFT; end
        LD_SHIFT: if (f_valid) begin lshift <= f_data[4:0]; lst <= LD_WAIT; end
        LD_WAIT: if (!full[lbank]) begin lt <= 0; lj <= 0; lst <= LD_W; end
        LD_W: if (f_valid) begin
            wword <= wword_next;
            if (lj == P - 1) begin
                lj <= 0; lt <= lt + 1;
                if (lt == lnt - 1) begin lbc <= 0; lst <= LD_B; end
            end else lj <= lj + 1;
        end
        LD_B: if (f_valid) begin
            bword <= {f_data, bword[31:8]}; lbc <= lbc + 1;
            if (lbc == 3) begin
                biasb[lbank * P + lj] <= {f_data, bword[31:8]};
                if (lj == P - 1) begin
                    full[lbank] <= 1; shiftb[lbank] <= lshift; lbank <= ~lbank;
                    if (lg_end != lcout) begin lg_end <= lg_end + P; lst <= LD_WAIT; end
                    else if (ll == NL - 1) lst <= LD_IDLE;
                    else begin ll <= ll + 1; lst <= LD_CFG; end
                end else lj <= lj + 1;
            end
        end
        default: lst <= LD_IDLE;
        endcase
    end

    always @(posedge clk) begin
        f_start <= 0;
        if (rst) begin st <= S_IDLE; done <= 0; end
        else case (st)
        S_IDLE: if (start) begin l <= 0; src_b <= 0; cb <= 0; f_start <= 1; done <= 0; st <= S_CFG; end
        S_CFG: begin
            cin <= L_CIN(l); cout <= L_COUT(l); h <= L_H(l); w <= L_W(l); k3 <= L_K(l) == 3;
            pool <= L_POOL(l) != 0; last <= L_LAST(l) != 0; hw <= L_HW(l); nt <= L_NT(l);
            ho <= L_HO(l); wo <= L_WO(l); howo <= L_HOWO(l);
            g_end <= P; ocg_base <= 0; st <= S_WAITW;
        end
        S_WAITW: if (full[cb]) begin shift <= shiftb[cb]; py <= 0; px <= 0; sub <= 0; st <= S_PIX; end
        S_PIX: begin
            y <= pool ? {py[14:0], sub[1]} : py;
            x <= pool ? {px[14:0], sub[0]} : px;
            t <= 0; ic <= 0; ky <= 0; kx <= 0; ic_base <= 0; st <= S_MAC;
        end
        S_MAC: begin
            t <= t + 1;
            if (k3 && kx != 2) kx <= kx + 1;
            else begin
                kx <= 0;
                if (k3 && ky != 2) ky <= ky + 1;
                else begin ky <= 0; ic <= ic + 1; ic_base <= ic_base + hw[AW-1:0]; end
            end
            if (t == nt - 1) begin drain <= 4; st <= S_DRAIN; end
        end
        S_DRAIN: begin drain <= drain - 1; if (drain == 1) st <= S_POST; end
        S_POST: begin
            for (m = 0; m < P; m = m + 1)
                if (!pool || sub == 0 || post(acc[m], shift, last) > pmax[m]) pmax[m] <= post(acc[m], shift, last);
            if (pool && sub != 3) begin sub <= sub + 1; st <= S_PIX; end
            else begin j <= 0; waddr <= ocg_base + py[7:0] * wo[7:0] + px[AW-1:0]; st <= S_WRITE; end
        end
        S_WRITE: begin
            waddr <= waddr + howo[AW-1:0]; j <= j + 1;
            if (j == P - 1) begin
                sub <= 0; st <= S_PIX;
                if (px == wo - 1) begin
                    px <= 0;
                    if (py == ho - 1) st <= S_GROUP; else py <= py + 1;
                end else px <= px + 1;
            end
        end
        S_GROUP: begin                       // frees bank cb (loader block)
            cb <= ~cb;
            if (g_end == cout) begin
                if (l == NL - 1) begin done <= 1; st <= S_IDLE; end
                else begin l <= l + 1; src_b <= ~src_b; st <= S_CFG; end
            end else begin
                g_end <= g_end + P; ocg_base <= ocg_base + P * howo[AW-1:0];
                st <= S_WAITW;
            end
        end
        default: st <= S_IDLE;
        endcase
    end
endmodule
