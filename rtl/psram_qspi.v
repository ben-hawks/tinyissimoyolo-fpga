// Quad-SPI PSRAM (APS6404L / IS66WVS style), SPI-mode commands with quad address and data:
//   reset 0x66, 0x99; Quad Write 0x38; Fast Quad Read 0xEB with 6 wait clocks. SCK = clk/2.
// One request moves 1..63 bytes. Keep bursts short: these parts limit how long CE# may
// stay low (tCEM, 8 us on the APS6404L).
// Write: `wdata` must hold the current byte; `wnext` pulses when it has been taken.
// Read: bytes arrive on rdata with rvalid. `done` pulses at the end of either.
module psram_qspi #(parameter PWR_CYCLES = 5000, parameter RST_CYCLES = 2500) (
    input  wire        clk,
    input  wire        rst,
    output reg         ready,
    input  wire        req,
    input  wire        wr,
    input  wire [23:0] addr,
    input  wire [5:0]  len,
    input  wire [7:0]  wdata,
    output reg         wnext,
    output reg  [7:0]  rdata,
    output reg         rvalid,
    output reg         done,
    output reg         ce_n,
    output reg         sck,
    output reg  [3:0]  dq_o,
    output reg         dq_oe,
    input  wire [3:0]  dq_i
);
    localparam S_WAIT = 0, S_IDLE = 1, S_CMD = 2, S_ADDR = 3, S_DUMMY = 4, S_W = 5, S_R = 6, S_END = 7;
    reg [2:0]  st;
    reg [15:0] cnt;
    reg [1:0]  init;      // 0: power-up wait, 1: sent 0x66, 2: sent 0x99, 3: running
    reg [7:0]  sh;
    reg [3:0]  n;
    reg [23:0] a;
    reg [5:0]  l;
    reg        wr_r, nib;

    task send_cmd(input [7:0] c);
        begin sh <= c; n <= 8; ce_n <= 0; dq_oe <= 1; dq_o <= {3'b0, c[7]}; st <= S_CMD; end
    endtask

    always @(posedge clk) begin
        wnext <= 0; rvalid <= 0; done <= 0;
        if (rst) begin
            st <= S_WAIT; cnt <= PWR_CYCLES; init <= 0; ce_n <= 1; sck <= 0; dq_oe <= 0; dq_o <= 0; ready <= 0;
        end else case (st)
        S_WAIT: if (cnt != 0) cnt <= cnt - 1; else begin
            if (init == 0) begin init <= 1; send_cmd(8'h66); end
            else if (init == 1) begin init <= 2; send_cmd(8'h99); end
            else begin init <= 3; st <= S_IDLE; end
        end
        S_IDLE: begin
            ready <= 1;
            if (req && ready && len != 0) begin
                ready <= 0; wr_r <= wr; a <= addr; l <= len; nib <= 0;
                send_cmd(wr ? 8'h38 : 8'hEB);
            end
        end
        S_CMD: if (!sck) sck <= 1; else begin
            sck <= 0; sh <= {sh[6:0], 1'b0}; dq_o <= {3'b0, sh[6]}; n <= n - 1;
            if (n == 1) begin
                if (init != 3) begin ce_n <= 1; dq_oe <= 0; cnt <= (init == 2) ? RST_CYCLES : 4; st <= S_WAIT; end
                else begin st <= S_ADDR; n <= 6; dq_o <= a[23:20]; a <= {a[19:0], 4'b0}; end
            end
        end
        S_ADDR: if (!sck) sck <= 1; else begin
            sck <= 0; dq_o <= a[23:20]; a <= {a[19:0], 4'b0}; n <= n - 1;
            if (n == 1) begin
                if (wr_r) begin st <= S_W; dq_o <= wdata[7:4]; end
                else begin st <= S_DUMMY; n <= 6; dq_oe <= 0; end
            end
        end
        S_DUMMY: if (!sck) sck <= 1; else begin
            sck <= 0; n <= n - 1;
            if (n == 1) st <= S_R;
        end
        S_W: if (!sck) sck <= 1; else begin
            sck <= 0; nib <= ~nib;
            if (!nib) begin dq_o <= wdata[3:0]; wnext <= 1; end
            else begin
                l <= l - 1; dq_o <= wdata[7:4];
                if (l == 1) st <= S_END;
            end
        end
        S_R: if (!sck) begin
            sck <= 1; rdata <= {rdata[3:0], dq_i}; nib <= ~nib;
            if (nib) begin rvalid <= 1; l <= l - 1; end
        end else begin
            sck <= 0;
            if (l == 0) st <= S_END;
        end
        S_END: begin ce_n <= 1; dq_oe <= 0; done <= 1; cnt <= 2; st <= S_WAIT; end
        endcase
    end
endmodule
