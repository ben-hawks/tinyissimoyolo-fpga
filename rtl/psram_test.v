// PSRAM test: write BYTES bytes of an address-dependent pattern, read them back, and report
// "PSRAM BYTES=xxxxxx ERR=xxxxxxxx CYC=xxxxxxxx" over UART about once a second.
// CYC is system clock cycles for the write and read passes together.
module psram_test #(
    parameter [24:0] BYTES = 25'h800000,       // 8 MB; must be a multiple of BURST
    parameter [5:0]  BURST = 6'd32,
    parameter UART_DIV = 217,
    parameter REPORT_CYCLES = 25_000_000,
    parameter PWR_CYCLES = 5000, parameter RST_CYCLES = 2500
) (
    input  wire clk,
    input  wire rst,
    output wire ce_n, sck,
    output wire [3:0] dq_o,
    output wire dq_oe,
    input  wire [3:0] dq_i,
    output wire uart_tx,
    output reg  done,
    output reg  [31:0] errors,
    output reg  [31:0] cycles
);
    `include "hex.vh"
    function [7:0] pattern(input [23:0] i);
        pattern = i[7:0] ^ i[15:8] ^ {i[18:16], i[23:19]} ^ 8'h5A;
    endfunction

    wire        ready, wnext, rvalid, pdone;
    wire [7:0]  rdata;
    reg         req, wr;
    reg  [24:0] addr;       // next burst address
    reg  [23:0] bc;         // byte counter within the pass
    reg  [1:0]  st;

    psram_qspi #(.PWR_CYCLES(PWR_CYCLES), .RST_CYCLES(RST_CYCLES)) p (.clk(clk), .rst(rst), .ready(ready),
        .req(req), .wr(wr), .addr(addr[23:0]), .len(BURST), .wdata(pattern(bc)), .wnext(wnext),
        .rdata(rdata), .rvalid(rvalid), .done(pdone),
        .ce_n(ce_n), .sck(sck), .dq_o(dq_o), .dq_oe(dq_oe), .dq_i(dq_i));

    always @(posedge clk) begin
        req <= 0;
        if (rst) begin st <= 0; wr <= 1; addr <= 0; bc <= 0; done <= 0; errors <= 0; cycles <= 0; end
        else if (!done) begin
            cycles <= cycles + 1;
            if (wnext) bc <= bc + 1;
            if (rvalid) begin bc <= bc + 1; if (rdata != pattern(bc)) errors <= errors + 1; end
            case (st)
            0: if (ready && !req) begin req <= 1; st <= 1; end
            1: if (pdone) begin
                addr <= addr + BURST;
                if (addr + BURST == BYTES) begin
                    addr <= 0; bc <= 0;
                    if (wr) begin wr <= 0; st <= 0; end else done <= 1;
                end else st <= 0;
            end
            endcase
        end
    end

    reg  [31:0] timer;
    reg         send;
    always @(posedge clk) begin
        send <= 0;
        if (rst || !done) timer <= 0;
        else if (timer == REPORT_CYCLES - 1) begin timer <= 0; send <= 1; end
        else timer <= timer + 1;
    end
    uart_msg #(.N(46), .DIV(UART_DIV)) u (.clk(clk), .rst(rst), .send(send), .busy(), .tx(uart_tx),
        .msg({"PSRAM BYTES=", hex6(BYTES[23:0]), " ERR=", hex8(errors), " CYC=", hex8(cycles), 8'h0D, 8'h0A}));
endmodule
