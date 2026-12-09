`timescale 1ns/1ps
module tb;
    parameter FAULT = 0;                   // 1: corrupt one stored byte, to check that errors are caught
    `include "tb_common.vh"
    wire ce_n, sck, dq_oe, done;
    wire [3:0] dq_o, dq;
    wire [31:0] errors, cycles;
    assign dq = dq_oe ? dq_o : 4'bz;
    psram_test #(.BYTES(25'd4096), .UART_DIV(UART_DIV), .REPORT_CYCLES(3000)) dut (
        .clk(clk), .rst(rst), .ce_n(ce_n), .sck(sck), .dq_o(dq_o), .dq_oe(dq_oe), .dq_i(dq),
        .uart_tx(uart_tx), .done(done), .errors(errors), .cycles(cycles));
    psram_model ram (.ce_n(ce_n), .sck(sck), .dq(dq));
    if (FAULT) initial begin wait (dut.wr == 0); ram.mem[1234] = ~ram.mem[1234]; end
    initial begin
        wait (done); #600_000;
        $display("RESULT errors=%0d cycles=%0d model_violations=%0d", errors, cycles, ram.violations);
        $finish;
    end
    initial begin #400_000_000; $display("TIMEOUT"); $finish; end
endmodule
