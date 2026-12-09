`timescale 1ns/1ps
module tb;
    parameter MODE = 1;
    `include "tb_common.vh"
    wire cs_n, sck, io0_o, io0_oe, done, id_ok;
    wire io0, io1, io2, io3;
    wire [31:0] crc, cycles;
    assign io0 = io0_oe ? io0_o : 1'bz;
    flash_test #(.ADDR(24'h000100), .LEN(24'd1000), .MODE(MODE), .UART_DIV(UART_DIV), .REPORT_CYCLES(3000)) dut (
        .clk(clk), .rst(rst), .cs_n(cs_n), .sck(sck), .io0_o(io0_o), .io0_oe(io0_oe), .io0_i(io0), .io1_i(io1), .io2_i(io2), .io3_i(io3),
        .uart_tx(uart_tx), .done(done), .id_ok(id_ok), .crc(crc), .cycles(cycles));
    spiflash_model flash (.cs_n(cs_n), .sck(sck), .io0(io0), .io1(io1), .io2(io2), .io3(io3));
    initial begin
        wait (done); #600_000;
        $display("RESULT id_ok=%0d crc=%08x cycles=%0d", id_ok, crc, cycles);
        $finish;
    end
    initial begin #200_000_000; $display("TIMEOUT"); $finish; end
endmodule
