`timescale 1ns/1ps
// yolo_core fed by flash_stream and the flash model; image.hex in, result.hex out.
module tb;
    parameter FLASH_BYTES = 16384;
    parameter IMAGE_BYTES = 192;
    parameter AW = 15;
    parameter MODE = 2;                     // flash read: 1 dual, 2 quad
    reg clk = 0, rst = 1;
    always #20 clk = ~clk;
    wire cs_n, sck, io0_o, io0_oe, io0, io1, io2, io3;
    assign io0 = io0_oe ? io0_o : 1'bz;
    wire f_start, f_valid, f_ready, busy, done;
    wire [23:0] f_addr, f_len;
    wire [7:0]  f_data, res_data;
    reg         start = 0, img_we = 0;
    reg  [AW-1:0] img_addr = 0, res_addr = 0;
    reg  [7:0]  img_data = 0;
    reg  [7:0]  image [0:IMAGE_BYTES-1];
    integer     k, fd;
    time        t0;
    flash_stream #(.MODE(MODE)) fs (.clk(clk), .rst(rst), .id_start(1'b0), .id(), .id_valid(),
        .start(f_start), .addr(f_addr), .len(f_len), .data(f_data), .valid(f_valid), .ready(f_ready), .busy(),
        .cs_n(cs_n), .sck(sck), .io0_o(io0_o), .io0_oe(io0_oe), .io0_i(io0), .io1_i(io1), .io2_i(io2), .io3_i(io3));
    spiflash_model #(.BYTES(FLASH_BYTES)) flash (.cs_n(cs_n), .sck(sck), .io0(io0), .io1(io1), .io2(io2), .io3(io3));
    yolo_core #(.AW(AW)) core (.clk(clk), .rst(rst), .start(start), .busy(busy), .done(done),
        .f_start(f_start), .f_addr(f_addr), .f_len(f_len), .f_data(f_data), .f_valid(f_valid), .f_ready(f_ready),
        .img_we(img_we), .img_addr(img_addr), .img_data(img_data), .res_addr(res_addr), .res_data(res_data));
    initial begin
        $readmemh("image.hex", image);
        repeat (100) @(posedge clk); rst = 0; repeat (100) @(posedge clk);
        for (k = 0; k < IMAGE_BYTES; k = k + 1) begin
            @(negedge clk); img_we = 1; img_addr = k; img_data = image[k];
        end
        @(negedge clk); img_we = 0; start = 1; t0 = $time;
        @(negedge clk); start = 0;
        wait (done);
        $display("CYCLES %0d", ($time - t0) / 40);
        fd = $fopen("result.hex", "w");
        for (k = 0; k < core.RESULT_LEN; k = k + 1) begin
            @(negedge clk); res_addr = k; @(negedge clk); $fdisplay(fd, "%02x", res_data);
        end
        $fclose(fd);
        $finish;
    end
endmodule
