// Synthesis wrapper for area and timing only: core plus flash reader, with the image and
// result ports registered behind a few pins. Not a usable board design.
module yolo_synth_top #(parameter AW = 15) (
    input  wire clk, input wire rst, input wire start,
    output wire flash_cs_n, output wire flash_sck, inout wire flash_io0, input wire flash_io1,
    input  wire flash_io2, input wire flash_io3,                // quad-output read
    input  wire img_we, input wire sdi, output reg sdo, output wire done
);
    wire f_start, f_valid, f_ready, io0_o, io0_oe, busy;
    wire [23:0] f_addr, f_len;
    wire [7:0]  f_data, res_data;
    reg  [AW+7:0] sh;
    always @(posedge clk) begin sh <= {sh[AW+6:0], sdi}; sdo <= ^res_data; end
    assign flash_io0 = io0_oe ? io0_o : 1'bz;
    flash_stream #(.MODE(2)) fs (.clk(clk), .rst(rst), .id_start(1'b0), .id(), .id_valid(), .start(f_start), .addr(f_addr),
        .len(f_len), .data(f_data), .valid(f_valid), .ready(f_ready), .busy(), .cs_n(flash_cs_n), .sck(flash_sck),
        .io0_o(io0_o), .io0_oe(io0_oe), .io0_i(flash_io0), .io1_i(flash_io1), .io2_i(flash_io2), .io3_i(flash_io3));
    yolo_core #(.AW(AW)) core (.clk(clk), .rst(rst), .start(start), .busy(busy), .done(done), .f_start(f_start), .f_addr(f_addr),
        .f_len(f_len), .f_data(f_data), .f_valid(f_valid), .f_ready(f_ready), .img_we(img_we), .img_addr(sh[AW+7:8]),
        .img_data(sh[7:0]), .res_addr(sh[AW+7:8]), .res_data(res_data));
endmodule
