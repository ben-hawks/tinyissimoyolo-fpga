// Colorlight i9 v7.2 + extension board: flash test on an external QSPI NOR flash breakout wired
// to header P2, in quad-output mode. Same report and LED behaviour as i9_flash_top.
module i9_extflash_top #(parameter [23:0] ADDR = 24'h000000, parameter [23:0] LEN = 24'd421632,
                         parameter [23:0] EXPECT_ID = 24'hEF4018, parameter MODE = 2) (   // W25Q128JV
    input  wire clk_i,
    output wire xflash_cs_n,
    output wire xflash_sck,
    inout  wire [3:0] xflash_io,
    output wire uart_tx,
    output wire led
);
    reg [15:0] por = 0;
    wire rst = !por[15];
    always @(posedge clk_i) if (rst) por <= por + 1;

    wire io0_o, io0_oe, done, id_ok;
    assign xflash_io[0]   = io0_oe ? io0_o : 1'bz;
    assign xflash_io[1]   = 1'bz;
    // IO2 and IO3 are WP# and HOLD# until a quad read is in its data phase; hold them high otherwise.
    assign xflash_io[3:2] = (MODE == 2) ? 2'bzz : 2'b11;
    flash_test #(.ADDR(ADDR), .LEN(LEN), .EXPECT_ID(EXPECT_ID), .MODE(MODE)) t (.clk(clk_i), .rst(rst),
        .cs_n(xflash_cs_n), .sck(xflash_sck), .io0_o(io0_o), .io0_oe(io0_oe),
        .io0_i(xflash_io[0]), .io1_i(xflash_io[1]), .io2_i(xflash_io[2]), .io3_i(xflash_io[3]),
        .uart_tx(uart_tx), .done(done), .id_ok(id_ok), .crc(), .cycles());

    reg [24:0] blink;
    always @(posedge clk_i) blink <= blink + 1;
    assign led = done ? (id_ok ? blink[24] : blink[21]) : 1'b1;
endmodule
