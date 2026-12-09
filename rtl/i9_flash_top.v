// Colorlight i9 v7.2: flash test on the on-board W25Q64JV. Report on UART, status on LED D2.
// LED: slow blink = read finished and JEDEC ID as expected; fast blink = finished, wrong ID.
module i9_flash_top #(parameter [23:0] ADDR = 24'h200000, parameter [23:0] LEN = 24'd421632) (
    input  wire clk_i,          // 25 MHz
    output wire flash_cs_n,
    inout  wire flash_mosi,     // IO0
    input  wire flash_miso,     // IO1
    output wire uart_tx,
    output wire led
);
    reg [15:0] por = 0;
    wire rst = !por[15];
    always @(posedge clk_i) if (rst) por <= por + 1;

    wire sck, io0_o, io0_oe, done, id_ok;
    assign flash_mosi = io0_oe ? io0_o : 1'bz;
    USRMCLK mclk (.USRMCLKI(sck), .USRMCLKTS(1'b0));   // the flash clock is the dedicated MCLK pin
    flash_test #(.ADDR(ADDR), .LEN(LEN)) t (.clk(clk_i), .rst(rst), .cs_n(flash_cs_n), .sck(sck),
        .io0_o(io0_o), .io0_oe(io0_oe), .io0_i(flash_mosi), .io1_i(flash_miso), .io2_i(1'b1), .io3_i(1'b1),
        .uart_tx(uart_tx), .done(done), .id_ok(id_ok), .crc(), .cycles());

    reg [24:0] blink;
    always @(posedge clk_i) blink <= blink + 1;
    assign led = done ? (id_ok ? blink[24] : blink[21]) : 1'b1;
endmodule
