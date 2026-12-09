// Colorlight i9 v7.2 + extension board: test of an external QSPI PSRAM wired to header P2.
// LED: slow blink = finished with no errors; fast blink = finished with errors.
module i9_psram_top #(parameter [24:0] BYTES = 25'h800000) (
    input  wire clk_i,          // 25 MHz
    output wire psram_ce_n,
    output wire psram_sck,
    inout  wire [3:0] psram_dq,
    output wire uart_tx,
    output wire led
);
    reg [15:0] por = 0;
    wire rst = !por[15];
    always @(posedge clk_i) if (rst) por <= por + 1;

    wire [3:0]  dq_o;
    wire        dq_oe, done;
    wire [31:0] errors;
    assign psram_dq = dq_oe ? dq_o : 4'bz;
    psram_test #(.BYTES(BYTES)) t (.clk(clk_i), .rst(rst), .ce_n(psram_ce_n), .sck(psram_sck),
        .dq_o(dq_o), .dq_oe(dq_oe), .dq_i(psram_dq), .uart_tx(uart_tx), .done(done), .errors(errors), .cycles());

    reg [24:0] blink;
    always @(posedge clk_i) blink <= blink + 1;
    assign led = done ? (errors == 0 ? blink[24] : blink[21]) : 1'b1;
endmodule
