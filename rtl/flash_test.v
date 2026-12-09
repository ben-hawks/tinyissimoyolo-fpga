// Flash test: read the JEDEC ID, then stream LEN bytes from ADDR, and report
// "FLASH ID=xxxxxx LEN=xxxxxx CRC=xxxxxxxx CYC=xxxxxxxx" over UART about once a second.
// CRC is zlib CRC-32 of the bytes read; CYC is system clock cycles the read took.
module flash_test #(
    parameter [23:0] ADDR = 24'h200000,
    parameter [23:0] LEN  = 24'd421632,
    parameter [23:0] EXPECT_ID = 24'hEF4017,     // W25Q64JV
    parameter MODE = 1,
    parameter UART_DIV = 217,
    parameter REPORT_CYCLES = 25_000_000
) (
    input  wire clk,
    input  wire rst,
    output wire cs_n, sck, io0_o, io0_oe,
    input  wire io0_i, io1_i, io2_i, io3_i,
    output wire uart_tx,
    output reg  done,
    output wire id_ok,
    output reg  [31:0] crc,
    output reg  [31:0] cycles
);
    `include "hex.vh"
    reg         id_start, start;
    wire [23:0] id;
    wire        id_valid, valid, busy;
    wire [7:0]  data;
    reg  [23:0] id_r;
    reg  [1:0]  st;
    reg  [23:0] count;
    wire [31:0] crc_next;

    flash_stream #(.MODE(MODE)) fs (.clk(clk), .rst(rst), .id_start(id_start), .id(id), .id_valid(id_valid),
        .start(start), .addr(ADDR), .len(LEN), .data(data), .valid(valid), .ready(1'b1), .busy(busy),
        .cs_n(cs_n), .sck(sck), .io0_o(io0_o), .io0_oe(io0_oe), .io0_i(io0_i), .io1_i(io1_i), .io2_i(io2_i), .io3_i(io3_i));
    crc32_byte c (.crc_in(crc), .d(data), .crc_out(crc_next));
    assign id_ok = done && id_r == EXPECT_ID;

    always @(posedge clk) begin
        id_start <= 0; start <= 0;
        if (rst) begin st <= 0; done <= 0; crc <= 32'hFFFFFFFF; cycles <= 0; count <= 0; end
        else case (st)
        0: if (!busy && !id_start) begin id_start <= 1; st <= 1; end
        1: if (id_valid) begin id_r <= id; st <= 2; end
        2: if (!busy && !start) begin start <= 1; st <= 3; end
        3: if (!done) begin
            cycles <= cycles + 1;
            if (valid) begin
                crc <= crc_next; count <= count + 1;
                if (count == LEN - 1) begin crc <= ~crc_next; done <= 1; end
            end
        end
        endcase
    end

    reg  [31:0] timer;
    reg         send;
    wire        tx_busy;
    always @(posedge clk) begin
        send <= 0;
        if (rst || !done) timer <= 0;
        else if (timer == REPORT_CYCLES - 1) begin timer <= 0; send <= 1; end
        else timer <= timer + 1;
    end
    uart_msg #(.N(54), .DIV(UART_DIV)) u (.clk(clk), .rst(rst), .send(send), .busy(tx_busy), .tx(uart_tx),
        .msg({"FLASH ID=", hex6(id_r), " LEN=", hex6(LEN), " CRC=", hex8(crc), " CYC=", hex8(cycles), 8'h0D, 8'h0A}));
endmodule
