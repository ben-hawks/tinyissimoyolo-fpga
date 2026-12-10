// Sequential SPI NOR flash reader. SCK = clk/2.
// MODE 0: plain Read (0x03), 1 bit per clock.
// MODE 1: Dual Output Fast Read (0x3B), 2 bits per clock on IO0 (DI) and IO1 (DO); needs only
//         the four standard SPI pins.
// MODE 2: Quad Output Fast Read (0x6B), 4 bits per clock on IO0-IO3; needs WP#/IO2 and HOLD#/IO3
//         wired and the flash's quad-enable bit set (factory-set on W25Q...JV-IQ parts).
// Bytes come out on data/valid and are held until ready. The next byte is shifted in meanwhile;
// SCK pauses only when that one is complete and the previous byte has still not been taken.
// Streaming into a consumer that is always ready: 16, 8 or 4 clocks per byte for MODE 0, 1, 2.
module flash_stream #(parameter MODE = 1, parameter INIT_CLOCKS = 32) (
    input  wire        clk,
    input  wire        rst,
    input  wire        id_start,     // pulse: read the 3-byte JEDEC ID (0x9F)
    output reg  [23:0] id,
    output reg         id_valid,
    input  wire        start,        // pulse: read len bytes from addr
    input  wire [23:0] addr,
    input  wire [23:0] len,
    output reg  [7:0]  data,
    output reg         valid,
    input  wire        ready,
    output reg         busy,
    output reg         cs_n,
    output reg         sck,
    output reg         io0_o,
    output reg         io0_oe,
    input  wire        io0_i,
    input  wire        io1_i,
    input  wire        io2_i,
    input  wire        io3_i
);
    localparam S_INIT = 0, S_IDLE = 1, S_OUT = 2, S_DUMMY = 3, S_IN = 4, S_END = 5;
    reg [2:0]  st;
    reg [39:0] sh;
    reg [6:0]  n;
    reg        op_id;
    reg [23:0] rem;
    reg [7:0]  inb;
    reg [3:0]  bitc;
    wire [1:0] mode = op_id ? 2'd0 : MODE;
    wire       fast = mode != 0;             // fast-read opcodes have 8 dummy clocks
    wire [7:0] inb_next = mode == 2 ? {inb[3:0], io3_i, io2_i, io1_i, io0_i} :
                          mode == 1 ? {inb[5:0], io1_i, io0_i} : {inb[6:0], io1_i};

    always @(posedge clk) begin
        id_valid <= 0;
        if (valid && ready) valid <= 0;          // taken; a new byte below overrides this
        if (rst) begin
            st <= S_INIT; n <= INIT_CLOCKS; cs_n <= 1; sck <= 0; io0_oe <= 0; io0_o <= 0;
            valid <= 0; busy <= 1; bitc <= 0;
        end else case (st)
        // Clocks with CS high: the ECP5 swallows the first user clocks on MCLK after configuration.
        S_INIT: if (!sck) sck <= 1; else begin
            sck <= 0; n <= n - 1;
            if (n == 1) begin st <= S_IDLE; busy <= 0; end
        end
        S_IDLE: begin
            cs_n <= 1; sck <= 0; io0_oe <= 0; bitc <= 0;
            if (id_start) begin
                sh <= {8'h9F, 32'b0}; n <= 8; op_id <= 1; rem <= 3;
                cs_n <= 0; io0_oe <= 1; io0_o <= 1; busy <= 1; st <= S_OUT;
            end else if (start && len != 0) begin
                sh <= {MODE == 2 ? 8'h6B : MODE == 1 ? 8'h3B : 8'h03, addr, 8'b0}; n <= 32; op_id <= 0; rem <= len;
                cs_n <= 0; io0_oe <= 1; io0_o <= 0; busy <= 1; st <= S_OUT;   // both opcodes start with 0
            end
        end
        S_OUT: if (!sck) sck <= 1; else begin
            sck <= 0; sh <= sh << 1; io0_o <= sh[38]; n <= n - 1;
            if (n == 1) begin
                io0_oe <= 0;
                if (fast) begin st <= S_DUMMY; n <= 8; end else st <= S_IN;
            end
        end
        S_DUMMY: if (!sck) sck <= 1; else begin
            sck <= 0; n <= n - 1;
            if (n == 1) st <= S_IN;
        end
        // A complete byte (bitc == 8) waits with SCK low until the output register is free.
        S_IN: if (!sck && bitc != 8) begin
            sck <= 1; inb <= inb_next; bitc <= bitc + (mode == 2 ? 4 : mode == 1 ? 2 : 1);
        end else begin
            sck <= 0;
            if (bitc == 8) begin
                if (op_id) begin
                    bitc <= 0; rem <= rem - 1; id <= {id[15:0], inb};
                    if (rem == 1) begin id_valid <= 1; st <= S_END; end
                end else if (!valid || ready) begin
                    bitc <= 0; rem <= rem - 1; data <= inb; valid <= 1;
                    if (rem == 1) st <= S_END;
                end
            end
        end
        S_END: begin cs_n <= 1; busy <= 0; st <= S_IDLE; end
        default: st <= S_IDLE;
        endcase
    end
endmodule
