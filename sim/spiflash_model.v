// Minimal SPI NOR flash model for simulation: 0x9F (JEDEC ID), 0x03 (read), 0x3B (dual output read),
// 0x6B (quad output read; the quad-enable bit is assumed set).
// Written from the W25Q64JV datasheet's command descriptions; not a vendor model.
module spiflash_model #(parameter BYTES = 4096, parameter HEX = "flash.hex", parameter [23:0] ID = 24'hEF4017)
    (input wire cs_n, input wire sck, inout wire io0, inout wire io1, inout wire io2, inout wire io3);
    reg [7:0]  mem [0:BYTES-1];
    reg [7:0]  cmd, b;
    reg [23:0] addr;
    integer    n, k;
    reg        oe0 = 0, oe1 = 0, oe23 = 0, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    initial $readmemh(HEX, mem);
    assign io0 = oe0 ? o0 : 1'bz;
    assign io1 = oe1 ? o1 : 1'bz;
    assign io2 = oe23 ? o2 : 1'bz;
    assign io3 = oe23 ? o3 : 1'bz;
    always @(posedge cs_n) begin oe0 = 0; oe1 = 0; oe23 = 0; end
    always @(negedge cs_n) begin n = 0; cmd = 0; addr = 0; end
    always @(posedge sck) if (!cs_n) begin
        if (n < 8) cmd = {cmd[6:0], io0};
        else if ((cmd == 8'h03 || cmd == 8'h3B || cmd == 8'h6B) && n < 32) addr = {addr[22:0], io0};
        n = n + 1;
    end
    always @(negedge sck) if (!cs_n) begin
        if (cmd == 8'h9F && n >= 8) begin oe1 = 1; o1 = ID[23 - ((n - 8) % 24)]; end
        else if (cmd == 8'h03 && n >= 32) begin
            k = n - 32; b = mem[(addr + k / 8) % BYTES]; oe1 = 1; o1 = b[7 - (k % 8)];
        end else if (cmd == 8'h3B && n >= 40) begin
            k = n - 40; b = mem[(addr + k / 4) % BYTES]; oe0 = 1; oe1 = 1;
            o1 = b[7 - 2 * (k % 4)]; o0 = b[6 - 2 * (k % 4)];
        end else if (cmd == 8'h6B && n >= 40) begin
            k = n - 40; b = mem[(addr + k / 2) % BYTES]; oe0 = 1; oe1 = 1; oe23 = 1;
            {o3, o2, o1, o0} = (k % 2 == 0) ? b[7:4] : b[3:0];
        end
    end
endmodule
