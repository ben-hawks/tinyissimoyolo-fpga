// CRC-32 (zlib/IEEE, reflected), one byte per call.
module crc32_byte (input wire [31:0] crc_in, input wire [7:0] d, output wire [31:0] crc_out);
    function [31:0] step(input [31:0] c, input [7:0] b);
        integer i; reg [31:0] r;
        begin
            r = c ^ {24'b0, b};
            for (i = 0; i < 8; i = i + 1) r = r[0] ? (r >> 1) ^ 32'hEDB88320 : r >> 1;
            step = r;
        end
    endfunction
    assign crc_out = step(crc_in, d);
endmodule
