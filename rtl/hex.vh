function [7:0] hx(input [3:0] v); hx = v < 10 ? "0" + v : "A" + (v - 10); endfunction
function [47:0] hex6(input [23:0] v); hex6 = {hx(v[23:20]), hx(v[19:16]), hx(v[15:12]), hx(v[11:8]), hx(v[7:4]), hx(v[3:0])}; endfunction
function [63:0] hex8(input [31:0] v); hex8 = {hx(v[31:28]), hx(v[27:24]), hex6(v[23:0])}; endfunction
