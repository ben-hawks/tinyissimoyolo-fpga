// Minimal QSPI PSRAM model for simulation: reset (0x66, 0x99), Quad Write (0x38), Fast Quad Read
// (0xEB, 6 wait clocks). Written from the APS6404L datasheet's command descriptions; not a vendor
// model. Complains if used before 150 us, before reset, or if CE# is low longer than 8 us.
`timescale 1ns/1ps
module psram_model #(parameter BYTES = 65536) (input wire ce_n, input wire sck, inout wire [3:0] dq);
    reg [7:0]  mem [0:BYTES-1];
    reg [7:0]  cmd = 0;
    reg [23:0] addr;
    reg [3:0]  hi, o = 0;
    reg        oe = 0, reset_en = 0, alive = 0;
    integer    n = 0, k, violations = 0;
    time       t_low;
    assign dq = oe ? o : 4'bz;
    always @(negedge ce_n) begin
        n = 0; cmd = 0; addr = 0; t_low = $time;
        if ($time < 150_000) begin violations = violations + 1; $display("PSRAM MODEL: command before 150 us power-up"); end
    end
    always @(posedge ce_n) begin
        oe = 0;
        if (^cmd === 1'bx) cmd = 0;          // CE# rising out of reset, no command yet
        else if ($time - t_low > 8_000) begin violations = violations + 1; $display("PSRAM MODEL: CE# low for %0d ns (> 8 us)", $time - t_low); end
        if (n === 0 || n === 'bx) ; else
        if (cmd == 8'h66 && n == 8) reset_en = 1;
        else if (cmd == 8'h99 && n == 8 && reset_en) alive = 1;
        else if (!alive) begin violations = violations + 1; $display("PSRAM MODEL: command %h before reset", cmd); end
    end
    always @(posedge sck) if (!ce_n) begin
        if (n < 8) cmd = {cmd[6:0], dq[0]};
        else if ((cmd == 8'h38 || cmd == 8'hEB) && n < 14) addr = {addr[19:0], dq};
        else if (cmd == 8'h38 && alive) begin
            k = n - 14;
            if (k % 2 == 0) hi = dq; else mem[(addr + k / 2) % BYTES] = {hi, dq};
        end
        n = n + 1;
    end
    always @(negedge sck) if (!ce_n && cmd == 8'hEB && n >= 20 && alive) begin
        k = n - 20; oe = 1;
        o = (k % 2 == 0) ? mem[(addr + k / 2) % BYTES][7:4] : mem[(addr + k / 2) % BYTES][3:0];
    end
endmodule
