    reg clk = 0, rst = 1;
    always #20 clk = ~clk;                 // 25 MHz
    initial begin repeat (5) @(posedge clk); rst = 0; end
    wire uart_tx;
    localparam UART_DIV = 4;
    reg [7:0] ch;
    integer   i;
    always @(negedge uart_tx) begin        // UART receiver that prints what the design sends
        #(UART_DIV * 40 * 1.5);
        for (i = 0; i < 8; i = i + 1) begin ch[i] = uart_tx; #(UART_DIV * 40); end
        $write("%c", ch);
    end
