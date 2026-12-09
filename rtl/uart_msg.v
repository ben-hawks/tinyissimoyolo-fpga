// UART transmitter that sends a fixed-length message, most significant byte first.
module uart_msg #(parameter N = 16, parameter DIV = 217) (   // DIV = clk / baud
    input  wire           clk,
    input  wire           rst,
    input  wire           send,        // pulse; ignored while busy
    input  wire [8*N-1:0] msg,
    output reg            busy,
    output reg            tx
);
    reg [8*N-1:0] sh;
    reg [15:0]    idx;
    reg [9:0]     frame;
    reg [3:0]     bits;
    reg [15:0]    div;
    always @(posedge clk) begin
        if (rst) begin busy <= 0; tx <= 1; bits <= 0; end
        else if (!busy) begin
            tx <= 1;
            if (send) begin busy <= 1; sh <= msg; idx <= N; bits <= 0; div <= 0; end
        end else if (bits == 0) begin
            if (idx == 0) busy <= 0;
            else begin
                frame <= {1'b1, sh[8*N-1 -: 8], 1'b0};
                sh <= sh << 8; idx <= idx - 1; bits <= 10; div <= 0;
            end
        end else begin
            tx <= frame[0];
            if (div == DIV - 1) begin div <= 0; frame <= {1'b1, frame[9:1]}; bits <= bits - 1; end
            else div <= div + 1;
        end
    end
endmodule
