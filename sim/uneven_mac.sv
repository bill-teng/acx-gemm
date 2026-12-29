// Models a vendor MAC whose latency varies. Inputs are at least two cycles apart, so a result that
// comes one cycle late never meets the next one.
module mac(
  input wire clk,
  input wire rst,
  input wire in_valid,
  input wire [255:0] a,
  input wire [255:0] b,
  input wire [7:0] sa,
  input wire [7:0] sb,
  input wire [23:0] acc,
  output wire out_valid,
  output wire [23:0] out
);
  wire done;
  wire [23:0] result;
  fixed_mac impl(.clk(clk), .rst(rst), .in_valid(in_valid), .a(a), .b(b), .sa(sa), .sb(sb), .acc(acc),
    .out_valid(done), .out(result));
  reg late, held;
  reg [23:0] held_result;
  always @(posedge clk) begin
    if (rst) late <= 1'b1;
    else if (done) late <= !late;
    held <= !rst && done && late;
    held_result <= result;
  end
  assign out_valid = held || (done && !late);
  assign out = held ? held_result : result;
endmodule
