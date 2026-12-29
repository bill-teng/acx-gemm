// Models a vendor MAC that takes three cycles longer.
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
  reg [2:0] late;
  reg [71:0] results;
  always @(posedge clk) begin
    late <= rst ? 3'd0 : {late[1:0], done};
    results <= {results[47:0], result};
  end
  assign out_valid = late[2];
  assign out = results[71:48];
endmodule
