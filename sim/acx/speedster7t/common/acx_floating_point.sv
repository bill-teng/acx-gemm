// Stand-in for Achronix's ACX_FP_ADD, written from UG086 v2.0 for simulation only.
// This is not Achronix's model. Synthesis uses the file of the same name that ACE supplies.
// The number format follows UG088. There is no NaN and no subnormal number.
`ifndef ACX_STAND_IN_FLOATING_POINT_SV
`define ACX_STAND_IN_FLOATING_POINT_SV

module ACX_FP_ADD #(
    parameter integer fp_size = 16,
    parameter integer fp_exp_size = 5,
    parameter integer subtract = 0,
    parameter integer accumulate = 0,
    parameter integer in_reg_enable = 0,
    parameter integer pipeline_regs = 0
) (
    input wire i_clk,
    input wire [fp_size-1:0] i_din_a,
    input wire [fp_size-1:0] i_din_b,
    input wire i_in_reg_a_ce,
    input wire i_in_reg_b_ce,
    input wire i_in_reg_rstn,
    input wire i_pipeline_ce,
    input wire i_pipeline_rstn,
    input wire i_load,
    output wire [fp_size-1:0] o_dout,
    output wire [1:0] o_status
);
  // Only fp24 addition without accumulation is modeled.
  if (fp_size != 24 || fp_exp_size != 8 || subtract != 0 || accumulate != 0 ||
      pipeline_regs < 0 || pipeline_regs > 5) begin : unsupported
    $error("The ACX_FP_ADD stand-in does not model these parameters");
  end

  // The value of a finite fp24 number as a double.
  function automatic real value(input [23:0] x);
    value = x[22:15] == 8'd0 ? 0.0 : $bitstoreal({x[23], 11'(x[22:15]) + 11'd896, x[14:0], 37'b0});
  endfunction

  // {status, sum}. A double has 53 >= 2 * 16 + 2 bits, so rounding its sum again to the
  // 16 bits of fp24 gives the correctly rounded result.
  function automatic [25:0] add(input [23:0] x, input [23:0] y);
    reg [63:0] bits;
    reg [16:0] kept;
    integer exponent;
    bits = $realtobits(value(x) + value(y));
    kept = {2'b01, bits[51:37]} + 17'(bits[36] && (bits[37] || |bits[35:0]));
    exponent = int'(bits[62:52]) - 896 + int'(kept[16]);
    // NaN inputs and opposite infinities also give an infinity.
    if (x[22:15] == 8'hff) add = {2'b10, x[23], 8'hff, 15'b0};
    else if (y[22:15] == 8'hff) add = {2'b10, y[23], 8'hff, 15'b0};
    // UG088 lets a zero have either sign. Return the negative one.
    else if (bits[62:0] == 63'd0) add = {2'b01, 1'b1, 23'b0};
    else if (exponent <= 0) add = {2'b11, 1'b1, 23'b0};
    else if (exponent >= 255) add = {2'b10, bits[63], 8'hff, 15'b0};
    else add = {2'b00, bits[63], exponent[7:0], kept[14:0]};
  endfunction

  wire [23:0] a, b;
  if (in_reg_enable != 0) begin : in_reg
    reg [23:0] a_reg, b_reg;
    always @(posedge i_clk) begin
      if (!i_in_reg_rstn) a_reg <= '0;
      else if (i_in_reg_a_ce) a_reg <= i_din_a;
      if (!i_in_reg_rstn) b_reg <= '0;
      else if (i_in_reg_b_ce) b_reg <= i_din_b;
    end
    assign a = a_reg;
    assign b = b_reg;
  end else begin : no_in_reg
    assign a = i_din_a;
    assign b = i_din_b;
  end

  wire [25:0] stage [0:pipeline_regs];
  assign stage[0] = add(a, b);
  for (genvar s = 0; s < pipeline_regs; s = s + 1) begin : pipe
    reg [25:0] q;
    always @(posedge i_clk) begin
      if (!i_pipeline_rstn) q <= '0;
      else if (i_pipeline_ce) q <= stage[s];
    end
    assign stage[s+1] = q;
  end
  assign {o_status, o_dout} = stage[pipeline_regs];
endmodule

`endif
