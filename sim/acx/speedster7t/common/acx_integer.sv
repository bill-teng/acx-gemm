// Stand-in for Achronix's ACX_INT_MULT_ADD, written from UG086 v2.0 for simulation only.
// This is not Achronix's model. Synthesis uses the file of the same name that ACE supplies.
`ifndef ACX_STAND_IN_INTEGER_SV
`define ACX_STAND_IN_INTEGER_SV

module ACX_INT_MULT_ADD #(
    parameter integer int_size = 8,
    parameter integer num_mult = 1,
    parameter integer int_unsigned_a = 0,
    parameter integer int_unsigned_b = 0,
    parameter integer accumulate = 0,
    parameter integer in_reg_enable = 0,
    parameter integer pipeline_regs = 0,
    parameter integer dout_size = 48
) (
    input wire i_clk,
    input wire [num_mult*int_size-1:0] i_din_a,
    input wire [num_mult*int_size-1:0] i_din_b,
    input wire i_in_reg_a_ce,
    input wire i_in_reg_b_ce,
    input wire i_in_reg_rstn,
    input wire i_pipeline_ce,
    input wire i_pipeline_rstn,
    input wire i_load,
    output wire [dout_size-1:0] o_dout
);
  // Only signed int8 without accumulation is modeled.
  if (int_size != 8 || num_mult < 1 || num_mult > 8 || int_unsigned_a != 0 || int_unsigned_b != 0 ||
      accumulate != 0 || pipeline_regs < 0 || pipeline_regs > 2 || dout_size > 48) begin : unsupported
    $error("The ACX_INT_MULT_ADD stand-in does not model these parameters");
  end

  wire [num_mult*int_size-1:0] a, b;
  if (in_reg_enable != 0) begin : in_reg
    reg [num_mult*int_size-1:0] a_reg, b_reg;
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

  integer i;
  reg signed [int_size-1:0] x, y;
  reg signed [47:0] total;
  always @* begin
    total = 0;
    for (i = 0; i < num_mult; i = i + 1) begin
      x = a[i*int_size +: int_size];
      y = b[i*int_size +: int_size];
      total = total + x * y;
    end
  end

  wire [dout_size-1:0] stage [0:pipeline_regs];
  assign stage[0] = total[dout_size-1:0];
  for (genvar s = 0; s < pipeline_regs; s = s + 1) begin : pipe
    reg [dout_size-1:0] q;
    always @(posedge i_clk) begin
      if (!i_pipeline_rstn) q <= '0;
      else if (i_pipeline_ce) q <= stage[s];
    end
    assign stage[s+1] = q;
  end
  assign o_dout = stage[pipeline_regs];
endmodule

`endif
