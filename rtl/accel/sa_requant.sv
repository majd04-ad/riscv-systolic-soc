// INT32 -> INT8 requantization of N lanes, bit-exact with
// requant_i32_to_i8 in sw/lib/requant.c:
//
//   y = clamp(round(x * multiplier / 2^shift) + zero_point, lo, 127)
//
// Rounding is to nearest with ties away from zero. lo is -128, or
// max(-128, zero_point) when relu_i is set.
//
// Two pipeline stages (the 32 x 32 product, then round and clamp) with a
// valid/ready stream on each side and a single stall enable, like
// sa_core. The parameters must be held stable while data is in flight.
module sa_requant #(
  parameter int N = 4
) (
  input  logic                clk_i,
  input  logic                rst_ni,

  input  logic signed [31:0]  multiplier_i,
  input  logic        [5:0]   shift_i,       // 0..62
  input  logic signed [31:0]  zero_point_i,
  input  logic                relu_i,

  input  logic                in_valid_i,
  output logic                in_ready_o,
  input  logic [N-1:0][31:0]  in_data_i,

  output logic                out_valid_o,
  input  logic                out_ready_i,
  output logic [N-1:0][7:0]   out_data_o
);

  logic                    en;
  logic [1:0]              vld_q;
  logic [N-1:0][63:0]      prod, prod_q;
  logic [N-1:0][7:0]       y;

  assign en          = out_ready_i | ~out_valid_o;
  assign in_ready_o  = en;
  assign out_valid_o = vld_q[1];

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      vld_q <= '0;
    end else if (en) begin
      vld_q <= {vld_q[0], in_valid_i};
    end
  end

  function automatic logic [7:0] round_clamp(logic signed [63:0] p,
                                             logic [5:0] shift,
                                             logic signed [31:0] zp,
                                             logic relu);
    logic               neg;
    logic        [63:0] mag;
    logic signed [63:0] val, lo;

    // |p| <= 2^62, so the magnitude, the rounding increment and the
    // zero point all fit in 64 bits without overflow.
    neg = p[63];
    mag = neg ? 64'(-p) : 64'(p);
    if (shift != '0) begin
      mag = (mag + (64'd1 << (shift - 6'd1))) >> shift;
    end
    val = (neg ? -$signed(mag) : $signed(mag)) + 64'(zp);

    lo = -64'sd128;
    if (relu && 64'(zp) > lo) begin
      lo = 64'(zp);
    end
    if (val < lo) begin
      val = lo;
    end
    if (val > 64'sd127) begin
      val = 64'sd127;
    end
    return val[7:0];
  endfunction

  for (genvar j = 0; j < N; j++) begin : g_lane
    logic signed [31:0] x;
    logic signed [63:0] p;

    assign x       = in_data_i[j];
    assign p       = x * multiplier_i;  // both signed, extended to 64 bits
    assign prod[j] = p;
    assign y[j] = round_clamp(prod_q[j], shift_i, zero_point_i, relu_i);
  end

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      prod_q     <= '0;
      out_data_o <= '0;
    end else if (en) begin
      prod_q     <= prod;
      out_data_o <= y;
    end
  end

endmodule
