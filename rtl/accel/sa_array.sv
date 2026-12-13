// N x N grid of sa_pe, without skew logic.
//
// PE (r, c) holds weight W[r][c]. Row r takes activations on the left
// (a_i[r]) and passes them right; column c takes partial sums at the top
// (psum_i[c]) and produces results at the bottom (psum_o[c]). The caller
// must skew the inputs so that a[r] reaches column c in the same cycle as
// the partial sum coming down column c; sa_core does this.
//
// Weights are written one row at a time: w_row_we_i[r] loads w_i into the
// N PEs of row r.
module sa_array #(
  parameter int N      = 4,
  parameter int DATA_W = 8,
  parameter int ACC_W  = 32
) (
  input  logic                         clk_i,
  input  logic                         rst_ni,
  input  logic                         en_i,
  input  logic [N-1:0]                 w_row_we_i,
  input  logic [N-1:0][DATA_W-1:0]     w_i,      // lane c: W[r][c]
  input  logic [N-1:0][DATA_W-1:0]     a_i,      // lane r: row r input
  input  logic [N-1:0][ACC_W-1:0]      psum_i,   // lane c: column c top
  output logic [N-1:0][ACC_W-1:0]      psum_o    // lane c: column c bottom
);

  // a_h[r][c] is the activation entering PE (r, c) from the left,
  // p_v[r][c] the partial sum entering it from above.
  logic [N-1:0][N:0][DATA_W-1:0] a_h;
  logic [N:0][N-1:0][ACC_W-1:0]  p_v;

  for (genvar r = 0; r < N; r++) begin : g_row_in
    assign a_h[r][0] = a_i[r];
  end
  assign p_v[0] = psum_i;
  assign psum_o = p_v[N];

  for (genvar r = 0; r < N; r++) begin : g_row
    for (genvar c = 0; c < N; c++) begin : g_col
      sa_pe #(.DATA_W(DATA_W),.ACC_W (ACC_W)) u_pe (.clk_i,.rst_ni,.en_i,.w_we_i(w_row_we_i[r]),.w_i   (w_i[c]),.a_i   (a_h[r][c]),.psum_i(p_v[r][c]),.a_o   (a_h[r][c+1]),.psum_o(p_v[r+1][c]));
    end
  end

endmodule
