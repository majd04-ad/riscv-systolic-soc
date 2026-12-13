// Processing element of the weight-stationary systolic array.
//
// Holds one INT8 weight. Each cycle the pipeline advances (en_i), the PE
// passes its activation to the right unchanged and sends
// psum_i + a_i * w down to the next row. Both outputs are registered.
module sa_pe #(
  parameter int DATA_W = 8,
  parameter int ACC_W  = 32
) (
  input  logic                     clk_i,
  input  logic                     rst_ni,
  input  logic                     en_i,
  input  logic                     w_we_i,
  input  logic signed [DATA_W-1:0] w_i,
  input  logic signed [DATA_W-1:0] a_i,     // from the PE on the left
  input  logic signed [ACC_W-1:0]  psum_i,  // from the PE above
  output logic signed [DATA_W-1:0] a_o,     // to the PE on the right
  output logic signed [ACC_W-1:0]  psum_o   // to the PE below
);

  localparam int PROD_W = 2 * DATA_W;

  logic signed [DATA_W-1:0] w_q;
  logic signed [PROD_W-1:0] prod;
  logic signed [ACC_W-1:0]  prod_ext;

  assign prod     = a_i * w_q;
  assign prod_ext = ACC_W'(prod);  // sign-extending cast

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      w_q <= '0;
    end else if (w_we_i) begin
      w_q <= w_i;
    end
  end

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      a_o    <= '0;
      psum_o <= '0;
    end else if (en_i) begin
      a_o    <= a_i;
      psum_o <= psum_i + prod_ext;
    end
  end

  if (ACC_W < PROD_W) begin : g_bad_acc_w
    $error("sa_pe: ACC_W must be at least 2 * DATA_W");
  end

endmodule
