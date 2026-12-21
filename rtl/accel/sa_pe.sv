// Processing element of the weight-stationary systolic array.
//
// Holds two INT8 weights, one per weight bank, so that a new tile can be
// written into one bank while rows still in the array use the other. The
// bank select travels with the activation: each row carries the bank its
// tile was loaded into, so every PE picks the right weight for the row it
// is working on.
//
// Each cycle the pipeline advances (en_i), the PE passes its activation and
// bank select to the right unchanged and sends psum_i + a_i * w[sel_i] down
// to the next row. All outputs are registered. Weight writes (w_we_i into
// bank w_bank_i) do not depend on en_i.
module sa_pe #(
  parameter int DATA_W = 8,
  parameter int ACC_W  = 32
) (
  input  logic                     clk_i,
  input  logic                     rst_ni,
  input  logic                     en_i,
  input  logic                     w_we_i,
  input  logic                     w_bank_i,
  input  logic signed [DATA_W-1:0] w_i,
  input  logic signed [DATA_W-1:0] a_i,     // from the PE on the left
  input  logic                     sel_i,   // bank of the row in a_i
  input  logic signed [ACC_W-1:0]  psum_i,  // from the PE above
  output logic signed [DATA_W-1:0] a_o,     // to the PE on the right
  output logic                     sel_o,
  output logic signed [ACC_W-1:0]  psum_o   // to the PE below
);

  localparam int PROD_W = 2 * DATA_W;

  logic signed [DATA_W-1:0] w_q [2];
  logic signed [DATA_W-1:0] w_sel;
  logic signed [PROD_W-1:0] prod;
  logic signed [ACC_W-1:0]  prod_ext;

  assign w_sel    = w_q[sel_i];
  assign prod     = a_i * w_sel;
  assign prod_ext = ACC_W'(prod);  // sign-extending cast

  for (genvar b = 0; b < 2; b++) begin : g_bank
    always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
        w_q[b] <= '0;
      end else if (w_we_i && w_bank_i == 1'(b)) begin
        w_q[b] <= w_i;
      end
    end
  end

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      a_o    <= '0;
      sel_o  <= 1'b0;
      psum_o <= '0;
    end else if (en_i) begin
      a_o    <= a_i;
      sel_o  <= sel_i;
      psum_o <= psum_i + prod_ext;
    end
  end

  if (ACC_W < PROD_W) begin : g_bad_acc_w
    $error("sa_pe: ACC_W must be at least 2 * DATA_W");
  end

endmodule
