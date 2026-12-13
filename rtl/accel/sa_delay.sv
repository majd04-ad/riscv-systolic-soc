// Delay line of DEPTH registers that advance together on en_i.
// DEPTH = 0 is a plain wire. Used for the input skew and output deskew.
module sa_delay #(
  parameter int WIDTH = 8,
  parameter int DEPTH = 1
) (
  input  logic             clk_i,
  input  logic             rst_ni,
  input  logic             en_i,
  input  logic [WIDTH-1:0] d_i,
  output logic [WIDTH-1:0] q_o
);

  if (DEPTH == 0) begin : g_wire
    logic unused_ctrl;
    assign unused_ctrl = ^{clk_i, rst_ni, en_i};
    assign q_o = d_i;
  end else begin : g_regs
    logic [DEPTH-1:0][WIDTH-1:0] q;

    always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
        q <= '0;
      end else if (en_i) begin
        q[0] <= d_i;
        for (int k = 1; k < DEPTH; k++) begin
          q[k] <= q[k-1];
        end
      end
    end

    assign q_o = q[DEPTH-1];
  end

endmodule
