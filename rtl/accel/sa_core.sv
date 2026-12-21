// Weight-stationary N x N systolic array with skew, deskew and stream
// interfaces. Computes one tile pass of the tiled GEMM in sw/lib/gemm.h:
//
//   c[j] = acc[j] + sum_{p < N} a[p] * W[p][j]       for each input row
//
// with INT8 a and W and INT32 (ACC_W) acc and c, wrapping on overflow.
//
// Interfaces are valid/ready streams; a beat moves when valid and ready
// are both high. Lane x of a packed port is bits [x*W +: W].
//
//   w   Weight tile, N beats. Beat p is row p of W (K index p), lane j is
//       W[p][j]. Rows accepted after the last beat of a tile use that tile.
//   a   One row of A per beat: lane p is A[i][k0 + p], plus the N partial
//       sums acc[j] to add (C[i][n0 + j] from the previous K block, a bias,
//       or zero). Not accepted while a weight load is pending or partly done.
//   c   One result row per beat, in input order.
//
// If w_valid_i and a_valid_i are both high, the weights go first.
//
// The weights are double-buffered: every PE holds two tiles, and each row
// carries the bank of the tile it uses through the array. A new tile is
// written into the bank no row in flight uses, so it can load while the
// rows of the previous tile are still in the array; w_ready_o only waits
// for rows that use that bank (two tiles back) to leave. A producer that
// sends tile, rows, tile, rows, ... back to back therefore loses only the
// N cycles of each weight load, not the 2N - 1 cycles of a pipeline drain.
// The stream semantics are the same as with a single bank.
//
// The array is one pipeline with a single enable: every register advances
// when the output can move (c_ready_i, or no valid output). A row accepted
// in cycle t is on c_data_o from cycle t + 2N - 1. With c_ready_i held high
// the core takes and returns one row per cycle. a_ready_o depends
// combinationally on c_ready_i and w_valid_i.
module sa_core #(
  parameter int N      = 4,
  parameter int DATA_W = 8,
  parameter int ACC_W  = 32
) (
  input  logic                     clk_i,
  input  logic                     rst_ni,

  input  logic                     w_valid_i,
  output logic                     w_ready_o,
  input  logic [N-1:0][DATA_W-1:0] w_data_i,

  input  logic                     a_valid_i,
  output logic                     a_ready_o,
  input  logic [N-1:0][DATA_W-1:0] a_data_i,
  input  logic [N-1:0][ACC_W-1:0]  a_acc_i,

  output logic                     c_valid_o,
  input  logic                     c_ready_i,
  output logic [N-1:0][ACC_W-1:0]  c_data_o,

  output logic                     busy_o    // rows in flight or weight load in progress
);

  localparam int LATENCY = 2 * N - 1;
  localparam int CNT_W   = (N > 1) ? $clog2(N) : 1;

  logic               en;
  logic [LATENCY-1:0] vld_q;
  logic               empty;
  logic               a_fire, w_fire;
  logic [CNT_W-1:0]   w_cnt_q;
  logic               w_loading;
  logic [N-1:0]       w_row_we;
  logic               act_bank_q;   // bank of the last complete tile
  logic [LATENCY-1:0] sel_q;        // bank of the row in each stage
  logic               shadow_busy;

  // ---------------------------------------------------------------------
  // Control
  // ---------------------------------------------------------------------

  assign en        = c_ready_i | ~c_valid_o;
  assign empty     = ~|vld_q;
  assign w_loading = (w_cnt_q != '0);

  // The load bank is the one the current tile does not use. It is free
  // once no row that uses it is left in the pipeline.
  assign shadow_busy = |(vld_q & ~(sel_q ^ {LATENCY{~act_bank_q}}));
  assign w_ready_o   = ~shadow_busy;
  assign a_ready_o = en & ~w_loading & ~w_valid_i;

  assign w_fire = w_valid_i & w_ready_o;
  assign a_fire = a_valid_i & a_ready_o;

  // Beat counter of the current weight load; 0 when no load is in progress.
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      w_cnt_q <= '0;
    end else if (w_fire) begin
      w_cnt_q <= (w_cnt_q == CNT_W'(N - 1)) ? '0 : w_cnt_q + 1'b1;
    end
  end

  // The last beat of a tile makes its bank the active one.
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      act_bank_q <= 1'b0;
    end else if (w_fire && w_cnt_q == CNT_W'(N - 1)) begin
      act_bank_q <= ~act_bank_q;
    end
  end

  for (genvar r = 0; r < N; r++) begin : g_w_we
    assign w_row_we[r] = w_fire & (w_cnt_q == CNT_W'(r));
  end

  // One valid bit per pipeline stage, moving with the data.
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      vld_q <= '0;
      sel_q <= '0;
    end else if (en) begin
      vld_q[0] <= a_fire;
      sel_q[0] <= act_bank_q;
      for (int k = 1; k < LATENCY; k++) begin
        vld_q[k] <= vld_q[k-1];
        sel_q[k] <= sel_q[k-1];
      end
    end
  end

  assign c_valid_o = vld_q[LATENCY-1];
  assign busy_o    = ~empty | w_loading;

  // ---------------------------------------------------------------------
  // Datapath
  // ---------------------------------------------------------------------

  // Bubbles enter as zeros, so idle cycles do not toggle the array.
  logic [N-1:0][DATA_W-1:0] a_in;
  logic [N-1:0][ACC_W-1:0]  acc_in;
  logic [N-1:0][DATA_W-1:0] a_skewed;
  logic [N-1:0]             sel_skewed;
  logic [N-1:0][ACC_W-1:0]  acc_skewed;
  logic [N-1:0][ACC_W-1:0]  psum_bottom;

  assign a_in   = a_fire ? a_data_i : '0;
  assign acc_in = a_fire ? a_acc_i  : '0;

  // Row r of the activations and column c of the partial sums enter r and
  // c cycles late, so that a[r] and the partial sum of column c meet at
  // PE (r, c) in cycle t + r + c. Column c then leaves the bottom row c
  // cycles after column 0 and is held another N - 1 - c cycles to realign.
  for (genvar x = 0; x < N; x++) begin : g_skew
    sa_delay #(.WIDTH(DATA_W),.DEPTH(x)) u_a_skew (.clk_i,.rst_ni,.en_i(en),.d_i (a_in[x]),.q_o (a_skewed[x]));

    sa_delay #(.WIDTH(1),.DEPTH(x)) u_sel_skew (.clk_i,.rst_ni,.en_i(en),.d_i (act_bank_q),.q_o (sel_skewed[x]));

    sa_delay #(.WIDTH(ACC_W),.DEPTH(x)) u_acc_skew (.clk_i,.rst_ni,.en_i(en),.d_i (acc_in[x]),.q_o (acc_skewed[x]));

    sa_delay #(.WIDTH(ACC_W),.DEPTH(N - 1 - x)) u_deskew (.clk_i,.rst_ni,.en_i(en),.d_i (psum_bottom[x]),.q_o (c_data_o[x]));
  end

  sa_array #(.N     (N),.DATA_W(DATA_W),.ACC_W (ACC_W)) u_array (
    .clk_i,
    .rst_ni,
    .en_i      (en),
    .w_row_we_i(w_row_we),
    .w_bank_i  (~act_bank_q),
    .w_i       (w_data_i),
    .a_i       (a_skewed),
    .sel_i     (sel_skewed),
    .psum_i    (acc_skewed),
    .psum_o    (psum_bottom)
  );

endmodule
