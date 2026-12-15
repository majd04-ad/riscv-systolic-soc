// Memory-mapped systolic array accelerator for the Ibex data bus.
//
// Wraps sa_core and sa_requant with a register block, a weight tile
// register file and two on-chip row buffers, and a sequencer that runs one
// tile pass from the buffers:
//
//   for i < ROWS:  C[i][j] = acc[i][j] + sum_{p < N} A[i][p] * W[p][j]
//
// where acc is the C buffer's previous contents (or zero with ACC_ZERO), so
// the pass updates the C buffer in place. With RQ set, each result row is
// also requantized to INT8 and written back over row i of the A buffer.
//
// The CPU fills W, A and C over the bus, writes CTRL.START, polls
// STATUS.BUSY and reads C (or A) back. The bus is the simple
// req/gnt/rvalid protocol of the Ibex Simple System (shared/rtl/bus.sv):
// a request is granted at once and answered in the next cycle.
//
// Address map (offsets in a 64 kB window; see docs/soc/accelerator.md):
//
//   0x0000 ID       RO  0x5341_0001
//   0x0004 INFO     RO  [7:0] N, [31:16] DEPTH
//   0x0008 CTRL     RW  [0] START (write 1, reads 0), [1] RQ, [2] ACC_ZERO
//   0x000C STATUS   RO  [0] BUSY, [1] DONE (set at the end of a run,
//                       cleared by START)
//   0x0010 ROWS     RW  rows per run, 0..DEPTH
//   0x0014 RQ_MULT  RW  requant multiplier
//   0x0018 RQ_SHIFT RW  [5:0] requant shift
//   0x001C RQ_ZP    RW  requant zero point
//   0x0020 RQ_RELU  RW  [0] requant ReLU
//   0x0024 CYCLES   RO  length of the last run in cycles
//   0x0400 W        RW  weight tile, row p at 0x0400 + p * A_STRIDE * 4
//   0x4000 A        RW  A buffer, row i at 0x4000 + i * A_STRIDE * 4
//   0x8000 C        RW  C buffer, C[i][j] at 0x8000 + (i * C_STRIDE + j) * 4
//
// A and W rows are N bytes packed little-endian into words (byte p is lane
// p), A_STRIDE = next power of two of ceil(N / 4) words. C rows are N INT32
// words, C_STRIDE = next power of two of N words. The parameters must keep
// each region inside its window: N * A_STRIDE <= 256 words,
// DEPTH * A_STRIDE <= 4096 words and DEPTH * C_STRIDE <= 8192 words
// (for example DEPTH <= 2048 at N = 4, 1024 at N = 8); elaboration fails
// otherwise.
//
// While a run is in progress (BUSY) register reads work, but every write
// and every buffer read gets a bus error, so the CPU cannot disturb a pass
// or read a half-updated buffer. Unmapped addresses also return an error.
module sa_accel #(
  parameter int N     = 4,
  parameter int DEPTH = 256
) (
  input  logic        clk_i,
  input  logic        rst_ni,

  input  logic        req_i,
  input  logic [31:0] addr_i,
  input  logic        we_i,
  input  logic [3:0]  be_i,
  input  logic [31:0] wdata_i,
  output logic        rvalid_o,
  output logic [31:0] rdata_o,
  output logic        err_o,

  output logic        busy_o
);

  localparam int ACC_W    = 32;
  localparam int A_WORDS  = (N + 3) / 4;
  localparam int A_SH     = (A_WORDS > 1) ? $clog2(A_WORDS) : 0;
  localparam int C_SH     = (N > 1) ? $clog2(N) : 0;
  localparam int RAM_AW   = (DEPTH > 1) ? $clog2(DEPTH) : 1;
  localparam int ROW_W    = $clog2(DEPTH + 1);   // holds 0..DEPTH
  localparam int AB_W     = (A_WORDS > 1) ? A_SH : 1;
  localparam int CB_W     = (N > 1) ? C_SH : 1;
  localparam int PW       = (N > 1) ? $clog2(N) : 1;

  localparam logic [31:0] ID = 32'h5341_0001;

  // Each region must fit its fixed window, or rows past the end would
  // alias other regions or fall outside the 64 kB device.
  localparam int A_STRIDE = 1 << A_SH;
  localparam int C_STRIDE = 1 << C_SH;
  if (N < 1 || N > 255 || N * A_STRIDE * 4 > 'h400 ||
      DEPTH < 1 || DEPTH > 65535 ||
      DEPTH * A_STRIDE * 4 > 'h4000 || DEPTH * C_STRIDE * 4 > 'h8000) begin : g_bad_params
    $error("sa_accel: N=%0d DEPTH=%0d does not fit the address map", N, DEPTH);
  end

  localparam logic [7:0] REG_ID       = 8'h00;
  localparam logic [7:0] REG_INFO     = 8'h01;
  localparam logic [7:0] REG_CTRL     = 8'h02;
  localparam logic [7:0] REG_STATUS   = 8'h03;
  localparam logic [7:0] REG_ROWS     = 8'h04;
  localparam logic [7:0] REG_RQ_MULT  = 8'h05;
  localparam logic [7:0] REG_RQ_SHIFT = 8'h06;
  localparam logic [7:0] REG_RQ_ZP    = 8'h07;
  localparam logic [7:0] REG_RQ_RELU  = 8'h08;
  localparam logic [7:0] REG_CYCLES   = 8'h09;

  // ---------------------------------------------------------------------
  // Address decode
  // ---------------------------------------------------------------------

  typedef enum logic [2:0] {
    SelNone,
    SelReg,
    SelW,
    SelA,
    SelC
  } sel_e;

  sel_e              sel;
  logic [7:0]        reg_idx;
  logic [11:0]       a_word;     // word index in the A window (16 kB)
  logic [12:0]       c_word;     // word index in the C window (32 kB)
  logic [7:0]        w_word;     // word index in the W window (1 kB)
  logic [RAM_AW-1:0] bus_row;
  logic [AB_W-1:0]   bus_abank;
  logic [CB_W-1:0]   bus_cbank;
  logic [PW-1:0]     bus_wrow;
  logic              in_range;

  assign reg_idx = addr_i[9:2];
  assign w_word  = addr_i[9:2];
  assign a_word  = addr_i[13:2];
  assign c_word  = addr_i[14:2];

  always_comb begin
    sel       = SelNone;
    in_range  = 1'b0;
    bus_row   = '0;
    bus_abank = '0;
    bus_cbank = '0;
    bus_wrow  = '0;

    if (addr_i[15]) begin
      // C buffer: word = row * C_STRIDE + lane
      if ((32'(c_word) >> C_SH) < 32'(DEPTH) &&
          (32'(c_word) & ((32'd1 << C_SH) - 1)) < 32'(N)) begin
        sel       = SelC;
        in_range  = 1'b1;
        bus_row   = RAM_AW'(32'(c_word) >> C_SH);
        bus_cbank = CB_W'(32'(c_word) & ((32'd1 << C_SH) - 1));
      end
    end else if (addr_i[14]) begin
      // A buffer: word = row * A_STRIDE + bank
      if ((32'(a_word) >> A_SH) < 32'(DEPTH) &&
          (32'(a_word) & ((32'd1 << A_SH) - 1)) < 32'(A_WORDS)) begin
        sel       = SelA;
        in_range  = 1'b1;
        bus_row   = RAM_AW'(32'(a_word) >> A_SH);
        bus_abank = AB_W'(32'(a_word) & ((32'd1 << A_SH) - 1));
      end
    end else if (addr_i[13:10] == 4'h1) begin
      // Weight tile: word = row * A_STRIDE + bank
      if ((32'(w_word) >> A_SH) < 32'(N) &&
          (32'(w_word) & ((32'd1 << A_SH) - 1)) < 32'(A_WORDS)) begin
        sel       = SelW;
        in_range  = 1'b1;
        bus_wrow  = PW'(32'(w_word) >> A_SH);
        bus_abank = AB_W'(32'(w_word) & ((32'd1 << A_SH) - 1));
      end
    end else if (addr_i[13:10] == 4'h0) begin
      if (reg_idx <= REG_CYCLES) begin
        sel      = SelReg;
        in_range = 1'b1;
      end
    end
  end

  // ---------------------------------------------------------------------
  // Registers
  // ---------------------------------------------------------------------

  typedef enum logic [1:0] {
    StIdle,
    StLoadW,
    StRun
  } state_e;

  state_e             state_q;
  logic               busy;
  logic               done_q;
  logic               mode_rq_q, mode_acc_zero_q;
  logic [ROW_W-1:0]   rows_q;
  logic signed [31:0] rq_mult_q, rq_zp_q;
  logic [5:0]         rq_shift_q;
  logic               rq_relu_q;
  logic [31:0]        cycles_q;
  logic [A_WORDS*32-1:0] w_q [N];

  logic bus_err, bus_wr, bus_rd, start;
  logic run_done;

  assign busy   = (state_q != StIdle);
  assign busy_o = busy;

  // Writes while busy, buffer reads while busy and unmapped addresses fail.
  assign bus_err = req_i & (~in_range | (busy & (we_i | sel != SelReg)));
  assign bus_wr  = req_i & we_i & ~bus_err;
  assign bus_rd  = req_i & ~we_i & ~bus_err;
  assign start   = bus_wr & (sel == SelReg) & (reg_idx == REG_CTRL) & be_i[0] & wdata_i[0];

  function automatic logic [31:0] merge_be(logic [31:0] old, logic [31:0] wdata, logic [3:0] be);
    logic [31:0] r;
    for (int b = 0; b < 4; b++) begin
      r[b*8 +: 8] = be[b] ? wdata[b*8 +: 8] : old[b*8 +: 8];
    end
    return r;
  endfunction

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      mode_rq_q       <= 1'b0;
      mode_acc_zero_q <= 1'b0;
      rows_q          <= '0;
      rq_mult_q       <= 32'sd1;
      rq_shift_q      <= '0;
      rq_zp_q         <= '0;
      rq_relu_q       <= 1'b0;
    end else if (bus_wr && sel == SelReg) begin
      unique case (reg_idx)
        REG_CTRL: begin
          if (be_i[0]) begin
            mode_rq_q       <= wdata_i[1];
            mode_acc_zero_q <= wdata_i[2];
          end
        end
        REG_ROWS: begin
          logic [31:0] v;
          v = merge_be(32'(rows_q), wdata_i, be_i);
          rows_q <= (v > 32'(DEPTH)) ? ROW_W'(DEPTH) : ROW_W'(v);
        end
        REG_RQ_MULT:  rq_mult_q  <= merge_be(rq_mult_q, wdata_i, be_i);
        REG_RQ_SHIFT: if (be_i[0]) rq_shift_q <= wdata_i[5:0];
        REG_RQ_ZP:    rq_zp_q    <= merge_be(rq_zp_q, wdata_i, be_i);
        REG_RQ_RELU:  if (be_i[0]) rq_relu_q <= wdata_i[0];
        default: ;
      endcase
    end
  end

  // Weight tile registers.
  for (genvar p = 0; p < N; p++) begin : g_wreg
    for (genvar b = 0; b < A_WORDS; b++) begin : g_word
      always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
          w_q[p][b*32 +: 32] <= '0;
        end else if (bus_wr && sel == SelW && bus_wrow == PW'(p) &&
                     bus_abank == AB_W'(b)) begin
          w_q[p][b*32 +: 32] <= merge_be(w_q[p][b*32 +: 32], wdata_i, be_i);
        end
      end
    end
  end

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      done_q   <= 1'b0;
      cycles_q <= '0;
    end else if (start) begin
      done_q   <= 1'b0;
      cycles_q <= '0;
    end else if (busy) begin
      cycles_q <= cycles_q + 32'd1;
      if (run_done) begin
        done_q <= 1'b1;
      end
    end
  end

  // ---------------------------------------------------------------------
  // Buffers
  // ---------------------------------------------------------------------

  // A buffer: A_WORDS banks of DEPTH x 32, bank b holds bytes 4b..4b+3 of
  // each row. C buffer: N banks of DEPTH x 32, bank j holds lane j.
  logic [A_WORDS-1:0]    a_we, a_re;
  logic [RAM_AW-1:0]     a_waddr, a_raddr;
  logic [3:0]            a_wbe   [A_WORDS];
  logic [31:0]           a_wdata [A_WORDS];
  logic [A_WORDS*32-1:0] a_rdata;

  logic [N-1:0]          c_we, c_re;
  logic [RAM_AW-1:0]     c_waddr, c_raddr;
  logic [3:0]            c_wbe   [N];
  logic [31:0]           c_wdata [N];
  logic [N-1:0][31:0]    c_rdata;

  for (genvar b = 0; b < A_WORDS; b++) begin : g_abuf
    sdp_ram #(
      .WIDTH(32),
      .DEPTH(DEPTH)
    ) u_ram (
      .clk_i,
      .we_i   (a_we[b]),
      .waddr_i(a_waddr),
      .wbe_i  (a_wbe[b]),
      .wdata_i(a_wdata[b]),
      .re_i   (a_re[b]),
      .raddr_i(a_raddr),
      .rdata_o(a_rdata[b*32 +: 32])
    );
  end

  for (genvar j = 0; j < N; j++) begin : g_cbuf
    sdp_ram #(
      .WIDTH(32),
      .DEPTH(DEPTH)
    ) u_ram (
      .clk_i,
      .we_i   (c_we[j]),
      .waddr_i(c_waddr),
      .wbe_i  (c_wbe[j]),
      .wdata_i(c_wdata[j]),
      .re_i   (c_re[j]),
      .raddr_i(c_raddr),
      .rdata_o(c_rdata[j])
    );
  end

  // ---------------------------------------------------------------------
  // Sequencer
  // ---------------------------------------------------------------------

  logic                     w_valid, w_ready, w_fire;
  logic [N-1:0][7:0]        w_data;
  logic                     a_valid_q, a_ready, a_fire;
  logic [N-1:0][7:0]        a_data;
  logic [N-1:0][ACC_W-1:0]  a_acc;
  logic                     c_valid;
  logic [N-1:0][ACC_W-1:0]  c_data;
  logic                     rq_in_ready, rq_out_valid;
  logic [N-1:0][7:0]        rq_out_data;
  logic                     core_busy;

  logic [PW-1:0]    w_cnt_q;
  logic [ROW_W-1:0] rd_cnt_q, wr_cnt_q, q_cnt_q;
  logic             issue;

  assign w_valid = (state_q == StLoadW);
  assign w_fire  = w_valid & w_ready;
  for (genvar x = 0; x < N; x++) begin : g_wdata
    assign w_data[x] = w_q[w_cnt_q][x*8 +: 8];
  end

  // Rows are read from the buffers one cycle ahead. A read is issued when
  // the output slot is free or being emptied this cycle; the RAM outputs
  // hold their value until the next read, so a stalled row stays put.
  assign issue  = (state_q == StRun) & (rd_cnt_q < rows_q) & (~a_valid_q | a_fire);
  assign a_fire = a_valid_q & a_ready;

  for (genvar x = 0; x < N; x++) begin : g_adata
    assign a_data[x] = a_rdata[x*8 +: 8];
    assign a_acc[x]  = mode_acc_zero_q ? '0 : c_rdata[x];
  end

  assign run_done = (state_q == StRun) & ~a_valid_q & (rd_cnt_q == rows_q) &
                    (wr_cnt_q == rows_q) & (~mode_rq_q | (q_cnt_q == rows_q));

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q   <= StIdle;
      w_cnt_q   <= '0;
      rd_cnt_q  <= '0;
      wr_cnt_q  <= '0;
      q_cnt_q   <= '0;
      a_valid_q <= 1'b0;
    end else begin
      unique case (state_q)
        StIdle: begin
          if (start) begin
            state_q  <= StLoadW;
            w_cnt_q  <= '0;
            rd_cnt_q <= '0;
            wr_cnt_q <= '0;
            q_cnt_q  <= '0;
          end
        end
        StLoadW: begin
          if (w_fire) begin
            w_cnt_q <= w_cnt_q + 1'b1;
            if (w_cnt_q == PW'(N - 1)) begin
              state_q <= StRun;
            end
          end
        end
        StRun: begin
          if (issue) begin
            rd_cnt_q <= rd_cnt_q + 1'b1;
          end
          if (issue) begin
            a_valid_q <= 1'b1;
          end else if (a_fire) begin
            a_valid_q <= 1'b0;
          end
          if (c_valid) begin
            wr_cnt_q <= wr_cnt_q + 1'b1;
          end
          if (rq_out_valid) begin
            q_cnt_q <= q_cnt_q + 1'b1;
          end
          if (run_done) begin
            state_q <= StIdle;
          end
        end
        default: state_q <= StIdle;
      endcase
    end
  end

  sa_core #(
    .N     (N),
    .DATA_W(8),
    .ACC_W (ACC_W)
  ) u_core (
    .clk_i,
    .rst_ni,
    .w_valid_i(w_valid),
    .w_ready_o(w_ready),
    .w_data_i (w_data),
    .a_valid_i(a_valid_q),
    .a_ready_o(a_ready),
    .a_data_i (a_data),
    .a_acc_i  (a_acc),
    .c_valid_o(c_valid),
    .c_ready_i(1'b1),        // results are always written straight away
    .c_data_o (c_data),
    .busy_o   (core_busy)
  );

  sa_requant #(
    .N(N)
  ) u_requant (
    .clk_i,
    .rst_ni,
    .multiplier_i(rq_mult_q),
    .shift_i     (rq_shift_q),
    .zero_point_i(rq_zp_q),
    .relu_i      (rq_relu_q),
    .in_valid_i  (c_valid & mode_rq_q),
    .in_ready_o  (rq_in_ready),
    .in_data_i   (c_data),
    .out_valid_o (rq_out_valid),
    .out_ready_i (1'b1),
    .out_data_o  (rq_out_data)
  );

  // ---------------------------------------------------------------------
  // Buffer port muxing. The bus only reaches the buffers while idle, the
  // sequencer only while busy.
  // ---------------------------------------------------------------------

  always_comb begin
    for (int b = 0; b < A_WORDS; b++) begin
      if (busy) begin
        a_we[b]    = rq_out_valid;
        a_wbe[b]   = 4'hF;
        a_wdata[b] = '0;
        for (int k = 0; k < 4; k++) begin
          if (b * 4 + k < N) begin
            a_wdata[b][k*8 +: 8] = rq_out_data[b*4 + k];
          end
        end
        a_re[b]    = issue;
      end else begin
        a_we[b]    = bus_wr & (sel == SelA) & (bus_abank == AB_W'(b));
        a_wbe[b]   = be_i;
        a_wdata[b] = wdata_i;
        a_re[b]    = bus_rd & (sel == SelA) & (bus_abank == AB_W'(b));
      end
    end
    a_waddr = busy ? RAM_AW'(q_cnt_q)  : bus_row;
    a_raddr = busy ? RAM_AW'(rd_cnt_q) : bus_row;

    for (int j = 0; j < N; j++) begin
      if (busy) begin
        c_we[j]    = c_valid;
        c_wbe[j]   = 4'hF;
        c_wdata[j] = c_data[j];
        c_re[j]    = issue & ~mode_acc_zero_q;
      end else begin
        c_we[j]    = bus_wr & (sel == SelC) & (bus_cbank == CB_W'(j));
        c_wbe[j]   = be_i;
        c_wdata[j] = wdata_i;
        c_re[j]    = bus_rd & (sel == SelC) & (bus_cbank == CB_W'(j));
      end
    end
    c_waddr = busy ? RAM_AW'(wr_cnt_q) : bus_row;
    c_raddr = busy ? RAM_AW'(rd_cnt_q) : bus_row;
  end

  // ---------------------------------------------------------------------
  // Bus response, one cycle after the request
  // ---------------------------------------------------------------------

  logic [31:0]     reg_rdata;
  logic            rvalid_q, err_q;
  sel_e            rsel_q;
  logic [AB_W-1:0] rabank_q;
  logic [CB_W-1:0] rcbank_q;
  logic [31:0]     rreg_q;

  always_comb begin
    reg_rdata = '0;
    if (sel == SelW) begin
      reg_rdata = w_q[bus_wrow][32'(bus_abank)*32 +: 32];
    end else begin
      unique case (reg_idx)
        REG_ID:       reg_rdata = ID;
        REG_INFO:     reg_rdata = {16'(DEPTH), 8'h00, 8'(N)};
        REG_CTRL:     reg_rdata = {29'b0, mode_acc_zero_q, mode_rq_q, 1'b0};
        REG_STATUS:   reg_rdata = {30'b0, done_q, busy};
        REG_ROWS:     reg_rdata = 32'(rows_q);
        REG_RQ_MULT:  reg_rdata = rq_mult_q;
        REG_RQ_SHIFT: reg_rdata = 32'(rq_shift_q);
        REG_RQ_ZP:    reg_rdata = rq_zp_q;
        REG_RQ_RELU:  reg_rdata = 32'(rq_relu_q);
        REG_CYCLES:   reg_rdata = cycles_q;
        default:      reg_rdata = '0;
      endcase
    end
  end

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      rvalid_q <= 1'b0;
      err_q    <= 1'b0;
      rsel_q   <= SelNone;
      rabank_q <= '0;
      rcbank_q <= '0;
      rreg_q   <= '0;
    end else begin
      rvalid_q <= req_i;
      if (req_i) begin
        err_q    <= bus_err;
        rsel_q   <= (bus_err | we_i) ? SelNone : sel;
        rabank_q <= bus_abank;
        rcbank_q <= bus_cbank;
        rreg_q   <= reg_rdata;
      end
    end
  end

  always_comb begin
    unique case (rsel_q)
      SelReg, SelW: rdata_o = rreg_q;
      SelA:         rdata_o = a_rdata[32'(rabank_q)*32 +: 32];
      SelC:         rdata_o = c_rdata[rcbank_q];
      default:      rdata_o = '0;
    endcase
  end

  assign rvalid_o = rvalid_q;
  assign err_o    = err_q;

  logic unused;
  assign unused = ^{addr_i[31:16], addr_i[1:0], core_busy, rq_in_ready};

endmodule
