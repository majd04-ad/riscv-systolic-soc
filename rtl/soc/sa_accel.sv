// Memory-mapped systolic array accelerator for the Ibex data bus, with a
// DMA engine and ping-pong buffers.
//
// Wraps sa_core, sa_requant and sa_dma with a register block, four on-chip
// buffers and a sequencer. One run computes, for i < ROWS:
//
//   C[C_BASE + i][j] = acc + sum_{k < K} A[i][k] * W[k][j]
//
// in P = max(1, ceil(K / N)) passes over the array, pass p using weight
// tile W_BASE + p and the N A values of unit A_BASE + i * A_RSTRIDE + p,
// accumulating into the C buffer in place. acc is the C buffer's previous
// contents, or zero with ACC_ZERO. In the last pass, A lanes at or past
// K - (P - 1) * N are fed as zero, so K need not be a multiple of N and
// the padding of A and W may hold anything. With RQ, the final rows are
// also requantized to INT8 into row C_BASE + i of the Q buffer.
//
// Passes follow each other without draining the array: sa_core's weights
// are double-buffered, so the next tile loads while the last rows of the
// previous pass are still in flight, and a pass of R rows costs R + N
// cycles. The defaults (K = N, bases 0, A_RSTRIDE 1) give the single tile
// pass of the first version.
//
// The DMA engine (sa_dma) copies between system memory, as a second host
// on the Simple System bus, and the buffers. Every buffer is split into two
// halves (pp_ram); during a run the sequencer owns the halves that hold
// W_BASE, A_BASE and C_BASE (C and Q together) and the bus and the DMA
// engine can use the other halves, so the next operands load and the last
// results drain while the array computes. The DMA engine can also build
// im2col patch rows of an HWC tensor straight into A (DMA_CTRL.IM2COL and
// the IM_* registers), so a convolution needs no im2col pass on the CPU.
// irq_o signals the end of a run or of a DMA transfer. The CPU can also
// poll the DONE register, whose flags stay set until it writes 1 to them
// (or starts the next run or transfer), and which acknowledges the
// interrupt.
//
// Address map (offsets in a 64 kB window; see docs/soc/accelerator.md):
//
//   0x0000 ID         RO  0x5341_0002
//   0x0004 INFO       RO  [7:0] N, [8] IM2COL (DMA im2col mode present),
//                         [9] DONE register present,
//                         [31:16] DEPTH (rows of C and Q)
//   0x0008 CTRL       RW  [0] START (write 1, reads 0), [1] RQ, [2] ACC_ZERO
//   0x000C STATUS     RO  [0] BUSY, [1] DONE, [2] ERR (last START refused),
//                         [8] DMA_BUSY, [9] DMA_DONE, [10] DMA_ERR
//   0x0010 ROWS       RW  rows per run, 0..DEPTH
//   0x0014 RQ_MULT    RW  requant multiplier
//   0x0018 RQ_SHIFT   RW  [5:0] requant shift
//   0x001C RQ_ZP      RW  requant zero point
//   0x0020 RQ_RELU    RW  [0] requant ReLU
//   0x0024 CYCLES     RO  length of the last run in cycles
//   0x0028 INFO2      RO  [15:0] A_DEPTH (A units), [31:16] W_TILES
//   0x002C K          RW  [15:0] reduction length, reset N
//   0x0030 A_BASE     RW  [15:0] A unit of row 0, pass 0
//   0x0034 A_RSTRIDE  RW  [15:0] A units between rows, reset 1
//   0x0038 W_BASE     RW  [15:0] weight tile of pass 0
//   0x003C C_BASE     RW  [15:0] C and Q row of row 0
//   0x0040 IRQ_EN     RW  [0] run DONE, [1] DMA_DONE
//   0x0044 BUSY_CYC   RW  cycles any run was in progress; a write clears it
//   0x0048 DONE       W1C [0] RUN (STATUS.DONE), [1] DMA (STATUS.DMA_DONE);
//                         write 1 to clear
//   0x0050 DMA_CTRL   RW  [0] START (write 1, reads 0), [1] DIR (1: to memory),
//                         [2] IM2COL (gather im2col patch rows, DIR 0 only)
//   0x0054 DMA_EXT    RW  system memory byte address of row 0
//   0x0058 DMA_LOC    RW  [15:0] local offset of row 0 (in this window)
//   0x005C DMA_BYTES  RW  [15:0] bytes per row
//   0x0060 DMA_ROWS   RW  [15:0] rows
//   0x0064 DMA_EXT_STRIDE RW bytes between rows in memory
//   0x0068 DMA_LOC_STRIDE RW [15:0] bytes between local rows
//   0x006C IM_SIZE    RW  [15:0] input width, [31:16] input height (pixels)
//   0x0070 IM_CHAN    RW  [15:0] input channels
//   0x0074 IM_KERNEL  RW  [7:0] k_w, [15:8] k_h, [23:16] stride_w, [31:24] stride_h
//   0x0078 IM_PAD     RW  [7:0] pad_w, [15:8] pad_h
//   0x007C IM_OUT_W   RW  [15:0] output width (pixels per output row)
//   0x0080 IM_START   RW  [15:0] ox, [31:16] oy of the first patch row
//   0x0400 W          RW  weight rows: row r (tile r / N, K index r % N)
//                         at 0x0400 + r * A_STRIDE * 4
//   0x2000 Q          RW  INT8 results, row i at 0x2000 + i * A_STRIDE * 4
//   0x4000 A          RW  A units, unit u at 0x4000 + u * A_STRIDE * 4
//   0x8000 C          RW  C buffer, C[i][j] at 0x8000 + (i * C_STRIDE + j) * 4
//
// W rows, Q rows and A units are N bytes packed little-endian into words
// (byte p is lane p), A_STRIDE = next power of two of ceil(N / 4) words.
// C rows are N INT32 words, C_STRIDE = next power of two of N words.
//
// A START is refused (DONE and ERR set, nothing runs) if any operand of
// the run would fall outside its buffer or cross from one half into the
// other. While a run is in progress, writes to the run registers (CTRL to
// C_BASE) and bus accesses to the halves the run owns get a bus error, and
// while a DMA transfer is in progress so do writes to the DMA registers.
// Everything else stays accessible. Unmapped addresses return an error.
module sa_accel #(
  parameter int N       = 4,
  parameter int DEPTH   = 512,                            // C and Q rows
  parameter int A_DEPTH = (N <= 4) ? 4096 : (N <= 8) ? 2048 : 1024,
  parameter int W_TILES = (N <= 4) ? 128 : (N <= 8) ? 64 : 16
) (
  input  logic        clk_i,
  input  logic        rst_ni,

  // Bus device port (CPU access)
  input  logic        req_i,
  input  logic [31:0] addr_i,
  input  logic        we_i,
  input  logic [3:0]  be_i,
  input  logic [31:0] wdata_i,
  output logic        rvalid_o,
  output logic [31:0] rdata_o,
  output logic        err_o,

  // Bus host port (DMA engine)
  output logic        host_req_o,
  input  logic        host_gnt_i,
  output logic [31:0] host_addr_o,
  output logic        host_we_o,
  output logic [3:0]  host_be_o,
  output logic [31:0] host_wdata_o,
  input  logic        host_rvalid_i,
  input  logic [31:0] host_rdata_i,
  input  logic        host_err_i,

  output logic        irq_o,
  output logic        busy_o
);

  localparam int ACC_W    = 32;
  localparam int A_WORDS  = (N + 3) / 4;
  localparam int A_SH     = (A_WORDS > 1) ? $clog2(A_WORDS) : 0;
  localparam int C_SH     = (N > 1) ? $clog2(N) : 0;
  localparam int A_STRIDE = 1 << A_SH;
  localparam int C_STRIDE = 1 << C_SH;
  localparam int W_ROWS   = W_TILES * N;
  localparam int N_SH     = C_SH;                         // N is a power of two
  localparam int CAW      = $clog2(DEPTH);
  localparam int AAW      = $clog2(A_DEPTH);
  localparam int WAW      = $clog2(W_ROWS);
  localparam int ROW_W    = $clog2(DEPTH + 1);            // holds 0..DEPTH

  localparam logic [31:0] ID = 32'h5341_0002;

  // Each region must fit its fixed window, and the buffers must split into
  // two equal halves.
  if (N < 1 || N > 16 || (1 << N_SH) != N ||
      DEPTH < 2 || DEPTH > 65535 || (1 << CAW) != DEPTH ||
      A_DEPTH < 2 || A_DEPTH > 32768 || (1 << AAW) != A_DEPTH ||
      W_TILES < 2 || W_TILES > 32768 || (1 << $clog2(W_TILES)) != W_TILES ||
      W_ROWS * A_STRIDE * 4 > 'h1C00 || DEPTH * A_STRIDE * 4 > 'h2000 ||
      A_DEPTH * A_STRIDE * 4 > 'h4000 || DEPTH * C_STRIDE * 4 > 'h8000) begin : g_bad_params
    $error("sa_accel: N=%0d DEPTH=%0d A_DEPTH=%0d W_TILES=%0d do not fit the address map",
           N, DEPTH, A_DEPTH, W_TILES);
  end

  localparam logic [7:0] REG_ID         = 8'h00;
  localparam logic [7:0] REG_INFO       = 8'h01;
  localparam logic [7:0] REG_CTRL       = 8'h02;
  localparam logic [7:0] REG_STATUS     = 8'h03;
  localparam logic [7:0] REG_ROWS       = 8'h04;
  localparam logic [7:0] REG_RQ_MULT    = 8'h05;
  localparam logic [7:0] REG_RQ_SHIFT   = 8'h06;
  localparam logic [7:0] REG_RQ_ZP      = 8'h07;
  localparam logic [7:0] REG_RQ_RELU    = 8'h08;
  localparam logic [7:0] REG_CYCLES     = 8'h09;
  localparam logic [7:0] REG_INFO2      = 8'h0A;
  localparam logic [7:0] REG_K          = 8'h0B;
  localparam logic [7:0] REG_A_BASE     = 8'h0C;
  localparam logic [7:0] REG_A_RSTRIDE  = 8'h0D;
  localparam logic [7:0] REG_W_BASE     = 8'h0E;
  localparam logic [7:0] REG_C_BASE     = 8'h0F;
  localparam logic [7:0] REG_IRQ_EN     = 8'h10;
  localparam logic [7:0] REG_BUSY_CYC   = 8'h11;
  localparam logic [7:0] REG_DONE       = 8'h12;
  localparam logic [7:0] REG_DMA_CTRL   = 8'h14;
  localparam logic [7:0] REG_DMA_EXT    = 8'h15;
  localparam logic [7:0] REG_DMA_LOC    = 8'h16;
  localparam logic [7:0] REG_DMA_BYTES  = 8'h17;
  localparam logic [7:0] REG_DMA_ROWS   = 8'h18;
  localparam logic [7:0] REG_DMA_EXT_ST = 8'h19;
  localparam logic [7:0] REG_DMA_LOC_ST = 8'h1A;
  localparam logic [7:0] REG_IM_SIZE    = 8'h1B;
  localparam logic [7:0] REG_IM_CHAN    = 8'h1C;
  localparam logic [7:0] REG_IM_KERNEL  = 8'h1D;
  localparam logic [7:0] REG_IM_PAD     = 8'h1E;
  localparam logic [7:0] REG_IM_OUT_W   = 8'h1F;
  localparam logic [7:0] REG_IM_START   = 8'h20;

  // ---------------------------------------------------------------------
  // Address decode, shared by the bus port and the DMA engine
  // ---------------------------------------------------------------------

  typedef enum logic [2:0] {
    SelNone,
    SelReg,
    SelW,
    SelQ,
    SelA,
    SelC
  } sel_e;

  typedef struct packed {
    sel_e        sel;
    logic [15:0] row;    // row (W, Q, C) or unit (A) in its buffer
    logic [3:0]  bank;   // word within the row
    logic        half;   // buffer half of row
  } dec_t;

  function automatic logic reg_mapped(logic [7:0] idx);
    return (idx <= REG_DONE) || (idx >= REG_DMA_CTRL && idx <= REG_IM_START);
  endfunction

  /* verilator lint_off UNUSEDSIGNAL */
  function automatic dec_t decode(logic [15:0] off);
    dec_t        d;
    logic [31:0] word, row, bank;

    d = '{sel: SelNone, row: '0, bank: '0, half: 1'b0};
    if (off[15]) begin
      word = 32'(off[14:2]);
      row  = word >> C_SH;
      bank = word & 32'(C_STRIDE - 1);
      if (row < 32'(DEPTH) && bank < 32'(N)) begin
        d.sel  = SelC;
        d.half = row[CAW-1];
      end
    end else if (off[14]) begin
      word = 32'(off[13:2]);
      row  = word >> A_SH;
      bank = word & 32'(A_STRIDE - 1);
      if (row < 32'(A_DEPTH) && bank < 32'(A_WORDS)) begin
        d.sel  = SelA;
        d.half = row[AAW-1];
      end
    end else if (off[13]) begin
      word = 32'(off[12:2]);
      row  = word >> A_SH;
      bank = word & 32'(A_STRIDE - 1);
      if (row < 32'(DEPTH) && bank < 32'(A_WORDS)) begin
        d.sel  = SelQ;
        d.half = row[CAW-1];
      end
    end else if (off[12:10] != 3'b000) begin
      word = 32'(off[12:2]) - 32'h100;
      row  = word >> A_SH;
      bank = word & 32'(A_STRIDE - 1);
      if (row < 32'(W_ROWS) && bank < 32'(A_WORDS)) begin
        d.sel  = SelW;
        d.half = row[WAW-1];
      end
    end else begin
      word = 32'(off[9:2]);
      row  = '0;
      bank = '0;
      if (reg_mapped(off[9:2])) begin
        d.sel = SelReg;
      end
    end
    d.row  = row[15:0];
    d.bank = bank[3:0];
    return d;
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

  // ---------------------------------------------------------------------
  // Registers
  // ---------------------------------------------------------------------

  typedef enum logic [1:0] {
    StIdle,
    StRun
  } state_e;

  state_e             state_q;
  logic               busy;
  logic               done_q, err_q;
  logic               mode_rq_q, mode_acc_zero_q;
  logic [ROW_W-1:0]   rows_q;
  logic signed [31:0] rq_mult_q, rq_zp_q;
  logic [5:0]         rq_shift_q;
  logic               rq_relu_q;
  logic [31:0]        cycles_q, busy_cyc_q;
  logic [15:0]        k_q, a_base_q, a_rstride_q, w_base_q, c_base_q;
  logic [1:0]         irq_en_q;
  logic               dma_dir_q, dma_im_q;
  logic [31:0]        im_size_q, im_kernel_q, im_start_q;
  logic [15:0]        im_chan_q, im_pad_q, im_out_w_q;
  logic [31:0]        dma_ext_q, dma_ext_st_q;
  logic [15:0]        dma_loc_q, dma_bytes_q, dma_rows_q, dma_loc_st_q;
  logic               dma_busy, dma_done, dma_err;

  // Halves the running sequencer owns.
  logic [1:0]         own_w, own_a, own_c;

  dec_t               bus_dec;
  logic [7:0]         reg_idx;
  logic               bus_locked, run_reg, dma_reg;
  logic               bus_err, bus_wr, bus_rd, bus_buf, start, dma_start;
  logic               done_clr, dma_done_clr;

  assign busy    = (state_q != StIdle);
  assign busy_o  = busy;
  assign bus_dec = decode(addr_i[15:0]);
  assign reg_idx = addr_i[9:2];

  always_comb begin
    unique case (bus_dec.sel)
      SelW:         bus_locked = own_w[bus_dec.half];
      SelA:         bus_locked = own_a[bus_dec.half];
      SelQ, SelC:   bus_locked = own_c[bus_dec.half];
      default:      bus_locked = 1'b0;
    endcase
  end

  assign run_reg = (reg_idx >= REG_CTRL && reg_idx <= REG_RQ_RELU) ||
                   (reg_idx >= REG_K && reg_idx <= REG_C_BASE);
  assign dma_reg = (reg_idx >= REG_DMA_CTRL && reg_idx <= REG_IM_START);

  // Unmapped addresses, accesses to halves the run owns, and writes to
  // registers of a busy run or DMA transfer fail.
  assign bus_err = req_i & ((bus_dec.sel == SelNone) | bus_locked |
                            (we_i & (bus_dec.sel == SelReg) &
                             ((busy & run_reg) | (dma_busy & dma_reg))));
  assign bus_wr  = req_i & we_i & ~bus_err;
  assign bus_rd  = req_i & ~we_i & ~bus_err;
  assign bus_buf = req_i & ~bus_err & (bus_dec.sel != SelReg);
  assign start     = bus_wr & (bus_dec.sel == SelReg) & (reg_idx == REG_CTRL) &
                     be_i[0] & wdata_i[0];
  assign dma_start = bus_wr & (bus_dec.sel == SelReg) & (reg_idx == REG_DMA_CTRL) &
                     be_i[0] & wdata_i[0];
  // DONE is write-1-to-clear. It can be written at any time; a run or
  // transfer that ends in the same cycle sets its flag again.
  assign done_clr     = bus_wr & (bus_dec.sel == SelReg) & (reg_idx == REG_DONE) &
                        be_i[0] & wdata_i[0];
  assign dma_done_clr = bus_wr & (bus_dec.sel == SelReg) & (reg_idx == REG_DONE) &
                        be_i[0] & wdata_i[1];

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
      k_q             <= 16'(N);
      a_base_q        <= '0;
      a_rstride_q     <= 16'd1;
      w_base_q        <= '0;
      c_base_q        <= '0;
      irq_en_q        <= '0;
      dma_dir_q       <= 1'b0;
      dma_im_q        <= 1'b0;
      im_size_q       <= '0;
      im_chan_q       <= '0;
      im_kernel_q     <= '0;
      im_pad_q        <= '0;
      im_out_w_q      <= '0;
      im_start_q      <= '0;
      dma_ext_q       <= '0;
      dma_loc_q       <= '0;
      dma_bytes_q     <= '0;
      dma_rows_q      <= '0;
      dma_ext_st_q    <= '0;
      dma_loc_st_q    <= '0;
    end else if (bus_wr && bus_dec.sel == SelReg) begin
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
        REG_RQ_MULT:    rq_mult_q    <= merge_be(rq_mult_q, wdata_i, be_i);
        REG_RQ_SHIFT:   if (be_i[0]) rq_shift_q <= wdata_i[5:0];
        REG_RQ_ZP:      rq_zp_q      <= merge_be(rq_zp_q, wdata_i, be_i);
        REG_RQ_RELU:    if (be_i[0]) rq_relu_q <= wdata_i[0];
        REG_K:          k_q          <= 16'(merge_be(32'(k_q), wdata_i, be_i));
        REG_A_BASE:     a_base_q     <= 16'(merge_be(32'(a_base_q), wdata_i, be_i));
        REG_A_RSTRIDE:  a_rstride_q  <= 16'(merge_be(32'(a_rstride_q), wdata_i, be_i));
        REG_W_BASE:     w_base_q     <= 16'(merge_be(32'(w_base_q), wdata_i, be_i));
        REG_C_BASE:     c_base_q     <= 16'(merge_be(32'(c_base_q), wdata_i, be_i));
        REG_IRQ_EN:     if (be_i[0]) irq_en_q <= wdata_i[1:0];
        REG_DMA_CTRL: begin
          if (be_i[0]) begin
            dma_dir_q <= wdata_i[1];
            dma_im_q  <= wdata_i[2];
          end
        end
        REG_DMA_EXT:    dma_ext_q    <= merge_be(dma_ext_q, wdata_i, be_i);
        REG_DMA_LOC:    dma_loc_q    <= 16'(merge_be(32'(dma_loc_q), wdata_i, be_i));
        REG_DMA_BYTES:  dma_bytes_q  <= 16'(merge_be(32'(dma_bytes_q), wdata_i, be_i));
        REG_DMA_ROWS:   dma_rows_q   <= 16'(merge_be(32'(dma_rows_q), wdata_i, be_i));
        REG_DMA_EXT_ST: dma_ext_st_q <= merge_be(dma_ext_st_q, wdata_i, be_i);
        REG_DMA_LOC_ST: dma_loc_st_q <= 16'(merge_be(32'(dma_loc_st_q), wdata_i, be_i));
        REG_IM_SIZE:    im_size_q    <= merge_be(im_size_q, wdata_i, be_i);
        REG_IM_CHAN:    im_chan_q    <= 16'(merge_be(32'(im_chan_q), wdata_i, be_i));
        REG_IM_KERNEL:  im_kernel_q  <= merge_be(im_kernel_q, wdata_i, be_i);
        REG_IM_PAD:     im_pad_q     <= 16'(merge_be(32'(im_pad_q), wdata_i, be_i));
        REG_IM_OUT_W:   im_out_w_q   <= 16'(merge_be(32'(im_out_w_q), wdata_i, be_i));
        REG_IM_START:   im_start_q   <= merge_be(im_start_q, wdata_i, be_i);
        default: ;
      endcase
    end
  end

  // ---------------------------------------------------------------------
  // Run set-up: pass count, last-pass lanes and the range check
  // ---------------------------------------------------------------------

  logic [15:0] passes;     // P
  logic [15:0] kv_last;    // valid lanes in the last pass, 0..N
  logic [33:0] w_last, a_last, c_last;
  logic        range_ok;

  assign passes  = (k_q == '0) ? 16'd1 : 16'((32'(k_q) + N - 1) >> N_SH);
  assign kv_last = (k_q == '0) ? 16'd0 : 16'(((32'(k_q) - 1) & (N - 1)) + 1);
  assign w_last  = 34'(w_base_q) + 34'(passes) - 34'd1;
  assign a_last  = 34'(a_base_q) + (34'(rows_q) - 34'd1) * 34'(a_rstride_q) + 34'(passes) - 34'd1;
  assign c_last  = 34'(c_base_q) + 34'(rows_q) - 34'd1;

  // Every operand inside its buffer and in the half its first row is in.
  assign range_ok = (rows_q == '0) ||
                    (w_last < 34'(W_TILES) &&
                     (w_last[$clog2(W_TILES)-1] == w_base_q[$clog2(W_TILES)-1]) &&
                     a_last < 34'(A_DEPTH) && (a_last[AAW-1] == a_base_q[AAW-1]) &&
                     c_last < 34'(DEPTH) && (c_last[CAW-1] == c_base_q[CAW-1]));

  // ---------------------------------------------------------------------
  // Buffers
  // ---------------------------------------------------------------------

  // W: A_WORDS banks of W_ROWS x 32, bank b holds bytes 4b..4b+3 of each
  // row. Q and A likewise, with DEPTH rows and A_DEPTH units. C: N banks of
  // DEPTH x 32, bank j holds lane j.
  logic               w_s_re;
  logic [WAW-1:0]     w_s_raddr;
  logic [A_WORDS*32-1:0] w_s_rdata;
  logic               a_s_re;
  logic [AAW-1:0]     a_s_raddr;
  logic [A_WORDS*32-1:0] a_s_rdata;
  logic               c_s_re, c_s_we;
  logic [CAW-1:0]     c_s_raddr, c_s_waddr;
  logic [N-1:0][31:0] c_s_rdata, c_s_wdata;
  logic               q_s_we;
  logic [CAW-1:0]     q_s_waddr;
  logic [A_WORDS*32-1:0] q_s_wdata;

  // External port (bus or DMA), one word per cycle
  dec_t               e_dec;
  logic               e_we, e_re;
  logic [3:0]         e_wbe;
  logic [31:0]        e_wdata;
  logic [31:0]        w_e_rdata [A_WORDS];
  logic [31:0]        a_e_rdata [A_WORDS];
  logic [31:0]        q_e_rdata [A_WORDS];
  logic [31:0]        c_e_rdata [N];

  for (genvar b = 0; b < A_WORDS; b++) begin : g_wbuf
    pp_ram #(
      .WIDTH(32),
      .DEPTH(W_ROWS)
    ) u_ram (
      .clk_i,
      .rst_ni,
      .own_i    (own_w),
      .s_we_i   (1'b0),
      .s_waddr_i('0),
      .s_wbe_i  ('0),
      .s_wdata_i('0),
      .s_re_i   (w_s_re),
      .s_raddr_i(w_s_raddr),
      .s_rdata_o(w_s_rdata[b*32 +: 32]),
      .e_we_i   (e_we & (e_dec.sel == SelW) & (e_dec.bank == 4'(b))),
      .e_waddr_i(WAW'(e_dec.row)),
      .e_wbe_i  (e_wbe),
      .e_wdata_i(e_wdata),
      .e_re_i   (e_re & (e_dec.sel == SelW) & (e_dec.bank == 4'(b))),
      .e_raddr_i(WAW'(e_dec.row)),
      .e_rdata_o(w_e_rdata[b])
    );
  end

  for (genvar b = 0; b < A_WORDS; b++) begin : g_abuf
    pp_ram #(
      .WIDTH(32),
      .DEPTH(A_DEPTH)
    ) u_ram (
      .clk_i,
      .rst_ni,
      .own_i    (own_a),
      .s_we_i   (1'b0),
      .s_waddr_i('0),
      .s_wbe_i  ('0),
      .s_wdata_i('0),
      .s_re_i   (a_s_re),
      .s_raddr_i(a_s_raddr),
      .s_rdata_o(a_s_rdata[b*32 +: 32]),
      .e_we_i   (e_we & (e_dec.sel == SelA) & (e_dec.bank == 4'(b))),
      .e_waddr_i(AAW'(e_dec.row)),
      .e_wbe_i  (e_wbe),
      .e_wdata_i(e_wdata),
      .e_re_i   (e_re & (e_dec.sel == SelA) & (e_dec.bank == 4'(b))),
      .e_raddr_i(AAW'(e_dec.row)),
      .e_rdata_o(a_e_rdata[b])
    );
  end

  for (genvar b = 0; b < A_WORDS; b++) begin : g_qbuf
    logic [31:0] unused_q_s_rdata;

    pp_ram #(
      .WIDTH(32),
      .DEPTH(DEPTH)
    ) u_ram (
      .clk_i,
      .rst_ni,
      .own_i    (own_c),
      .s_we_i   (q_s_we),
      .s_waddr_i(q_s_waddr),
      .s_wbe_i  (4'hF),
      .s_wdata_i(q_s_wdata[b*32 +: 32]),
      .s_re_i   (1'b0),
      .s_raddr_i('0),
      .s_rdata_o(unused_q_s_rdata),
      .e_we_i   (e_we & (e_dec.sel == SelQ) & (e_dec.bank == 4'(b))),
      .e_waddr_i(CAW'(e_dec.row)),
      .e_wbe_i  (e_wbe),
      .e_wdata_i(e_wdata),
      .e_re_i   (e_re & (e_dec.sel == SelQ) & (e_dec.bank == 4'(b))),
      .e_raddr_i(CAW'(e_dec.row)),
      .e_rdata_o(q_e_rdata[b])
    );
  end

  for (genvar j = 0; j < N; j++) begin : g_cbuf
    pp_ram #(
      .WIDTH(32),
      .DEPTH(DEPTH)
    ) u_ram (
      .clk_i,
      .rst_ni,
      .own_i    (own_c),
      .s_we_i   (c_s_we),
      .s_waddr_i(c_s_waddr),
      .s_wbe_i  (4'hF),
      .s_wdata_i(c_s_wdata[j]),
      .s_re_i   (c_s_re),
      .s_raddr_i(c_s_raddr),
      .s_rdata_o(c_s_rdata[j]),
      .e_we_i   (e_we & (e_dec.sel == SelC) & (e_dec.bank == 4'(j))),
      .e_waddr_i(CAW'(e_dec.row)),
      .e_wbe_i  (e_wbe),
      .e_wdata_i(e_wdata),
      .e_re_i   (e_re & (e_dec.sel == SelC) & (e_dec.bank == 4'(j))),
      .e_raddr_i(CAW'(e_dec.row)),
      .e_rdata_o(c_e_rdata[j])
    );
  end

  // ---------------------------------------------------------------------
  // DMA engine and the external buffer port
  // ---------------------------------------------------------------------

  logic        dma_lreq, dma_lgnt, dma_lerr, dma_lwe;
  logic [15:0] dma_laddr;
  logic [31:0] dma_lwdata, dma_lrdata;
  dec_t        dma_dec;
  logic        dma_locked;

  assign dma_dec = decode(dma_laddr);

  always_comb begin
    unique case (dma_dec.sel)
      SelW:       dma_locked = own_w[dma_dec.half];
      SelA:       dma_locked = own_a[dma_dec.half];
      SelQ, SelC: dma_locked = own_c[dma_dec.half];
      default:    dma_locked = 1'b0;
    endcase
  end

  // The CPU has the buffers first; the DMA engine waits a cycle. The DMA
  // engine may only reach the buffers, never the registers.
  assign dma_lgnt = ~bus_buf;
  assign dma_lerr = (dma_dec.sel == SelNone) | (dma_dec.sel == SelReg) | dma_locked;

  always_comb begin
    if (bus_buf) begin
      e_dec   = bus_dec;
      e_we    = we_i;
      e_re    = ~we_i;
      e_wbe   = be_i;
      e_wdata = wdata_i;
    end else begin
      e_dec   = dma_dec;
      e_we    = dma_lreq & ~dma_lerr & dma_lwe;
      e_re    = dma_lreq & ~dma_lerr & ~dma_lwe;
      e_wbe   = 4'hF;
      e_wdata = dma_lwdata;
    end
  end

  // Read data of the external port, for whoever read last cycle.
  sel_e       e_rsel_q;
  logic [3:0] e_rbank_q;
  logic [31:0] e_rdata;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      e_rsel_q  <= SelNone;
      e_rbank_q <= '0;
    end else if (e_re) begin
      e_rsel_q  <= e_dec.sel;
      e_rbank_q <= e_dec.bank;
    end
  end

  always_comb begin
    unique case (e_rsel_q)
      SelW:    e_rdata = w_e_rdata[32'(e_rbank_q) % A_WORDS];
      SelA:    e_rdata = a_e_rdata[32'(e_rbank_q) % A_WORDS];
      SelQ:    e_rdata = q_e_rdata[32'(e_rbank_q) % A_WORDS];
      SelC:    e_rdata = c_e_rdata[32'(e_rbank_q) % N];
      default: e_rdata = '0;
    endcase
  end

  assign dma_lrdata = e_rdata;

  sa_dma u_dma (
    .clk_i,
    .rst_ni,
    .start_i      (dma_start),
    .done_clr_i   (dma_done_clr),
    .dir_i        (wdata_i[1]),
    .im2col_i     (wdata_i[2]),
    .ext_i        (dma_ext_q),
    .loc_i        (dma_loc_q),
    .bytes_i      (dma_bytes_q),
    .rows_i       (dma_rows_q),
    .ext_stride_i (dma_ext_st_q),
    .loc_stride_i (dma_loc_st_q),
    .im_in_h_i    (im_size_q[31:16]),
    .im_in_w_i    (im_size_q[15:0]),
    .im_in_c_i    (im_chan_q),
    .im_k_h_i     (im_kernel_q[15:8]),
    .im_k_w_i     (im_kernel_q[7:0]),
    .im_stride_h_i(im_kernel_q[31:24]),
    .im_stride_w_i(im_kernel_q[23:16]),
    .im_pad_h_i   (im_pad_q[15:8]),
    .im_pad_w_i   (im_pad_q[7:0]),
    .im_out_w_i   (im_out_w_q),
    .im_ox0_i     (im_start_q[15:0]),
    .im_oy0_i     (im_start_q[31:16]),
    .busy_o       (dma_busy),
    .done_o       (dma_done),
    .err_o        (dma_err),
    .host_req_o,
    .host_gnt_i,
    .host_addr_o,
    .host_we_o,
    .host_be_o,
    .host_wdata_o,
    .host_rvalid_i,
    .host_rdata_i,
    .host_err_i,
    .loc_req_o    (dma_lreq),
    .loc_gnt_i    (dma_lgnt),
    .loc_err_i    (dma_lerr),
    .loc_we_o     (dma_lwe),
    .loc_addr_o   (dma_laddr),
    .loc_wdata_o  (dma_lwdata),
    .loc_rdata_i  (dma_lrdata)
  );

  // ---------------------------------------------------------------------
  // Sequencer
  // ---------------------------------------------------------------------

  // Items go to the core in order: N weight beats of tile W_BASE + p, then
  // the ROWS rows of pass p, for p < P. Each item is read from the buffers
  // a cycle before it is offered (slot). A row of pass p > 0 reads the C
  // row that pass p - 1 wrote, so it is only issued once that write is
  // done: rows issued < rows written + ROWS.
  logic [15:0]       p_q, kv_last_q;
  logic              all_issued_q;
  logic              is_w_q;           // issuing weight beats
  logic [15:0]       is_pass_q;
  logic [N_SH:0]     is_beat_q;
  logic [ROW_W-1:0]  is_row_q;
  logic [WAW-1:0]    w_addr_q;
  logic [31:0]       a_addr_q, a_pass_addr_q;
  logic [31:0]       rd_n_q, wr_n_q;
  logic [ROW_W-1:0]  wr_row_q, q_row_q;
  logic [15:0]       wr_pass_q;

  logic              slot_v_q, slot_w_q, slot_zero_q, slot_last_q;
  logic              issue, slot_fire;

  logic                     w_valid, w_ready;
  logic [N-1:0][7:0]        w_data;
  logic                     a_valid, a_ready;
  logic [N-1:0][7:0]        a_data;
  logic [N-1:0][ACC_W-1:0]  a_acc;
  logic                     c_valid;
  logic [N-1:0][ACC_W-1:0]  c_data;
  logic                     rq_in_valid, rq_in_ready, rq_out_valid;
  logic [N-1:0][7:0]        rq_out_data;
  logic                     core_busy;
  logic                     run_done, last_wr_pass;

  assign w_valid   = slot_v_q & slot_w_q;
  assign a_valid   = slot_v_q & ~slot_w_q;
  assign slot_fire = slot_v_q & (slot_w_q ? w_ready : a_ready);
  assign issue     = (state_q == StRun) & ~all_issued_q & (~slot_v_q | slot_fire) &
                     (is_w_q | (rd_n_q < wr_n_q + 32'(rows_q)));

  for (genvar x = 0; x < N; x++) begin : g_slot_data
    assign w_data[x] = w_s_rdata[x*8 +: 8];
    assign a_data[x] = (slot_last_q && 16'(x) >= kv_last_q) ? 8'h00 : a_s_rdata[x*8 +: 8];
    assign a_acc[x]  = slot_zero_q ? '0 : c_s_rdata[x];
  end

  // Buffer reads of the sequencer
  assign w_s_re    = issue & is_w_q;
  assign w_s_raddr = w_addr_q;
  assign a_s_re    = issue & ~is_w_q;
  assign a_s_raddr = AAW'(a_addr_q);
  assign c_s_re    = issue & ~is_w_q & ~((is_pass_q == '0) & mode_acc_zero_q);
  assign c_s_raddr = CAW'(32'(c_base_q) + 32'(is_row_q));

  // Results
  assign last_wr_pass = (wr_pass_q == p_q - 1'b1);
  assign c_s_we       = c_valid;
  assign c_s_waddr    = CAW'(32'(c_base_q) + 32'(wr_row_q));
  assign c_s_wdata    = c_data;
  assign rq_in_valid  = c_valid & mode_rq_q & last_wr_pass;
  assign q_s_we       = rq_out_valid;
  assign q_s_waddr    = CAW'(32'(c_base_q) + 32'(q_row_q));
  always_comb begin
    q_s_wdata = '0;
    for (int x = 0; x < N; x++) begin
      q_s_wdata[x*8 +: 8] = rq_out_data[x];
    end
  end

  assign run_done = (state_q == StRun) & all_issued_q & ~slot_v_q & (wr_pass_q == p_q) &
                    (~mode_rq_q | (q_row_q == rows_q));

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q       <= StIdle;
      done_q        <= 1'b0;
      err_q         <= 1'b0;
      own_w         <= '0;
      own_a         <= '0;
      own_c         <= '0;
      p_q           <= '0;
      kv_last_q     <= '0;
      all_issued_q  <= 1'b0;
      is_w_q        <= 1'b0;
      is_pass_q     <= '0;
      is_beat_q     <= '0;
      is_row_q      <= '0;
      w_addr_q      <= '0;
      a_addr_q      <= '0;
      a_pass_addr_q <= '0;
      rd_n_q        <= '0;
      wr_n_q        <= '0;
      wr_row_q      <= '0;
      wr_pass_q     <= '0;
      q_row_q       <= '0;
      slot_v_q      <= 1'b0;
      slot_w_q      <= 1'b0;
      slot_zero_q   <= 1'b0;
      slot_last_q   <= 1'b0;
    end else begin
      // Cleared by the CPU; set again below if the run ends now.
      if (done_clr) begin
        done_q <= 1'b0;
      end
      unique case (state_q)
        StIdle: begin
          if (start) begin
            done_q <= 1'b0;
            err_q  <= 1'b0;
            if (!range_ok) begin
              done_q <= 1'b1;
              err_q  <= 1'b1;
            end else if (rows_q == '0) begin
              done_q <= 1'b1;
            end else begin
              state_q       <= StRun;
              own_w         <= 2'b01 << w_base_q[$clog2(W_TILES)-1];
              own_a         <= 2'b01 << a_base_q[AAW-1];
              own_c         <= 2'b01 << c_base_q[CAW-1];
              p_q           <= passes;
              kv_last_q     <= kv_last;
              all_issued_q  <= 1'b0;
              is_w_q        <= 1'b1;
              is_pass_q     <= '0;
              is_beat_q     <= '0;
              is_row_q      <= '0;
              w_addr_q      <= WAW'(32'(w_base_q) << N_SH);
              a_addr_q      <= 32'(a_base_q);
              a_pass_addr_q <= 32'(a_base_q);
              rd_n_q        <= '0;
              wr_n_q        <= '0;
              wr_row_q      <= '0;
              wr_pass_q     <= '0;
              q_row_q       <= '0;
            end
          end
        end
        StRun: begin
          if (issue) begin
            slot_v_q    <= 1'b1;
            slot_w_q    <= is_w_q;
            slot_zero_q <= (is_pass_q == '0) & mode_acc_zero_q;
            slot_last_q <= (is_pass_q == p_q - 1'b1);
            if (is_w_q) begin
              w_addr_q <= w_addr_q + 1'b1;
              if (is_beat_q == (N_SH+1)'(N - 1)) begin
                is_beat_q <= '0;
                is_w_q    <= 1'b0;
              end else begin
                is_beat_q <= is_beat_q + 1'b1;
              end
            end else begin
              rd_n_q <= rd_n_q + 1'b1;
              if (is_row_q == rows_q - 1'b1) begin
                is_row_q      <= '0;
                is_w_q        <= 1'b1;
                is_pass_q     <= is_pass_q + 1'b1;
                a_addr_q      <= a_pass_addr_q + 1;
                a_pass_addr_q <= a_pass_addr_q + 1;
                if (is_pass_q == p_q - 1'b1) begin
                  all_issued_q <= 1'b1;
                end
              end else begin
                is_row_q <= is_row_q + 1'b1;
                a_addr_q <= a_addr_q + 32'(a_rstride_q);
              end
            end
          end else if (slot_fire) begin
            slot_v_q <= 1'b0;
          end

          if (c_valid) begin
            wr_n_q <= wr_n_q + 1'b1;
            if (wr_row_q == rows_q - 1'b1) begin
              wr_row_q  <= '0;
              wr_pass_q <= wr_pass_q + 1'b1;
            end else begin
              wr_row_q <= wr_row_q + 1'b1;
            end
          end
          if (rq_out_valid) begin
            q_row_q <= q_row_q + 1'b1;
          end

          if (run_done) begin
            state_q <= StIdle;
            done_q  <= 1'b1;
            own_w   <= '0;
            own_a   <= '0;
            own_c   <= '0;
          end
        end
        default: state_q <= StIdle;
      endcase
    end
  end

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      cycles_q   <= '0;
      busy_cyc_q <= '0;
    end else begin
      if (start) begin
        cycles_q <= '0;
      end else if (busy) begin
        cycles_q <= cycles_q + 32'd1;
      end
      if (bus_wr && bus_dec.sel == SelReg && reg_idx == REG_BUSY_CYC) begin
        busy_cyc_q <= '0;
      end else if (busy) begin
        busy_cyc_q <= busy_cyc_q + 32'd1;
      end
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
    .a_valid_i(a_valid),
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
    .in_valid_i  (rq_in_valid),
    .in_ready_o  (rq_in_ready),
    .in_data_i   (c_data),
    .out_valid_o (rq_out_valid),
    .out_ready_i (1'b1),
    .out_data_o  (rq_out_data)
  );

  assign irq_o = (irq_en_q[0] & done_q) | (irq_en_q[1] & dma_done);

  // ---------------------------------------------------------------------
  // Bus response, one cycle after the request
  // ---------------------------------------------------------------------

  logic [31:0] reg_rdata;
  logic        rvalid_q, err_q2, rbuf_q;
  logic [31:0] rreg_q;

  always_comb begin
    unique case (reg_idx)
      REG_ID:         reg_rdata = ID;
      REG_INFO:       reg_rdata = {16'(DEPTH), 6'h00, 1'b1, 1'b1, 8'(N)};
      REG_CTRL:       reg_rdata = {29'b0, mode_acc_zero_q, mode_rq_q, 1'b0};
      REG_STATUS:     reg_rdata = {21'b0, dma_err, dma_done, dma_busy,
                                   5'b0, err_q, done_q, busy};
      REG_ROWS:       reg_rdata = 32'(rows_q);
      REG_RQ_MULT:    reg_rdata = rq_mult_q;
      REG_RQ_SHIFT:   reg_rdata = 32'(rq_shift_q);
      REG_RQ_ZP:      reg_rdata = rq_zp_q;
      REG_RQ_RELU:    reg_rdata = 32'(rq_relu_q);
      REG_CYCLES:     reg_rdata = cycles_q;
      REG_INFO2:      reg_rdata = {16'(W_TILES), 16'(A_DEPTH)};
      REG_K:          reg_rdata = 32'(k_q);
      REG_A_BASE:     reg_rdata = 32'(a_base_q);
      REG_A_RSTRIDE:  reg_rdata = 32'(a_rstride_q);
      REG_W_BASE:     reg_rdata = 32'(w_base_q);
      REG_C_BASE:     reg_rdata = 32'(c_base_q);
      REG_IRQ_EN:     reg_rdata = 32'(irq_en_q);
      REG_BUSY_CYC:   reg_rdata = busy_cyc_q;
      REG_DONE:       reg_rdata = {30'b0, dma_done, done_q};
      REG_DMA_CTRL:   reg_rdata = {29'b0, dma_im_q, dma_dir_q, 1'b0};
      REG_DMA_EXT:    reg_rdata = dma_ext_q;
      REG_DMA_LOC:    reg_rdata = 32'(dma_loc_q);
      REG_DMA_BYTES:  reg_rdata = 32'(dma_bytes_q);
      REG_DMA_ROWS:   reg_rdata = 32'(dma_rows_q);
      REG_DMA_EXT_ST: reg_rdata = dma_ext_st_q;
      REG_DMA_LOC_ST: reg_rdata = 32'(dma_loc_st_q);
      REG_IM_SIZE:    reg_rdata = im_size_q;
      REG_IM_CHAN:    reg_rdata = 32'(im_chan_q);
      REG_IM_KERNEL:  reg_rdata = im_kernel_q;
      REG_IM_PAD:     reg_rdata = 32'(im_pad_q);
      REG_IM_OUT_W:   reg_rdata = 32'(im_out_w_q);
      REG_IM_START:   reg_rdata = im_start_q;
      default:        reg_rdata = '0;
    endcase
  end

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      rvalid_q <= 1'b0;
      err_q2   <= 1'b0;
      rbuf_q   <= 1'b0;
      rreg_q   <= '0;
    end else begin
      rvalid_q <= req_i;
      if (req_i) begin
        err_q2 <= bus_err;
        rbuf_q <= bus_rd & (bus_dec.sel != SelReg);
        rreg_q <= (we_i | bus_err) ? '0 : reg_rdata;
      end
    end
  end

  assign rdata_o  = rbuf_q ? e_rdata : rreg_q;
  assign rvalid_o = rvalid_q;
  assign err_o    = err_q2;

  if (N % 4 != 0) begin : g_unused_lanes
    logic unused_lanes;
    assign unused_lanes = ^{w_s_rdata[A_WORDS*32-1:N*8], a_s_rdata[A_WORDS*32-1:N*8]};
  end

  logic unused;
  assign unused = ^{addr_i[31:16], addr_i[1:0], core_busy, rq_in_ready, e_dec.half};

endmodule
