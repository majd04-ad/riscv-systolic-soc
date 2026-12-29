// DMA engine of the systolic array accelerator: a 2D copy between system
// memory, reached as a host on the Simple System bus, and the
// accelerator's own buffers, reached through a local port.
//
// A transfer copies ROWS rows of BYTES bytes:
//
//   to the accelerator (dir_i = 0):
//     loc + r * loc_stride + 4w  <-  word w of the BYTES bytes at ext + r * ext_stride
//   from the accelerator (dir_i = 1):
//     ext + r * ext_stride + 4w  <-  loc + r * loc_stride + 4w
//
// for r < ROWS and w < ceil(BYTES / 4). Local addresses must be word
// aligned. Going to the accelerator, external rows may start at any byte:
// the engine reads the aligned words that cover the row, and only those,
// and shifts the bytes into place, so im2col patch rows of any length can
// be fetched directly. Bytes of the last local word past BYTES are filled
// with whatever follows the row in memory (or zero past its last word).
// Going from the accelerator, external addresses and strides must be word
// aligned; the last word of each row is written with byte enables, so
// exactly BYTES bytes per row land in memory. A stride of 0 repeats a row
// (to broadcast a bias, for example).
//
// Bus side: the req/gnt/rvalid protocol of the Ibex Simple System
// (shared/rtl/bus.sv). A request is held until granted; the response comes
// in the next cycle. With the bus to itself the engine moves a word every
// cycle. Local side: a request is granted (loc_gnt_i) unless the CPU uses
// the buffers in that cycle; read data arrives in the next cycle;
// loc_err_i, with the grant, refuses an address (unmapped, or in a buffer
// half the running sequencer owns).
//
// im2col gather (im2col_i = 1, memory to accelerator only): instead of
// copying rows, the engine builds ROWS rows of the im2col patch matrix of
// an HWC INT8 tensor at ext, without the matrix ever existing in memory.
// Local row r is the receptive field of output pixel r counted from
// (ox0, oy0) in row-major order (out_w pixels per output row): for
// ky < k_h, kx < k_w, c < in_c, byte (ky * k_w + kx) * in_c + c is
//
//   in[(iy * in_w + ix) * in_c + c]   with iy = oy * stride_h - pad_h + ky,
//                                          ix = ox * stride_w - pad_w + kx
//
// or 0 where (iy, ix) falls in the padding. A row is k_h * k_w * in_c bytes
// (bytes_i and ext_stride_i are not used). The engine walks the window by
// kernel row: each kernel row is one run of k_w * in_c bytes that is
// contiguous in the input, minus the columns that fall in the padding, so
// it reads only the aligned words that cover the valid bytes, inserts the
// zeros itself, and packs the bytes into local words at any alignment.
// Bytes of the last local word past the row end are written as zero.
// Before the first word it spends a few cycles deriving the walk
// parameters with one shared multiplier.
//
// A bus error, a refused local address, misaligned parameters or a
// transfer whose local rows would run past the 64 kB window end the
// transfer with err_o set; so do an im2col transfer to memory, out_w = 0,
// ox0 >= out_w and im2col rows over 65535 bytes. done_o is set when a
// transfer ends, with or without error; both are cleared by the next
// start, and done_o also by done_clr_i (ignored while busy, so a transfer
// that ends in the same cycle keeps it set).
module sa_dma (
  input  logic        clk_i,
  input  logic        rst_ni,

  // Configuration, sampled at start_i (the im2col fields are read during
  // the transfer's set-up and must not change while busy_o is set)
  input  logic        start_i,
  input  logic        done_clr_i,     // clear done_o (the CPU acknowledged it)
  input  logic        dir_i,          // 0: memory -> accelerator, 1: accelerator -> memory
  input  logic        im2col_i,
  input  logic [31:0] ext_i,
  input  logic [15:0] loc_i,
  input  logic [15:0] bytes_i,
  input  logic [15:0] rows_i,
  input  logic [31:0] ext_stride_i,
  input  logic [15:0] loc_stride_i,
  input  logic [15:0] im_in_h_i,
  input  logic [15:0] im_in_w_i,
  input  logic [15:0] im_in_c_i,
  input  logic [7:0]  im_k_h_i,
  input  logic [7:0]  im_k_w_i,
  input  logic [7:0]  im_stride_h_i,
  input  logic [7:0]  im_stride_w_i,
  input  logic [7:0]  im_pad_h_i,
  input  logic [7:0]  im_pad_w_i,
  input  logic [15:0] im_out_w_i,
  input  logic [15:0] im_ox0_i,
  input  logic [15:0] im_oy0_i,
  output logic        busy_o,
  output logic        done_o,
  output logic        err_o,

  // Bus host port
  output logic        host_req_o,
  input  logic        host_gnt_i,
  output logic [31:0] host_addr_o,
  output logic        host_we_o,
  output logic [3:0]  host_be_o,
  output logic [31:0] host_wdata_o,
  input  logic        host_rvalid_i,
  input  logic [31:0] host_rdata_i,
  input  logic        host_err_i,

  // Local port into the accelerator buffers
  output logic        loc_req_o,
  input  logic        loc_gnt_i,
  input  logic        loc_err_i,
  output logic        loc_we_o,
  output logic [15:0] loc_addr_o,
  output logic [31:0] loc_wdata_o,
  input  logic [31:0] loc_rdata_i
);

  localparam int FIFO_DEPTH = 4;

  // ---------------------------------------------------------------------
  // Transfer state
  // ---------------------------------------------------------------------

  logic        busy_q, done_q, err_q;
  logic        dir_q;
  logic [15:0] bytes_q, rows_q, loc_stride_q;
  logic [31:0] ext_stride_q;
  logic [14:0] nw_out;           // local words per row

  assign nw_out = 15'((32'(bytes_q) + 3) >> 2);

  // Words to read from memory for a row that starts at byte offset off.
  function automatic logic [14:0] src_words(logic [1:0] off, logic [15:0] bytes);
    return 15'((32'(off) + 32'(bytes) + 3) >> 2);
  endfunction

  // ---------------------------------------------------------------------
  // FIFO between the reading and the writing side
  // ---------------------------------------------------------------------

  // An im2col entry also says which bytes of the word to take: n bytes
  // (1 to 4) from byte lo, and whether they end a local row.
  typedef struct packed {
    logic       eor;
    logic [2:0] n;
    logic [1:0] lo;
  } chunk_t;

  logic [31:0] fifo_q [FIFO_DEPTH];
  chunk_t      fifo_meta_q [FIFO_DEPTH];
  logic [1:0]  fifo_rp_q, fifo_wp_q;
  logic [2:0]  fifo_cnt_q;
  logic        push, pop;
  logic [31:0] push_data, head;
  chunk_t      push_meta, head_meta;
  logic        fifo_empty;

  assign head       = fifo_q[fifo_rp_q];
  assign head_meta  = fifo_meta_q[fifo_rp_q];
  assign fifo_empty = (fifo_cnt_q == '0);

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      fifo_rp_q  <= '0;
      fifo_wp_q  <= '0;
      fifo_cnt_q <= '0;
    end else if (start_i && !busy_q) begin
      fifo_rp_q  <= '0;
      fifo_wp_q  <= '0;
      fifo_cnt_q <= '0;
    end else begin
      if (push) fifo_wp_q <= fifo_wp_q + 1'b1;
      if (pop)  fifo_rp_q <= fifo_rp_q + 1'b1;
      fifo_cnt_q <= fifo_cnt_q + 3'(push) - 3'(pop);
    end
  end

  always_ff @(posedge clk_i) begin
    if (push) begin
      fifo_q[fifo_wp_q]      <= push_data;
      fifo_meta_q[fifo_wp_q] <= push_meta;
    end
  end

  // ---------------------------------------------------------------------
  // Reading side: memory (dir 0) or local buffers (dir 1)
  // ---------------------------------------------------------------------

  logic        src_done_q;
  logic [15:0] src_row_q;
  logic [14:0] src_word_q;
  logic [31:0] src_ext_q;        // byte address of the current row
  logic [15:0] src_loc_q;
  logic [14:0] src_nw;
  logic        src_req, src_fire;
  logic        rd_pend_q;        // a read was granted last cycle

  assign src_nw  = dir_q ? nw_out : src_words(src_ext_q[1:0], bytes_q);
  // Room in the FIFO for this read and the one in flight.
  assign src_req = busy_q & ~err_q & ~src_done_q &
                   (32'(fifo_cnt_q) + 32'(rd_pend_q) < FIFO_DEPTH);

  // ---------------------------------------------------------------------
  // Writing side: local buffers (dir 0) or memory (dir 1)
  // ---------------------------------------------------------------------

  logic        snk_done_q;
  logic [15:0] snk_row_q;
  logic [14:0] snk_word_q;
  logic [31:0] snk_ext_q;
  logic [15:0] snk_loc_q;
  logic [31:0] prev_q;           // previous source word, dir 0 unaligned rows
  logic        have_prev_q;
  logic [1:0]  snk_off;
  logic        need_cur, prime;
  logic        snk_avail, snk_req, snk_fire;
  logic [31:0] snk_data;
  logic [63:0] pair;
  logic        wr_pend_q;        // a bus write was granted last cycle
  logic [3:0]  last_be;

  assign snk_off = dir_q ? 2'b00 : snk_ext_q[1:0];
  // An unaligned row: the first source word only primes prev_q, and the
  // last output word may have no second source word.
  assign prime    = (snk_off != 2'b00) & ~have_prev_q;
  assign need_cur = (snk_off == 2'b00) |
                    (32'(snk_word_q) + 1 < 32'(src_words(snk_off, bytes_q)));
  assign pair     = {need_cur ? head : 32'h0, prev_q};
  assign snk_data = (snk_off == 2'b00) ? head : pair[32'(snk_off)*8 +: 32];
  assign snk_avail = busy_q & ~err_q & ~snk_done_q & ~prime & (~need_cur | ~fifo_empty);
  assign snk_req   = snk_avail;

  assign last_be = (bytes_q[1:0] == 2'b00) ? 4'hF : 4'((1 << bytes_q[1:0]) - 1);

  // ---------------------------------------------------------------------
  // im2col: set-up, window walk (reading side) and byte packer (writing side)
  // ---------------------------------------------------------------------

  // Set-up steps, one product per cycle (byte counts and offsets):
  //   0 wb    = in_w * in_c          bytes per input row
  //   1 seg   = k_w * in_c           bytes per kernel row
  //   2 xstep = stride_w * in_c      window move per output pixel
  //   3 padx  = pad_w * in_c
  //   4 kb    = k_h * seg            bytes per local row (K)
  //   5 ystep = stride_h * wb        window move per output row
  //   6 xb    = ox0 * xstep - padx   left edge of the window in its rows
  //   7 iytop = oy0 * stride_h - pad_h
  //   8 rowad = ext + iytop * wb     address of input row iytop
  //   9 span  = (rows - 1) * loc_stride, for the local range check

  logic        im_q, setup_q;
  logic [3:0]  step_q;
  logic [31:0] mul_a, mul_b, prod;
  logic [31:0] wb_q, seg_q, xstep_q, padx_q, kb_q, ystep_q;
  logic [31:0] xb_q, iytop_q, rowad_q;   // xb_q and iytop_q are signed
  logic [31:0] iy_q, segad_q;            // current kernel row: input row, its address
  logic [15:0] ox_q;
  logic [7:0]  ky_q;
  logic [31:0] pos_q;                    // byte within the kernel row

  always_comb begin
    unique case (step_q)
      4'd0:    begin mul_a = 32'(im_in_w_i);     mul_b = 32'(im_in_c_i); end
      4'd1:    begin mul_a = 32'(im_k_w_i);      mul_b = 32'(im_in_c_i); end
      4'd2:    begin mul_a = 32'(im_stride_w_i); mul_b = 32'(im_in_c_i); end
      4'd3:    begin mul_a = 32'(im_pad_w_i);    mul_b = 32'(im_in_c_i); end
      4'd4:    begin mul_a = 32'(im_k_h_i);      mul_b = seg_q;          end
      4'd5:    begin mul_a = 32'(im_stride_h_i); mul_b = wb_q;           end
      4'd6:    begin mul_a = 32'(im_ox0_i);      mul_b = xstep_q;        end
      4'd7:    begin mul_a = 32'(im_oy0_i);      mul_b = 32'(im_stride_h_i); end
      4'd8:    begin mul_a = iytop_q;            mul_b = wb_q;           end
      default: begin mul_a = 32'(rows_q) - 1;    mul_b = 32'(loc_stride_q); end
    endcase
  end

  // Low 32 bits, the same for signed and unsigned operands.
  assign prod = mul_a * mul_b;

  // The window's columns in the current output pixel, the same for every
  // kernel row: lz zero bytes (left padding), then d bytes from input row
  // byte ds, then zeros up to seg (right padding).
  logic signed [33:0] xb_s, seg_s, wb_s, xe_s, lz_s, ds_s, de_s, d_s;
  assign xb_s  = 34'($signed(xb_q));
  assign seg_s = $signed({2'b00, seg_q});
  assign wb_s  = $signed({2'b00, wb_q});
  assign xe_s  = xb_s + seg_s;
  assign lz_s  = (xb_s >= 0) ? 34'sd0 : ((-xb_s > seg_s) ? seg_s : -xb_s);
  assign ds_s  = (xb_s >= 0) ? xb_s : 34'sd0;
  assign de_s  = (xe_s < wb_s) ? xe_s : wb_s;
  assign d_s   = (de_s > ds_s) ? de_s - ds_s : 34'sd0;

  // The current kernel row: all zeros if its input row is in the padding.
  logic        y_valid;
  logic [31:0] k_lz, k_de, k_addr;
  assign y_valid = ($signed(iy_q) >= 0) && ($signed(iy_q) < $signed({16'b0, im_in_h_i}));
  assign k_lz    = y_valid ? 32'(lz_s) : seg_q;
  assign k_de    = y_valid ? 32'(lz_s + d_s) : seg_q;
  assign k_addr  = segad_q + 32'(ds_s) + (pos_q - k_lz);

  // Next chunk of the kernel row: up to 4 zero bytes, or the bytes of one
  // aligned input word.
  logic        ch_zero, ch_seg_end, ch_eor;
  logic [1:0]  ch_lo;
  logic [2:0]  ch_n;
  logic [31:0] ch_rem, ch_cap;

  always_comb begin
    ch_zero = 1'b1;
    ch_lo   = 2'b00;
    ch_cap  = 32'd4;
    if (pos_q < k_lz) begin
      ch_rem = k_lz - pos_q;
    end else if (pos_q < k_de) begin
      ch_zero = 1'b0;
      ch_lo   = k_addr[1:0];
      ch_cap  = 32'd4 - 32'(k_addr[1:0]);
      ch_rem  = k_de - pos_q;
    end else begin
      ch_rem = seg_q - pos_q;
    end
    ch_n       = 3'((ch_rem < ch_cap) ? ch_rem : ch_cap);
    ch_seg_end = (pos_q + 32'(ch_n) == seg_q);
    ch_eor     = ch_seg_end & (ky_q == im_k_h_i - 1'b1);
  end

  logic im_src_req, im_src_fire;
  logic rd_zero_q;                       // the item issued last cycle was zeros
  chunk_t rd_meta_q;

  assign im_src_req = busy_q & im_q & ~setup_q & ~err_q & ~src_done_q &
                      (32'(fifo_cnt_q) + 32'(rd_pend_q) < FIFO_DEPTH);

  // Packer: bytes of the chunks in arrival order, emitted a word at a time
  // to the local row; the last word of a row goes out partial.
  logic [63:0] pk_q;
  logic [3:0]  pk_n_q;                   // bytes held, 0..8
  logic        row_end_q;                // last chunk of the row is in
  logic        im_snk_req, im_snk_fire, absorb;
  logic [3:0]  n_after;
  logic [63:0] pk_after, chunk64;
  logic [31:0] chunk_sh;

  assign im_snk_req = busy_q & im_q & ~setup_q & ~err_q & ~snk_done_q &
                      ((pk_n_q >= 4'd4) | (row_end_q & (pk_n_q != 4'd0)));
  assign n_after  = im_snk_fire ? ((pk_n_q >= 4'd4) ? pk_n_q - 4'd4 : 4'd0) : pk_n_q;
  assign pk_after = im_snk_fire ? {32'b0, pk_q[63:32]} : pk_q;
  assign absorb   = busy_q & im_q & ~setup_q & ~err_q & ~row_end_q & ~fifo_empty &
                    (n_after + 4'(head_meta.n) <= 4'd8);
  assign chunk_sh = head >> (32'(head_meta.lo) * 8);
  assign chunk64  = {32'b0, (head_meta.n >= 3'd4) ? chunk_sh :
                            chunk_sh & ((32'd1 << (32'(head_meta.n) * 8)) - 1)};

  // ---------------------------------------------------------------------
  // Ports
  // ---------------------------------------------------------------------

  always_comb begin
    host_req_o   = 1'b0;
    host_we_o    = 1'b0;
    host_be_o    = 4'hF;
    host_addr_o  = '0;
    host_wdata_o = '0;
    loc_req_o    = 1'b0;
    loc_we_o     = 1'b0;
    loc_addr_o   = '0;
    loc_wdata_o  = '0;
    src_fire     = 1'b0;
    snk_fire     = 1'b0;
    im_src_fire  = 1'b0;
    im_snk_fire  = 1'b0;

    if (im_q) begin
      // Zero chunks need no bus cycle.
      host_req_o  = im_src_req & ~ch_zero;
      host_addr_o = {k_addr[31:2], 2'b00};
      im_src_fire = im_src_req & (ch_zero | host_gnt_i);

      loc_req_o   = im_snk_req;
      loc_we_o    = 1'b1;
      loc_addr_o  = snk_loc_q + 16'({snk_word_q, 2'b00});
      loc_wdata_o = pk_q[31:0];
      im_snk_fire = im_snk_req & loc_gnt_i & ~loc_err_i;
    end else if (!dir_q) begin
      host_req_o  = src_req;
      host_addr_o = {src_ext_q[31:2], 2'b00} + {15'b0, src_word_q, 2'b00};
      src_fire    = src_req & host_gnt_i;

      loc_req_o   = snk_req;
      loc_we_o    = 1'b1;
      loc_addr_o  = snk_loc_q + 16'({snk_word_q, 2'b00});
      loc_wdata_o = snk_data;
      snk_fire    = snk_req & loc_gnt_i & ~loc_err_i;
    end else begin
      loc_req_o   = src_req;
      loc_addr_o  = src_loc_q + 16'({src_word_q, 2'b00});
      src_fire    = src_req & loc_gnt_i & ~loc_err_i;

      host_req_o   = snk_req;
      host_we_o    = 1'b1;
      host_addr_o  = snk_ext_q + {15'b0, snk_word_q, 2'b00};
      host_wdata_o = snk_data;
      host_be_o    = (snk_word_q == nw_out - 1'b1) ? last_be : 4'hF;
      snk_fire     = snk_req & host_gnt_i;
    end
  end

  logic loc_refused;
  assign loc_refused = loc_req_o & loc_gnt_i & loc_err_i;

  // Read data into the FIFO; the first word of an unaligned row goes to
  // prev_q instead (pop without a write).
  // im2col zero chunks enter the FIFO a cycle after issue, like a read, so
  // chunks stay in order.
  assign push      = dir_q ? rd_pend_q
                           : (rd_pend_q & (rd_zero_q | (host_rvalid_i & ~host_err_i)));
  assign push_data = dir_q ? loc_rdata_i : (rd_zero_q ? 32'h0 : host_rdata_i);
  assign push_meta = rd_meta_q;
  assign pop       = im_q ? absorb
                          : ((busy_q & ~err_q & prime & ~fifo_empty) | (snk_fire & need_cur));

  // ---------------------------------------------------------------------
  // Sequencing
  // ---------------------------------------------------------------------

  logic bus_error;
  assign bus_error = host_rvalid_i & host_err_i & ((rd_pend_q & ~rd_zero_q) | wr_pend_q);

  // The last local word must stay inside the 64 kB window: the 16-bit
  // local counters would otherwise wrap into another buffer.
  logic [33:0] loc_last;
  assign loc_last = 34'(loc_i) + (34'(rows_i) - 34'd1) * 34'(loc_stride_i) +
                    ((34'(bytes_i) + 34'd3) & ~34'd3) - 34'd4;

  logic bad_align, im_bad;
  assign bad_align = (loc_i[1:0] != 2'b00) | (loc_stride_i[1:0] != 2'b00) |
                     ((rows_i != '0) && (bytes_i != '0) && (loc_last > 34'hFFFC)) |
                     (dir_i & ((ext_i[1:0] != 2'b00) | (ext_stride_i[1:0] != 2'b00)));
  // im2col: the rest is checked at the end of the set-up.
  assign im_bad    = (loc_i[1:0] != 2'b00) | (loc_stride_i[1:0] != 2'b00) | dir_i;

  // End of the im2col set-up: row length and local range.
  logic [33:0] im_loc_last;
  logic        im_empty, im_refuse;
  assign im_loc_last = 34'(loc_i) + 34'(prod) + ((34'(kb_q) + 34'd3) & ~34'd3) - 34'd4;
  assign im_empty    = (kb_q == '0);
  assign im_refuse   = (kb_q > 32'hFFFF) | (im_out_w_i == '0) | (im_ox0_i >= im_out_w_i) |
                       (im_loc_last > 34'hFFFC);

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      busy_q       <= 1'b0;
      done_q       <= 1'b0;
      err_q        <= 1'b0;
      dir_q        <= 1'b0;
      bytes_q      <= '0;
      rows_q       <= '0;
      ext_stride_q <= '0;
      loc_stride_q <= '0;
      src_done_q   <= 1'b0;
      src_row_q    <= '0;
      src_word_q   <= '0;
      src_ext_q    <= '0;
      src_loc_q    <= '0;
      snk_done_q   <= 1'b0;
      snk_row_q    <= '0;
      snk_word_q   <= '0;
      snk_ext_q    <= '0;
      snk_loc_q    <= '0;
      prev_q       <= '0;
      have_prev_q  <= 1'b0;
      rd_pend_q    <= 1'b0;
      wr_pend_q    <= 1'b0;
      im_q         <= 1'b0;
      setup_q      <= 1'b0;
      step_q       <= '0;
      wb_q         <= '0;
      seg_q        <= '0;
      xstep_q      <= '0;
      padx_q       <= '0;
      kb_q         <= '0;
      ystep_q      <= '0;
      xb_q         <= '0;
      iytop_q      <= '0;
      rowad_q      <= '0;
      iy_q         <= '0;
      segad_q      <= '0;
      ox_q         <= '0;
      ky_q         <= '0;
      pos_q        <= '0;
      rd_zero_q    <= 1'b0;
      rd_meta_q    <= '0;
      pk_q         <= '0;
      pk_n_q       <= '0;
      row_end_q    <= 1'b0;
    end else if (!busy_q) begin
      rd_pend_q <= 1'b0;
      wr_pend_q <= 1'b0;
      rd_zero_q <= 1'b0;
      if (done_clr_i) begin
        done_q <= 1'b0;
      end
      if (start_i) begin
        done_q       <= 1'b0;
        err_q        <= 1'b0;
        dir_q        <= dir_i;
        im_q         <= im2col_i;
        bytes_q      <= bytes_i;
        rows_q       <= rows_i;
        ext_stride_q <= ext_stride_i;
        loc_stride_q <= loc_stride_i;
        src_row_q    <= '0;
        src_word_q   <= '0;
        src_ext_q    <= ext_i;
        src_loc_q    <= loc_i;
        snk_row_q    <= '0;
        snk_word_q   <= '0;
        snk_ext_q    <= ext_i;
        snk_loc_q    <= loc_i;
        have_prev_q  <= 1'b0;
        src_done_q   <= 1'b0;
        snk_done_q   <= 1'b0;
        setup_q      <= im2col_i;
        step_q       <= '0;
        pk_q         <= '0;
        pk_n_q       <= '0;
        row_end_q    <= 1'b0;
        if (im2col_i) begin
          if (im_bad) begin
            done_q <= 1'b1;
            err_q  <= 1'b1;
          end else if (rows_i == '0) begin
            done_q <= 1'b1;
          end else begin
            busy_q <= 1'b1;
          end
        end else if (bad_align) begin
          done_q <= 1'b1;
          err_q  <= 1'b1;
        end else if (rows_i == '0 || bytes_i == '0) begin
          done_q <= 1'b1;
        end else begin
          busy_q <= 1'b1;
        end
      end
    end else if (setup_q) begin
      step_q <= step_q + 1'b1;
      unique case (step_q)
        4'd0: wb_q    <= prod;
        4'd1: seg_q   <= prod;
        4'd2: xstep_q <= prod;
        4'd3: padx_q  <= prod;
        4'd4: kb_q    <= prod;
        4'd5: ystep_q <= prod;
        4'd6: xb_q    <= prod - padx_q;
        4'd7: iytop_q <= prod - 32'(im_pad_h_i);
        4'd8: rowad_q <= ext_i + prod;
        default: begin
          setup_q <= 1'b0;
          iy_q    <= iytop_q;
          segad_q <= rowad_q;
          ox_q    <= im_ox0_i;
          ky_q    <= '0;
          pos_q   <= '0;
          if (im_empty) begin
            busy_q <= 1'b0;
            done_q <= 1'b1;
          end else if (im_refuse) begin
            busy_q <= 1'b0;
            done_q <= 1'b1;
            err_q  <= 1'b1;
          end
        end
      endcase
    end else if (im_q) begin
      rd_pend_q <= im_src_fire;
      rd_zero_q <= im_src_fire & ch_zero;
      rd_meta_q <= '{eor: ch_eor, n: ch_n, lo: ch_lo};

      if (bus_error || loc_refused) begin
        err_q <= 1'b1;
      end

      // Reading side: walk the window, kernel row by kernel row.
      if (im_src_fire) begin
        if (!ch_seg_end) begin
          pos_q <= pos_q + 32'(ch_n);
        end else begin
          pos_q <= '0;
          if (!ch_eor) begin
            ky_q    <= ky_q + 1'b1;
            iy_q    <= iy_q + 1;
            segad_q <= segad_q + wb_q;
          end else begin
            // Next output pixel.
            ky_q      <= '0;
            src_row_q <= src_row_q + 1'b1;
            if (src_row_q == rows_q - 1'b1) begin
              src_done_q <= 1'b1;
            end
            if (ox_q == im_out_w_i - 1'b1) begin
              ox_q    <= '0;
              xb_q    <= 32'd0 - padx_q;
              iytop_q <= iytop_q + 32'(im_stride_h_i);
              rowad_q <= rowad_q + ystep_q;
              iy_q    <= iytop_q + 32'(im_stride_h_i);
              segad_q <= rowad_q + ystep_q;
            end else begin
              ox_q    <= ox_q + 1'b1;
              xb_q    <= xb_q + xstep_q;
              iy_q    <= iytop_q;
              segad_q <= rowad_q;
            end
          end
        end
      end

      // Writing side: pack, emit words, close rows.
      pk_q   <= pk_after | (absorb ? (chunk64 << (32'(n_after) * 8)) : 64'h0);
      pk_n_q <= n_after + (absorb ? 4'(head_meta.n) : 4'd0);
      if (absorb && head_meta.eor) begin
        row_end_q <= 1'b1;
      end
      if (im_snk_fire) begin
        if (row_end_q && pk_n_q <= 4'd4) begin
          row_end_q  <= 1'b0;
          snk_word_q <= '0;
          snk_row_q  <= snk_row_q + 1'b1;
          snk_loc_q  <= snk_loc_q + loc_stride_q;
          if (snk_row_q == rows_q - 1'b1) begin
            snk_done_q <= 1'b1;
          end
        end else begin
          snk_word_q <= snk_word_q + 1'b1;
        end
      end

      if ((snk_done_q || err_q) && !rd_pend_q) begin
        busy_q <= 1'b0;
        done_q <= 1'b1;
      end
    end else begin
      rd_pend_q <= src_fire;
      wr_pend_q <= snk_fire & dir_q;

      if (bus_error || loc_refused) begin
        err_q <= 1'b1;
      end

      // Reading side
      if (src_fire) begin
        if (src_word_q == src_nw - 1'b1) begin
          src_word_q <= '0;
          src_row_q  <= src_row_q + 1'b1;
          src_ext_q  <= src_ext_q + ext_stride_q;
          src_loc_q  <= src_loc_q + loc_stride_q;
          if (src_row_q == rows_q - 1'b1) begin
            src_done_q <= 1'b1;
          end
        end else begin
          src_word_q <= src_word_q + 1'b1;
        end
      end

      // Writing side
      if (busy_q && !err_q && prime && !fifo_empty) begin
        prev_q      <= head;
        have_prev_q <= 1'b1;
      end
      if (snk_fire) begin
        if (need_cur) begin
          prev_q <= head;
        end
        if (snk_word_q == nw_out - 1'b1) begin
          snk_word_q  <= '0;
          snk_row_q   <= snk_row_q + 1'b1;
          snk_ext_q   <= snk_ext_q + ext_stride_q;
          snk_loc_q   <= snk_loc_q + loc_stride_q;
          have_prev_q <= 1'b0;
          if (snk_row_q == rows_q - 1'b1) begin
            snk_done_q <= 1'b1;
          end
        end else begin
          snk_word_q <= snk_word_q + 1'b1;
        end
      end

      // Finished, or stopped by an error, once nothing is in flight.
      if ((snk_done_q || err_q) && !rd_pend_q && !wr_pend_q) begin
        busy_q <= 1'b0;
        done_q <= 1'b1;
      end
    end
  end

  assign busy_o = busy_q;
  assign done_o = done_q;
  assign err_o  = err_q;

endmodule
