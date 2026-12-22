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
// A bus error, a refused local address, misaligned parameters or a
// transfer whose local rows would run past the 64 kB window end the
// transfer with err_o set. done_o is set when a transfer ends, with or
// without error; both are cleared by the next start.
module sa_dma (
  input  logic        clk_i,
  input  logic        rst_ni,

  // Configuration, sampled at start_i
  input  logic        start_i,
  input  logic        dir_i,          // 0: memory -> accelerator, 1: accelerator -> memory
  input  logic [31:0] ext_i,
  input  logic [15:0] loc_i,
  input  logic [15:0] bytes_i,
  input  logic [15:0] rows_i,
  input  logic [31:0] ext_stride_i,
  input  logic [15:0] loc_stride_i,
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

  logic [31:0] fifo_q [FIFO_DEPTH];
  logic [1:0]  fifo_rp_q, fifo_wp_q;
  logic [2:0]  fifo_cnt_q;
  logic        push, pop;
  logic [31:0] push_data, head;
  logic        fifo_empty;

  assign head       = fifo_q[fifo_rp_q];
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
    if (push) fifo_q[fifo_wp_q] <= push_data;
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

    if (!dir_q) begin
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
  assign push      = dir_q ? rd_pend_q : (host_rvalid_i & rd_pend_q & ~host_err_i);
  assign push_data = dir_q ? loc_rdata_i : host_rdata_i;
  assign pop       = (busy_q & ~err_q & prime & ~fifo_empty) | (snk_fire & need_cur);

  // ---------------------------------------------------------------------
  // Sequencing
  // ---------------------------------------------------------------------

  logic bus_error;
  assign bus_error = host_rvalid_i & host_err_i & (rd_pend_q | wr_pend_q);

  // The last local word must stay inside the 64 kB window: the 16-bit
  // local counters would otherwise wrap into another buffer.
  logic [33:0] loc_last;
  assign loc_last = 34'(loc_i) + (34'(rows_i) - 34'd1) * 34'(loc_stride_i) +
                    ((34'(bytes_i) + 34'd3) & ~34'd3) - 34'd4;

  logic bad_align;
  assign bad_align = (loc_i[1:0] != 2'b00) | (loc_stride_i[1:0] != 2'b00) |
                     ((rows_i != '0) && (bytes_i != '0) && (loc_last > 34'hFFFC)) |
                     (dir_i & ((ext_i[1:0] != 2'b00) | (ext_stride_i[1:0] != 2'b00)));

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
    end else if (!busy_q) begin
      rd_pend_q <= 1'b0;
      wr_pend_q <= 1'b0;
      if (start_i) begin
        done_q       <= 1'b0;
        err_q        <= 1'b0;
        dir_q        <= dir_i;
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
        if (bad_align) begin
          done_q <= 1'b1;
          err_q  <= 1'b1;
        end else if (rows_i == '0 || bytes_i == '0) begin
          done_q <= 1'b1;
        end else begin
          busy_q <= 1'b1;
        end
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
