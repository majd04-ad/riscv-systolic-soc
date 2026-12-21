// Ping-pong buffer: a RAM split into two halves by the top address bit,
// each half a simple dual-port RAM (sdp_ram), with two clients.
//
// own_i[h] gives half h to the "s" client (the accelerator's sequencer);
// otherwise it belongs to the "e" client (the bus and the DMA engine).
// Each client may only address halves it owns; the caller checks this.
// So one half can be filled or drained while the other is in use, with
// every half still a one-read, one-write RAM that any FPGA infers.
//
// Each client's read data comes from the half of its last read and, as
// with sdp_ram, holds until that client reads again (the other client
// reads the other half).
module pp_ram #(
  parameter int WIDTH = 32,   // multiple of 8
  parameter int DEPTH = 256,  // power of two, at least 2
  localparam int AW   = $clog2(DEPTH)
) (
  input  logic               clk_i,
  input  logic               rst_ni,
  input  logic [1:0]         own_i,

  input  logic               s_we_i,
  input  logic [AW-1:0]      s_waddr_i,
  input  logic [WIDTH/8-1:0] s_wbe_i,
  input  logic [WIDTH-1:0]   s_wdata_i,
  input  logic               s_re_i,
  input  logic [AW-1:0]      s_raddr_i,
  output logic [WIDTH-1:0]   s_rdata_o,

  input  logic               e_we_i,
  input  logic [AW-1:0]      e_waddr_i,
  input  logic [WIDTH/8-1:0] e_wbe_i,
  input  logic [WIDTH-1:0]   e_wdata_i,
  input  logic               e_re_i,
  input  logic [AW-1:0]      e_raddr_i,
  output logic [WIDTH-1:0]   e_rdata_o
);

  // Address bits within a half; a one-word half has a single address 0.
  localparam int HAW = (AW > 1) ? AW - 1 : 1;

  logic [WIDTH-1:0] rdata [2];
  logic             s_rhalf_q, e_rhalf_q;

  for (genvar h = 0; h < 2; h++) begin : g_half
    logic               we, re;
    logic [HAW-1:0]     waddr, raddr;
    logic [WIDTH/8-1:0] wbe;
    logic [WIDTH-1:0]   wdata;

    always_comb begin
      if (own_i[h]) begin
        we    = s_we_i & (s_waddr_i[AW-1] == 1'(h));
        re    = s_re_i & (s_raddr_i[AW-1] == 1'(h));
        waddr = (AW > 1) ? HAW'(s_waddr_i) : '0;
        raddr = (AW > 1) ? HAW'(s_raddr_i) : '0;
        wbe   = s_wbe_i;
        wdata = s_wdata_i;
      end else begin
        we    = e_we_i & (e_waddr_i[AW-1] == 1'(h));
        re    = e_re_i & (e_raddr_i[AW-1] == 1'(h));
        waddr = (AW > 1) ? HAW'(e_waddr_i) : '0;
        raddr = (AW > 1) ? HAW'(e_raddr_i) : '0;
        wbe   = e_wbe_i;
        wdata = e_wdata_i;
      end
    end

    sdp_ram #(
      .WIDTH(WIDTH),
      .DEPTH(DEPTH / 2)
    ) u_ram (
      .clk_i,
      .we_i   (we),
      .waddr_i(waddr),
      .wbe_i  (wbe),
      .wdata_i(wdata),
      .re_i   (re),
      .raddr_i(raddr),
      .rdata_o(rdata[h])
    );
  end

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      s_rhalf_q <= 1'b0;
      e_rhalf_q <= 1'b0;
    end else begin
      if (s_re_i) s_rhalf_q <= s_raddr_i[AW-1];
      if (e_re_i) e_rhalf_q <= e_raddr_i[AW-1];
    end
  end

  assign s_rdata_o = rdata[s_rhalf_q];
  assign e_rdata_o = rdata[e_rhalf_q];

  if (DEPTH < 2 || (1 << AW) != DEPTH) begin : g_bad_depth
    $error("pp_ram: DEPTH must be a power of two, at least 2");
  end

endmodule
