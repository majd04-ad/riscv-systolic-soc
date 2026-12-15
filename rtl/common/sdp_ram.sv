// Simple dual-port RAM: one write port with byte enables and one read port
// with a registered output, on a single clock. Written in the generic style
// that Vivado, Quartus and Yosys all infer as block RAM; no vendor
// primitives.
//
// The read output only changes in a cycle with re_i set, so it holds the
// last word read. A read of the address being written in the same cycle
// returns the old contents.
module sdp_ram #(
  parameter int WIDTH = 32,   // multiple of 8
  parameter int DEPTH = 256
) (
  input  logic                                   clk_i,

  input  logic                                   we_i,
  input  logic [(DEPTH > 1 ? $clog2(DEPTH) : 1)-1:0] waddr_i,
  input  logic [WIDTH/8-1:0]                     wbe_i,
  input  logic [WIDTH-1:0]                       wdata_i,

  input  logic                                   re_i,
  input  logic [(DEPTH > 1 ? $clog2(DEPTH) : 1)-1:0] raddr_i,
  output logic [WIDTH-1:0]                       rdata_o
);

  logic [WIDTH-1:0] mem [DEPTH];

  always_ff @(posedge clk_i) begin
    if (we_i) begin
      for (int b = 0; b < WIDTH / 8; b++) begin
        if (wbe_i[b]) begin
          mem[waddr_i][b*8 +: 8] <= wdata_i[b*8 +: 8];
        end
      end
    end
  end

  always_ff @(posedge clk_i) begin
    if (re_i) begin
      rdata_o <= mem[raddr_i];
    end
  end

endmodule
