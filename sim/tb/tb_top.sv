// Test harness for Verilator: sa_core and sa_requant side by side, with the
// packed lane vectors unpacked into arrays so the C++ side can index lanes.
module tb_top #(
  parameter int N = 4
) (
  input  logic        clk_i,
  input  logic        rst_ni,
  output logic [7:0]  dim_o,

  // sa_core
  input  logic        w_valid_i,
  output logic        w_ready_o,
  input  logic [7:0]  w_data_i [N],
  input  logic        a_valid_i,
  output logic        a_ready_o,
  input  logic [7:0]  a_data_i [N],
  input  logic [31:0] a_acc_i  [N],
  output logic        c_valid_o,
  input  logic        c_ready_i,
  output logic [31:0] c_data_o [N],
  output logic        busy_o,

  // sa_requant
  input  logic [31:0] rq_multiplier_i,
  input  logic [5:0]  rq_shift_i,
  input  logic [31:0] rq_zero_point_i,
  input  logic        rq_relu_i,
  input  logic        rq_in_valid_i,
  output logic        rq_in_ready_o,
  input  logic [31:0] rq_in_data_i [N],
  output logic        rq_out_valid_o,
  input  logic        rq_out_ready_i,
  output logic [7:0]  rq_out_data_o [N]
);

  logic [N-1:0][7:0]  w_data, a_data, rq_out_data;
  logic [N-1:0][31:0] a_acc, c_data, rq_in_data;

  assign dim_o = 8'(N);

  for (genvar x = 0; x < N; x++) begin : g_lanes
    assign w_data[x]        = w_data_i[x];
    assign a_data[x]        = a_data_i[x];
    assign a_acc[x]         = a_acc_i[x];
    assign c_data_o[x]      = c_data[x];
    assign rq_in_data[x]    = rq_in_data_i[x];
    assign rq_out_data_o[x] = rq_out_data[x];
  end

  sa_core #(
    .N(N)
  ) u_core (
    .clk_i,
    .rst_ni,
    .w_valid_i,
    .w_ready_o,
    .w_data_i (w_data),
    .a_valid_i,
    .a_ready_o,
    .a_data_i (a_data),
    .a_acc_i  (a_acc),
    .c_valid_o,
    .c_ready_i,
    .c_data_o (c_data),
    .busy_o
  );

  sa_requant #(
    .N(N)
  ) u_requant (
    .clk_i,
    .rst_ni,
    .multiplier_i (rq_multiplier_i),
    .shift_i      (rq_shift_i),
    .zero_point_i (rq_zero_point_i),
    .relu_i       (rq_relu_i),
    .in_valid_i   (rq_in_valid_i),
    .in_ready_o   (rq_in_ready_o),
    .in_data_i    (rq_in_data),
    .out_valid_o  (rq_out_valid_o),
    .out_ready_i  (rq_out_ready_i),
    .out_data_o   (rq_out_data)
  );

endmodule
