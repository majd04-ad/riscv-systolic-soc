// Verilator main for the project SoC (rtl/soc/soc_top.sv).
//
// Derived from the Ibex Simple System harness
// (third_party/ibex/examples/simple_system/ibex_simple_system.cc),
// Copyright lowRISC contributors, Apache-2.0. Same command line:
//
//   Vsoc_top --meminit=ram,<program.elf>
//
// Text the program prints goes to ibex_simple_system.log, as on the
// Simple System, so the benchmark scripts work with either.
// SPDX-License-Identifier: Apache-2.0

#include <fstream>
#include <iostream>

#include "Vsoc_top__Syms.h"
#include "ibex_pcounts.h"
#include "verilated_toplevel.h"
#include "verilator_memutil.h"
#include "verilator_sim_ctrl.h"

int main(int argc, char **argv) {
  soc_top top;
  VerilatorMemUtil memutil;
  MemArea ram("TOP.soc_top.u_ram.u_ram.gen_generic.u_impl_generic",
              1024 * 1024 / 4, 4);
  VerilatorSimCtrl &simctrl = VerilatorSimCtrl::GetInstance();
  bool exit_app = false;

  simctrl.SetTop(&top, &top.IO_CLK, &top.IO_RST_N,
                 VerilatorSimCtrlFlags::ResetPolarityNegative);
  memutil.RegisterMemoryArea("ram", 0x0, &ram);
  simctrl.RegisterExtension(&memutil);

  int ret = simctrl.ParseCommandArgs(argc, argv, exit_app);
  if (exit_app)
    return ret;

  std::cout << "Simulation of Ibex + sa_accel" << std::endl
            << "=============================" << std::endl
            << std::endl;
  simctrl.RunSimulation();

  if (!simctrl.WasSimulationSuccessful())
    return 1;

  svSetScope(svGetScopeFromName("TOP.soc_top"));
  std::cout << "\nPerformance Counters" << std::endl
            << "====================" << std::endl;
  std::cout << ibex_pcount_string(false);
  std::ofstream pcount_csv("ibex_simple_system_pcount.csv");
  pcount_csv << ibex_pcount_string(true);
  return 0;
}
