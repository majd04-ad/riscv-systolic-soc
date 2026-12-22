# Project 418: Ibex RISC-V + Systolic Array Accelerator

An FPGA platform that pairs the 32-bit [lowRISC Ibex](https://github.com/lowRISC/ibex) RISC-V core with a custom 2D systolic array accelerator over a memory-mapped bus. The CPU offloads dense matrix multiplication (GEMM) and im2col-transformed convolutions to the array.

Final engineering project by Majd and Jobran.

## Status

Early setup. First target is a 4x4 INT8 weight-stationary array (INT32 accumulation), parameterized so it can grow to 8x8. The array core and requantization stage are in `rtl/accel` with a Verilator testbench that checks them against the C library; see [docs/accel/systolic_array.md](docs/accel/systolic_array.md). It is connected to Ibex as a memory-mapped device with ping-pong on-chip buffers, a DMA engine on the bus and a C driver ([docs/soc/accelerator.md](docs/soc/accelerator.md)); the array's weights are double-buffered. With the DMA engine moving the data a 64^3 GEMM runs 162x faster than on the CPU alone, with the array busy 83% of the time, and, with the DMA engine also gathering the im2col patch rows from the HWC input, a whole convolution layer runs 102x to 159x faster than on the CPU ([docs/benchmarks/accel_im2col.md](docs/benchmarks/accel_im2col.md); earlier versions in [accel_dma.md](docs/benchmarks/accel_dma.md) and [accel_mmio.md](docs/benchmarks/accel_mmio.md)). The FPGA board is not chosen yet, so RTL stays vendor-neutral and board files live only under `fpga/`.

## Repository layout

| Path                | Contents                                                                                                                      |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `rtl/accel/`        | Systolic array: PE, NxN array, input skew, control FSM, tiling                                                                |
| `rtl/soc/`          | Accelerator bus wrapper (`sa_accel`: registers, buffers, sequencer) and SoC top (Ibex Simple System + accelerator); DMA later |
| `rtl/common/`       | Shared packages and small utility modules                                                                                     |
| `sw/lib/`           | Reference GEMM, im2col and requantization in C                                                                                |
| `sw/driver/` | Accelerator driver: `gemm_tile_accel` tile kernel, `gemm_i8_accel` (CPU copies), `gemm_i8_accel_dma` (DMA) and `conv2d_i8_accel_dma` (whole conv layer, im2col in hardware) |
| `sw/apps/`          | Test programs and benchmarks (GEMM, im2col convolution)                                                                       |
| `sim/tb/`           | Verilator testbench for the array core (`make -C sim/tb`, `N=8` for 8x8)                                                      |
| `sim/accel/`        | Verilator testbench for the bus wrapper with the real driver (`make -C sim/accel`)                                            |
| `sim/soc/`          | FuseSoC build of the full SoC simulator (`make -C sim/soc`)                                                                   |
| `sim/golden/`       | Python golden models used to check RTL results (`python3 sim/golden/check_golden.py`)                                         |
| `fpga/`             | Board-specific constraints and build scripts (added once a board is picked)                                                   |
| `docs/`             | Design notes, register map, reports                                                                                           |
| `third_party/ibex/` | Ibex core, git submodule pinned to tag `v2.1.0`                                                                               |

## Getting started

Clone with the Ibex submodule:

```sh
git clone --recurse-submodules <repo-url>
# or, in an existing clone:
git submodule update --init --recursive
```

Tools we expect to use:

- [Verilator](https://www.veripool.org/verilator/) 5.x for simulation
- [FuseSoC](https://github.com/olofk/fusesoc) (Ibex's build system), installed with `pip install -r third_party/ibex/python-requirements.txt`
- A RISC-V GCC toolchain (`riscv32-unknown-elf-gcc`, RV32IMC) for software
- The FPGA vendor toolchain for the chosen board

## Updating Ibex

Ibex is pinned to `v2.1.0`. To move to another tag:

```sh
cd third_party/ibex
git fetch --tags
git checkout <tag>
cd ../..
git add third_party/ibex
git commit -m "Bump Ibex to <tag>"
```

## License

Ibex is licensed under Apache 2.0 (see `third_party/ibex/LICENSE`). The license for this project's own code is MIT.
