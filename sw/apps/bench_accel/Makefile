# GEMM / im2col benchmark on the systolic array accelerator, for the
# project SoC (sim/soc). Run from this directory, or with
# make -C sw/apps/bench_accel.
#
#   make ibex        build bench_accel.elf for Ibex (RV32IMC)
#   make run SIM=<path to Vsoc_top>  [CONFIG=small]
#                    run in Verilator, check every output against the
#                    bench_cpu host reference, print speedup tables
#
# See docs/benchmarks/accel_mmio.md for how to build the simulator.

ACCEL_DIM ?= 4
OPT       ?= -O2
CONFIG    ?= small
BUILD     ?= build

ROOT       := $(abspath ../../..)
SW         := $(ROOT)/sw
BENCH_CPU  := $(SW)/apps/bench_cpu
SS_COMMON  := $(ROOT)/third_party/ibex/examples/sw/simple_system/common

SRCS       := bench_accel.c $(SW)/lib/src/gemm.c $(SW)/lib/src/conv.c \
              $(SW)/lib/src/requant.c $(SW)/driver/src/sa_accel.c \
              $(SW)/tests/test_util.c $(BENCH_CPU)/platform_ibex.c \
              $(SS_COMMON)/simple_system_common.c $(SS_COMMON)/crt0.S
HDRS       := $(wildcard $(SW)/lib/include/*.h $(SW)/driver/include/*.h \
                $(SW)/tests/*.h $(BENCH_CPU)/*.h)
CPPFLAGS   := -I$(BENCH_CPU) -I$(SW)/lib/include -I$(SW)/driver/include \
              -I$(SW)/tests -I$(SS_COMMON) -DACCEL_DIM=$(ACCEL_DIM)
WARN       := -Wall -Wextra -Wshadow -Werror

# Same toolchain settings as bench_cpu.
RV_CC      ?= $(shell command -v riscv32-unknown-elf-gcc >/dev/null 2>&1 \
                && echo riscv32-unknown-elf-gcc || echo riscv64-unknown-elf-gcc)
RV_PREFIX  := $(patsubst %gcc,%,$(RV_CC))
ARCH       ?= rv32imc_zicsr
RV_CFLAGS  := -march=$(ARCH) -mabi=ilp32 -mcmodel=medany -static $(OPT) -g \
              -ffreestanding -nostdlib -nostartfiles \
              -fno-tree-loop-distribute-patterns -std=gnu99 $(WARN)
empty      :=
space      := $(empty) $(empty)
IBEX_DIR   := $(BUILD)/ibex/dim$(ACCEL_DIM)$(subst $(space),,$(OPT))_$(ARCH)
IBEX_ELF   := $(IBEX_DIR)/bench_accel.elf
IBEX_LOG   := $(IBEX_DIR)/bench_$(CONFIG).log

# The CPU benchmark's host run provides the reference hashes.
HOST_LOG   := $(BENCH_CPU)/build/host/dim$(ACCEL_DIM)/bench.log

.PHONY: all ibex run clean

all: ibex

$(IBEX_ELF): $(SRCS) $(HDRS) $(SS_COMMON)/link.ld
	@mkdir -p $(dir $@)
	$(RV_CC) $(CPPFLAGS) $(RV_CFLAGS) -T $(SS_COMMON)/link.ld $(SRCS) -o $@
	$(RV_PREFIX)size $@

$(IBEX_DIR)/bench_accel.dis: $(IBEX_ELF)
	$(RV_PREFIX)objdump -d -S $< > $@

ibex: $(IBEX_ELF) $(IBEX_DIR)/bench_accel.dis

$(HOST_LOG): FORCE
	$(MAKE) -C $(BENCH_CPU) host ACCEL_DIM=$(ACCEL_DIM) BUILD=build

run: $(IBEX_ELF) $(HOST_LOG)
	@test -n "$(SIM)" || { echo "set SIM=<path to Vsoc_top>"; exit 1; }
	@mkdir -p $(IBEX_DIR)/sim_$(CONFIG)
	cd $(IBEX_DIR)/sim_$(CONFIG) && $(abspath $(SIM)) --meminit=ram,$(abspath $(IBEX_ELF)) > sim_stdout.txt
	cp $(IBEX_DIR)/sim_$(CONFIG)/ibex_simple_system.log $(IBEX_LOG)
	python3 compare.py $(HOST_LOG) $(IBEX_LOG)

FORCE:

clean:
	rm -rf $(BUILD)
