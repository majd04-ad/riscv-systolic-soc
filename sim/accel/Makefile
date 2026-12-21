# Verilator testbench for the memory-mapped accelerator (rtl/soc/sa_accel.sv).
# The C driver in sw/driver runs unchanged against the RTL: its MMIO
# accesses become bus transactions on the model, one per cycle as on Ibex.
# Results are checked against the C reference library in sw/lib.
#
#   make              lint, build and run (N = 4, DEPTH = 256)
#   make N=8
#   make DEPTH=16     small buffers, so large GEMMs are split into runs
#   make SEED=7       another random seed
#   make TRACE=1      also dump sim.fst

N         ?= 4
DEPTH     ?= 256
SEED      ?= 1
TRACE     ?= 0
VERILATOR ?= verilator
CC        ?= cc
ifeq ($(TRACE),1)
BUILD     ?= build/n$(N)-d$(DEPTH)-trace
else
BUILD     ?= build/n$(N)-d$(DEPTH)
endif

ROOT     := ../..
SW_DIR   := $(ROOT)/sw

RTL_SRCS := $(ROOT)/rtl/common/sdp_ram.sv $(ROOT)/rtl/common/pp_ram.sv \
            $(addprefix $(ROOT)/rtl/accel/,sa_pe.sv sa_delay.sv sa_array.sv sa_core.sv sa_requant.sv) \
            $(ROOT)/rtl/soc/sa_dma.sv $(ROOT)/rtl/soc/sa_accel.sv
SW_SRCS  := $(SW_DIR)/lib/src/gemm.c $(SW_DIR)/lib/src/conv.c $(SW_DIR)/lib/src/requant.c \
            $(SW_DIR)/driver/src/sa_accel.c
SW_INC   := -I$(abspath $(SW_DIR)/lib/include) -I$(abspath $(SW_DIR)/driver/include)

SW_LIB   := $(abspath $(BUILD))/libsw.a
SIM      := $(BUILD)/obj_dir/Vsa_accel

VFLAGS := --cc --exe --build -j 0 -Wall -GN=$(N) -GDEPTH=$(DEPTH) --top-module sa_accel \
          --Mdir $(BUILD)/obj_dir -O3 \
          -CFLAGS "-std=c++17 -O2 -DACCEL_DIM=$(N) -DSA_ACCEL_MMIO_HOOKS $(SW_INC)"
ifeq ($(TRACE),1)
VFLAGS += --trace-fst -CFLAGS -DTRACE
endif

.PHONY: all run lint clean

all: run

lint:
	$(VERILATOR) --lint-only -Wall -GN=$(N) -GDEPTH=$(DEPTH) --top-module sa_accel $(RTL_SRCS)

$(SW_LIB): $(SW_SRCS) $(wildcard $(SW_DIR)/lib/include/*.h $(SW_DIR)/driver/include/*.h)
	@mkdir -p $(BUILD)/sw
	cd $(BUILD)/sw && $(CC) -O2 -std=c99 -Wall -Wextra -Wconversion -Werror \
	    -DACCEL_DIM=$(N) -DSA_ACCEL_MMIO_HOOKS $(SW_INC) -c $(abspath $(SW_SRCS))
	ar rcs $@ $(BUILD)/sw/*.o

$(SIM): $(RTL_SRCS) tb_accel.cpp $(SW_LIB) Makefile
	$(VERILATOR) $(VFLAGS) $(RTL_SRCS) $(abspath tb_accel.cpp) $(SW_LIB)

run: lint $(SIM)
	./$(SIM) $(SEED)

clean:
	rm -rf build
