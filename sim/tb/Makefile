# Verilator testbench for the systolic array (sa_core) and requantization
# (sa_requant), checked against the C reference library in sw/lib.
#
#   make              lint the RTL, build and run the testbench (N = 4)
#   make N=8          same for an 8x8 array
#   make lint         Verilator lint only (-Wall)
#   make SEED=7       run with another random seed
#   make TRACE=1      also dump sim.fst (slower, separate build directory)

N         ?= 4
SEED      ?= 1
TRACE     ?= 0
VERILATOR ?= verilator
CC        ?= cc
ifeq ($(TRACE),1)
BUILD     ?= build/n$(N)-trace
else
BUILD     ?= build/n$(N)
endif

ROOT    := ../..
RTL_DIR := $(ROOT)/rtl/accel
SW_DIR  := $(ROOT)/sw/lib

RTL_SRCS := $(RTL_DIR)/sa_pe.sv $(RTL_DIR)/sa_delay.sv $(RTL_DIR)/sa_array.sv \
            $(RTL_DIR)/sa_core.sv $(RTL_DIR)/sa_requant.sv
TB_SRCS  := tb_top.sv
SW_SRCS  := $(SW_DIR)/src/gemm.c $(SW_DIR)/src/conv.c $(SW_DIR)/src/requant.c

SW_LIB   := $(abspath $(BUILD))/libsw.a
SIM      := $(BUILD)/obj_dir/Vtb_top

VFLAGS := --cc --exe --build -j 0 -Wall -GN=$(N) --top-module tb_top \
          --Mdir $(BUILD)/obj_dir -O3 \
          -CFLAGS "-std=c++17 -O2 -DACCEL_DIM=$(N) -I$(abspath $(SW_DIR)/include)"
ifeq ($(TRACE),1)
VFLAGS += --trace-fst
endif

.PHONY: all run lint clean

all: run

lint:
	$(VERILATOR) --lint-only -Wall -GN=$(N) --top-module sa_core $(filter-out %sa_requant.sv,$(RTL_SRCS))
	$(VERILATOR) --lint-only -Wall -GN=$(N) --top-module sa_requant $(RTL_DIR)/sa_requant.sv
	$(VERILATOR) --lint-only -Wall -GN=$(N) --top-module tb_top $(RTL_SRCS) $(TB_SRCS)

$(SW_LIB): $(SW_SRCS) $(wildcard $(SW_DIR)/include/*.h)
	@mkdir -p $(BUILD)/sw
	cd $(BUILD)/sw && $(CC) -O2 -std=c99 -Wall -Wextra -DACCEL_DIM=$(N) \
	    -I$(abspath $(SW_DIR)/include) -c $(abspath $(SW_SRCS))
	ar rcs $@ $(BUILD)/sw/*.o

$(SIM): $(RTL_SRCS) $(TB_SRCS) tb_main.cpp $(SW_LIB) Makefile
	$(VERILATOR) $(VFLAGS) $(RTL_SRCS) $(TB_SRCS) $(abspath tb_main.cpp) $(SW_LIB)

run: lint $(SIM)
	./$(SIM) $(SEED)

clean:
	rm -rf build
