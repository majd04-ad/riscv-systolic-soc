# Build the Verilator model of the project SoC (Ibex + sa_accel) with FuseSoC.
#
#   make                  CONFIG=small, N=4: build/<config>-n<N>/sim-verilator/Vsoc_top
#   make CONFIG=maxperf N=8
#
# CONFIG is an Ibex configuration from third_party/ibex/ibex_configs.yaml.
# Needs Verilator, libelf and the lowRISC FuseSoC/edalize forks
# (see docs/soc/accelerator.md).

CONFIG  ?= small
N       ?= 4
DEPTH   ?= 512
FUSESOC ?= fusesoc

ROOT    := $(abspath ../..)
IBEX    := $(ROOT)/third_party/ibex
BUILD   ?= $(abspath build/$(CONFIG)-n$(N)-d$(DEPTH))
SIM     := $(BUILD)/sim-verilator/Vsoc_top

.PHONY: all clean

all: $(SIM)

$(SIM): soc_top.core soc_sim.cc verilator_waiver.vlt $(wildcard $(ROOT)/rtl/*/*.sv)
	cd $(IBEX) && $(FUSESOC) --cores-root=$(IBEX) --cores-root=$(ROOT)/rtl --cores-root=$(CURDIR) \
	    run --target=sim --setup --build --build-root=$(BUILD) \
	    project418:soc:soc_top \
	    $$(python3 util/ibex_config.py $(CONFIG) fusesoc_opts) \
	    --AccelN=$(N) --AccelDepth=$(DEPTH)
	@echo "Built $(SIM)"

clean:
	rm -rf build
