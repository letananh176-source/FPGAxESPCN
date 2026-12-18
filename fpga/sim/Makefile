# Created by letananh176
# ModelSim / Questa + GNU Make. Run from the project's sim/ directory.
# make all_wave                 Compile, choose a module, and open live waves.
# make all_wave TB_NAME=tb_top  Select a module directly.
# make help                     Show other targets.
.DEFAULT_GOAL := all_wave
SHELL := /bin/bash

TB_NAME ?=
TESTNAME ?=
RADIX ?= decimal
AUTO_FILES ?= 1
export TB_NAME TESTNAME RADIX

.PHONY: sim all all_wave build run wave drc filelists clean help

sim: all_wave
all: run

# Write one path per line. Quoting keeps spaces in file names intact.
filelists:
	@set -e; for dir in rtl tb; do \
		test -d "../$$dir" || { echo "Missing ../$$dir (run from sim/)." >&2; exit 1; }; \
		for src in "../$$dir"/*.v "../$$dir"/*.sv; do \
			if [ -f "$$src" ]; then printf '"%s"\n' "$$src"; fi; \
		done > "$$dir.f"; \
	done

# For package dependencies, edit the lists and run make with AUTO_FILES=0.
ifeq ($(AUTO_FILES),1)
build drc: filelists
endif

build:
	@test -s rtl.f || test -s tb.f || { echo "No HDL files in rtl.f or tb.f." >&2; exit 1; }
	@test -d work || vlib work
	@test -f modelsim.ini || vmap -c
	vmap work work
	@set -o pipefail; vlog +incdir+../rtl +incdir+../tb -f compile.f 2>&1 | tee compile.log

# In the GUI, keep the waveform open when a testbench calls $$finish.
all_wave: MODE = -gui -onfinish stop
all_wave: STARTUP = log -r /*; add wave -r -radix $$env(RADIX) sim:/*; run -all
run: MODE = -c -onfinish exit
run: STARTUP = onerror {quit -f -code 1}; log -r /*; run -all; quit -f

all_wave run: build
	@set -e; top="$$TB_NAME"; \
	if [ -z "$$top" ]; then \
		vsim -c -do 'vdir -lib work; quit -f'; \
		printf 'type module name (ex: tb_vending_fsm): '; \
		IFS= read -r top; \
	fi; \
	if [ -z "$$top" ]; then echo "Chua chon top module." >&2; exit 1; fi; \
	vsim $(MODE) -voptargs=+acc -wlf vsim.wlf -l "$${TESTNAME:-$$top}.log" \
		"work.$$top" -do '$(STARTUP)'

wave:
	@test -s vsim.wlf || { echo "Chua co waveform. Chay make all_wave hoac make run truoc." >&2; exit 1; }
	vsim -gui -view saved=vsim.wlf -do 'add wave -r -radix $$env(RADIX) saved:/*; view -undock wave; wave zoom full'

drc:
	@test -s rtl.f || { echo "No RTL sources in rtl.f." >&2; exit 1; }
	verilator --lint-only -Wall -I../rtl -f rtl.f

clean:
	@if [ -f work/_info ]; then rm -rf work; fi
	@rm -f -- *.ini *.log vsim.wlf transcript

help:
	@printf '%s\n' \
		'ModelSim simulation commands' \
		'Run these commands from the sim/ directory.' \
		'' \
		'Simulation' \
		'  make all_wave TB_NAME=tb_vending_fsm' \
		'    Compile the project, run the testbench in the ModelSim GUI, and display waveforms.' \
		'  make run TB_NAME=tb_vending_fsm' \
		'    Compile and run the testbench in the terminal. Waveforms are saved to vsim.wlf.' \
		'  make wave' \
		'    Reopen vsim.wlf after the previous simulation session has closed.' \
		'' \
		'Build and maintenance' \
		'  make build       Compile the RTL and testbenches.' \
		'  make filelists   Regenerate rtl.f and tb.f from ../rtl/ and ../tb/.' \
		'  make drc         Check the RTL with Verilator.' \
		'  make clean       Remove compiled files and generated simulation outputs.' \
		'' \
		'Usage notes' \
		'  TB_NAME is the module name declared in the testbench. Omit it to choose at the prompt.' \
		'  Use TB_NAME=module_name with no spaces around the equals sign.' \
		'  Build refreshes rtl.f and tb.f automatically. You can run make build directly.' \
		'  For a custom compile order, edit rtl.f and tb.f and add AUTO_FILES=0 when running Make.' \
		'    make all_wave TB_NAME=tb_vending_fsm AUTO_FILES=0' \
		'' \
		'Troubleshooting' \
		'  "make is not recognized" in PowerShell' \
		'    Open MSYS2 MSYS or MSYS2 UCRT64 and install GNU Make once.' \
		'      pacman -S --needed make' \
		'    Go to the sim/ directory and run make help to check the setup.' \
		'' \
		'  "empty variable name"' \
		'    Remove the spaces around the equals sign. Use the testbench module name without .v.' \
		'      make all_wave TB_NAME=tb_vending_fsm' \
		'' \
		'  "vlib: command not found" or Error 127 during build' \
		'    If vlib, vmap, vlog, or vsim is missing, add the ModelSim executable directory to PATH.' \
		'      export PATH="/c/intelFPGA_lite/18.1/modelsim_ase/win32aloem:$$PATH"' \
		'    Adjust the path if vlib.exe is in a different folder.' \
		'    Check that all four commands are available.' \
		'      command -v vlib vmap vlog vsim' \
		'    If the error returns in a new MSYS2 window, add the export line to ~/.bash_profile.' \
		'' \
		'  Waveform file (vsim.wlf) is missing' \
		'    Run make run or make all_wave first, then close that simulation session.' \
		'    Use make wave to reopen the saved waveform. make clean deletes vsim.wlf.' \
		'' \
		'  ModelSim shows the testbench source after the simulation stops' \
		'    The simulator may open the source at a stop statement. Click the Wave tab to see the signals.'
