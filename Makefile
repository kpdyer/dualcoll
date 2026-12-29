# Pure-CPU Makefile for dualcoll (AVX-512 / AVX2 / ARM64 NEON / Scalar)
CXX       ?= g++
KISSAT_CC ?= $(shell if printf '%s' "$(CXX)" | grep -q clang; then echo clang; elif command -v gcc >/dev/null 2>&1; then echo gcc; else echo clang; fi)
UNAME_M   := $(shell uname -m)
ifeq ($(filter arm64 aarch64,$(UNAME_M)),)
  ARCH_FLAGS ?= -march=native
else
  ARCH_FLAGS ?= -mcpu=native
endif
CXXFLAGS  ?= -O3 -std=c++17 $(ARCH_FLAGS) -Wall -Wextra -DNDEBUG -pthread
LDFLAGS   ?= -pthread
BUILD     := build
OUTPUT    := output
VERBOSE   ?= 0
NPROCS    ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
SAY        = printf '  %-7s %s\n' $(1) $(2)

ifeq ($(VERBOSE),1)
  RUN_Q = $(1)
else
  RUN_Q = ( $(1) ) >"$(2)" 2>&1 || { status=$$?; echo "Command failed (see $(2)):"; tail -n 40 "$(2)"; exit $$status; }
endif

# Vendored Kissat SAT solver (offline build; rev 8af8e56f174b778aef3aa45af9f739b2a5f492c2).
KISSAT_SOURCE    := $(CURDIR)/vendor/kissat
KISSAT_DIR       := $(BUILD)/sat/kissat
KISSAT_LIB       := $(KISSAT_DIR)/build/libkissat.a
KISSAT_SRC_STAMP := $(KISSAT_DIR)/.copied
KISSAT_FILES     := $(shell find $(KISSAT_SOURCE) -type f)
SAT_INCS         := -I$(KISSAT_DIR)/src

TABLE_PREFIX     ?= default
TABLE_OUTPUTS    := \
	$(BUILD)/a_table_$(TABLE_PREFIX).bin \
	$(BUILD)/d_table_$(TABLE_PREFIX).bin \
	$(BUILD)/d_nodes_$(TABLE_PREFIX).bin \
	$(BUILD)/eval_tables_$(TABLE_PREFIX).bin
CATALOG_CONFIG   := t_min=57;t_max=60;trials=100000000;min_count=5;max_cost=32.5;version=3
TABLE_CONFIG     := a=29.5/12;d=32.5/24/5000000/72;cb=32.5;intern=30.5;pen=6.0;bridge=0.09;rate=450000000;v=3
CATALOG_STAMP    := $(BUILD)/r4_catalog.config
TABLE_STAMP      := $(BUILD)/$(TABLE_PREFIX)_tables.config

BINARIES := \
	$(BUILD)/sha0_dvstar_cpu \
	$(BUILD)/m_rerand_cpu \
	$(BUILD)/solve_block_cpu \
	$(BUILD)/eval_cleanup \
	$(BUILD)/md5_bridge_daemon \
	$(BUILD)/gen_r4_catalog \
	$(BUILD)/build_tables

.PHONY: all deps catalog tables run pdfs multicollision verify clean

all: $(BINARIES)

$(BUILD):
	@mkdir -p $(BUILD)

$(KISSAT_SRC_STAMP): $(KISSAT_FILES) | $(BUILD)
	@rm -rf "$(KISSAT_DIR)"
	@mkdir -p "$(BUILD)/sat"
	@cp -Rp "$(KISSAT_SOURCE)" "$(KISSAT_DIR)"
	@touch "$@"

$(KISSAT_LIB): $(KISSAT_SRC_STAMP)
	@$(call SAY,build,"vendored Kissat")
	@$(call RUN_Q,cd "$(KISSAT_DIR)" && ./configure CC="$(KISSAT_CC)" && sed -i.bak 's|^\(CC=.*\)|\1 $(ARCH_FLAGS)|' build/makefile && rm -f build/makefile.bak && $(MAKE) -C build -j$(NPROCS) libkissat.a,$(BUILD)/kissat_build.log)

deps: $(KISSAT_LIB)

$(BUILD)/sha0_dvstar_cpu.o: src/sha0_dvstar/sha0_dvstar_cpu.cpp src/sha0_dvstar/r1_sat.h src/sha0_dvstar/ref_paths.h $(KISSAT_SRC_STAMP) | $(BUILD)
	@$(call SAY,build,"$(@F)")
	@$(CXX) $(CXXFLAGS) $(SAT_INCS) -c $< -o $@

$(BUILD)/sha0_dvstar_cpu: $(BUILD)/sha0_dvstar_cpu.o $(KISSAT_LIB) | $(BUILD)
	@$(call SAY,build,"$(@F)")
	@$(CXX) $(CXXFLAGS) $< $(KISSAT_LIB) -o $@ $(LDFLAGS)

$(BUILD)/md5_bridge_daemon.o: src/md5_bridge_daemon.cpp src/md5_common.h $(KISSAT_SRC_STAMP) | $(BUILD)
	@$(call SAY,build,"$(@F)")
	@$(CXX) $(CXXFLAGS) $(SAT_INCS) -c $< -o $@

$(BUILD)/md5_bridge_daemon: $(BUILD)/md5_bridge_daemon.o $(KISSAT_LIB) | $(BUILD)
	@$(call SAY,build,"$(@F)")
	@$(CXX) $(CXXFLAGS) $< $(KISSAT_LIB) -o $@ $(LDFLAGS)

$(BUILD)/build_tables: src/build_tables.cpp src/md5_common.h | $(BUILD)
	@$(call SAY,build,"$(@F)")
	@$(CXX) $(filter-out -O3,$(CXXFLAGS)) -O2 $< -o $@ $(LDFLAGS)

$(BUILD)/%: src/%.cpp src/md5_common.h | $(BUILD)
	@$(call SAY,build,"$(@F)")
	@$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

catalog: $(BUILD)/gen_r4_catalog
	@set -e; \
	if [ ! -s "$(BUILD)/r4_catalog.txt" ] || [ "$(BUILD)/gen_r4_catalog" -nt "$(BUILD)/r4_catalog.txt" ] || [ ! -f "$(CATALOG_STAMP)" ] || [ "$$(cat "$(CATALOG_STAMP)")" != '$(CATALOG_CONFIG)' ]; then \
		$(call SAY,tables,"MD5 round-4 catalog ($(NPROCS) threads)"); \
		$(call RUN_Q,./$(BUILD)/gen_r4_catalog --out $(BUILD)/r4_catalog.txt --t-min 57 --t-max 60 --trials 100000000 --min-count 5 --max-cost 32.5 --threads $(NPROCS),$(BUILD)/gen_r4_catalog.log); \
		printf '%s\n' '$(CATALOG_CONFIG)' > "$(CATALOG_STAMP)"; \
	fi

tables: catalog $(BUILD)/build_tables
	@set -e; need=0; \
	for f in $(TABLE_OUTPUTS); do [ -s "$$f" ] || need=1; done; \
	if [ ! -f "$(TABLE_STAMP)" ] || [ "$$(cat "$(TABLE_STAMP)")" != '$(TABLE_CONFIG)' ] || [ "$(BUILD)/build_tables" -nt "$(TABLE_STAMP)" ] || [ "$(BUILD)/r4_catalog.txt" -nt "$(TABLE_STAMP)" ] || [ "$$need" = 1 ]; then \
		$(call SAY,tables,"lookup tables ($(NPROCS) threads)"); \
		$(call RUN_Q,./$(BUILD)/build_tables --catalog $(BUILD)/r4_catalog.txt --out-dir $(BUILD) --prefix $(TABLE_PREFIX) --a-max-c 29.5 --a-max-k 12 --d-max-c 32.5 --d-max-k 24 --d-max-entries 5000000 --d-load-pct 72 --cb-max-c 32.5 --intern-max-c 30.5 --pen-w 6.0 --bridge-s 0.09 --md5-rate 450000000 --threads $(NPROCS),$(BUILD)/build_tables.log); \
		printf '%s\n' '$(TABLE_CONFIG)' > "$(TABLE_STAMP)"; \
	fi

run: all tables
	@python3 -B scripts/run_cpu_pipeline.py --randomize-run --table-prefix $(TABLE_PREFIX) --cpus $(NPROCS) \
		--out-a $(OUTPUT)/doc_a.pdf --out-b $(OUTPUT)/doc_b.pdf

pdfs:
	@$(MAKE) -s --no-print-directory -j$(NPROCS) all catalog
	@python3 -B scripts/run_cpu_pipeline.py --ensure-tables --randomize-run --table-prefix $(TABLE_PREFIX) --cpus $(NPROCS) \
		--out-a $(OUTPUT)/doc_a.pdf --out-b $(OUTPUT)/doc_b.pdf

MC_LEVELS ?= 10
MC_SEED   ?= 202612
MC_OUT    ?= $(OUTPUT)/chain_1024.json

multicollision: all tables
	@python3 -B scripts/run_multicollision.py --levels $(MC_LEVELS) --seed $(MC_SEED) --threads $(NPROCS) \
		--table-prefix $(TABLE_PREFIX) --out $(MC_OUT)

verify:
	@python3 -B scripts/verify.py

clean:
	rm -rf $(BUILD) $(OUTPUT)
