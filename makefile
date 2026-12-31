EXE ?= quark

ifeq ($(OS), Windows_NT)
	SUFFIX := .exe
	OSNAME := win
	OSFLAG := -Wl,--stack,16777216 -static
else
	SUFFIX :=
	OSNAME := linux
	OSFLAG :=
endif

BIN_X86_64_V1 := quark-$(OSNAME)-x86-64$(SUFFIX)
BIN_X86_64_V2 := quark-$(OSNAME)-x86-64-v2$(SUFFIX)
BIN_X86_64_V3 := quark-$(OSNAME)-x86-64-v3$(SUFFIX)

.PHONY: quark nnue nnue-pure check-nnue nano mini tcec nano-bench v1 v2 v3 release minifier check tuner clean lichess

quark:
	g++ -DNDEBUG -std=c++23 -O3 -march=native -pthread $(OSFLAG) src/main.cpp -o $(EXE)$(SUFFIX)

NET ?= nnue/build/mini_net.bin
NNUE_FLAGS ?= -march=native

NNUE_CXX = g++ -DOB_NNUE -include nnue/build/embedded.h -DNDEBUG -std=c++23 -O3 $(NNUE_FLAGS) -pthread $(OSFLAG)

.PHONY: embed-net
embed-net:
	mkdir -p nnue/build
	python3 nnue/embed.py "$(NET)" >nnue/build/embedded.h

nnue: embed-net
	$(NNUE_CXX) src/main.cpp -o quark-nnue$(SUFFIX)

nnue-pure: embed-net
	$(NNUE_CXX) -DNNUE_ONLY src/main.cpp -o quark-nnue-pure$(SUFFIX)

check-nnue: embed-net
	$(NNUE_CXX) -DOB_TEST src/main.cpp -o nnue/build/test$(SUFFIX)
	./nnue/build/test$(SUFFIX) test
	python3 tests/uci.py ./nnue/build/test$(SUFFIX)
	python3 nnue/test_nnue.py

FULL_NET ?= nnue/full/full_net.bin
FULL_META ?= $(dir $(FULL_NET))full_meta.h
FULL_MODE ?= native
FULL_OUT ?= quark-full

.PHONY: full check-full
full:
	python3 nnue/pack_full.py --net "$(FULL_NET)" --meta "$(FULL_META)" --mode $(FULL_MODE) --out "$(FULL_OUT)"

check-full: full
	python3 tests/uci.py "$(abspath $(FULL_OUT))" --startup-timeout 30

NANO_MODE ?= native
nano: minifier
	./compress.sh quark-nano $(NANO_MODE)

MINI_MODE ?= native
MINI_NET ?= nnue/mini/mini_net.bin
MINI_META ?= $(dir $(MINI_NET))mini_meta.h

mini:
	@if [ ! -f "$(MINI_NET)" ] || [ ! -f "$(MINI_META)" ]; then \
		echo "mini (32 KiB NNUE) weights not built yet. See nnue/README.md to train and export them." >&2; \
		exit 1; \
	fi
	python3 nnue/pack_mini.py --net "$(MINI_NET)" --meta "$(MINI_META)" --out quark-mini --mode $(MINI_MODE)

.PHONY: mini-bench mini-teacher mini-effort mini-lmr mini-checks mini-prune mini-reduced mini-adaptive
MINI_VARIANT_OUT = nnue/build/quark-mini-$*
mini-teacher mini-effort mini-lmr mini-checks mini-prune mini-reduced mini-adaptive: mini-%:
	$(MAKE) mini-bench MINI_SEARCH=$* MINI_BENCH_OUT=$(MINI_VARIANT_OUT)-bench
	python3 nnue/pack_mini.py --search $* --net "$(MINI_NET)" --meta "$(MINI_META)" --out $(MINI_VARIANT_OUT) --mode $(MINI_MODE)

# Keep the tuned benchmark and weights separate from the 96-unit build.
.PHONY: mini-tuned
mini-tuned:
	$(MAKE) mini-adaptive MINI_NET=nnue/mini/avonly/mini_net.bin MINI_META=nnue/mini/avonly/mini_meta.h \
	    MINI_VARIANT_OUT=nnue/build/quark-mini-tuned MINI_BENCH_NET=nnue/build/mini-tuned.raw

MINI_BENCH_NET ?= nnue/build/mini-bench.raw
MINI_BENCH_OUT ?= quark-mini-bench
mini-bench: minifier
	mkdir -p nnue/build
	./mini nnue-bench $(MINI_MODE) $$(grep -q '^#define NNUE_THREATS 1' "$(MINI_META)" && echo threats) $(MINI_SEARCH) | \
	    g++ -std=c++23 -O3 -march=native $(OSFLAG) -include "$(MINI_META)" -include nnue/mini_eval.h -xc++ - -o $(MINI_BENCH_OUT)$(SUFFIX)
	xz --format=lzma -dc "$(MINI_NET)" > "$(MINI_BENCH_NET)"

tcec: minifier
	./compress.sh quark-tcec tcec

nano-bench: minifier
	./mini bench $(NANO_MODE)
	g++ -DNDEBUG -std=c++23 -O3 -flto -march=native -pthread $(OSFLAG) mini.cpp -o quark-nano-bench$(SUFFIX)

v1:
	g++ -DNDEBUG -std=c++23 -O3 -march=x86-64 -pthread $(OSFLAG) src/main.cpp -o $(BIN_X86_64_V1)

v2:
	g++ -DNDEBUG -std=c++23 -O3 -march=x86-64-v2 -pthread $(OSFLAG) src/main.cpp -o $(BIN_X86_64_V2)

v3:
	g++ -DNDEBUG -std=c++23 -O3 -march=x86-64-v3 -pthread $(OSFLAG) src/main.cpp -o $(BIN_X86_64_V3)

release: clean v1 v2 v3 nano tcec

minifier:
	g++ -O3 -std=c++23 $(OSFLAG) minifier/*.cpp -o mini$(SUFFIX)

check:
	./check.sh

# Play the QuarkChess bot on Lichess (see lichess/README.md). Passes extra
# args through, e.g. `make lichess ARGS=-u` for the one-time BOT upgrade.
lichess:
	bash lichess/run.sh $(ARGS)

tuner:
	g++ -DUNICODE -O3 -std=c++23 $(OSFLAG) tuner/chess/*.cpp tuner/*.cpp -o tune$(SUFFIX)

clean:
	@rm -f -- $(EXE)$(SUFFIX)
	@rm -f -- quark-full
	@rm -f -- quark-nano
	@rm -f -- quark-mini
	@rm -f -- quark-nnue$(SUFFIX)
	@rm -f -- quark-nnue-pure$(SUFFIX)
	@rm -f -- quark-tcec
	@rm -f -- quark-nano-bench$(SUFFIX)
	@rm -f -- quark-mini-bench$(SUFFIX) nnue/build/mini-bench.raw nnue/build/mini-tuned.raw
	@rm -f -- $(foreach search,teacher effort lmr checks prune reduced adaptive tuned,nnue/build/quark-mini-$(search) nnue/build/quark-mini-$(search)-bench$(SUFFIX))
	@rm -f -- $(BIN_X86_64_V1)
	@rm -f -- $(BIN_X86_64_V2)
	@rm -f -- $(BIN_X86_64_V3)
	@rm -f -- mini$(SUFFIX)
	@rm -f -- tune$(SUFFIX)
	@rm -f -- mini.cpp
	@rm -f -- checkpoint.txt