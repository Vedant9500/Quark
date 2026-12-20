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

.PHONY: quark nnue nnue-pure check-nnue nano mini tcec nano-bench v1 v2 v3 release minifier check tuner clean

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

nano: minifier
	./mini | ./compress.sh | cat launcher.sh - >quark-nano
	chmod +x quark-nano
	@echo compressed size: `du -b quark-nano`

mini:
	@if [ ! -f nnue/build/mini_net.bin ] || [ ! -f nnue/build/mini_meta.h ]; then \
		echo "mini (32 KiB NNUE) weights not built yet. See nnue/README.md to train and export them." >&2; \
		exit 1; \
	fi
	python3 nnue/pack_mini.py --net nnue/build/mini_net.bin --meta nnue/build/mini_meta.h --out quark-mini

tcec: minifier
	./mini tcec | ./compress.sh | cat launcher.sh - >quark-tcec
	chmod +x quark-tcec
	@echo compressed size: `du -b quark-tcec`

nano-bench: minifier
	./mini bench
	g++ -DNDEBUG -std=c++23 -O3 -march=native -pthread $(OSFLAG) mini.cpp -o quark-nano-bench$(SUFFIX)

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

tuner:
	g++ -DUNICODE -O3 -std=c++23 $(OSFLAG) tuner/chess/*.cpp tuner/*.cpp -o tune$(SUFFIX)

clean:
	@rm -f -- $(EXE)$(SUFFIX)
	@rm -f -- quark-nano
	@rm -f -- quark-mini
	@rm -f -- quark-nnue$(SUFFIX)
	@rm -f -- quark-nnue-pure$(SUFFIX)
	@rm -f -- quark-tcec
	@rm -f -- quark-nano-bench$(SUFFIX)
	@rm -f -- quark-mini-bench$(SUFFIX)
	@rm -f -- $(BIN_X86_64_V1)
	@rm -f -- $(BIN_X86_64_V2)
	@rm -f -- $(BIN_X86_64_V3)
	@rm -f -- mini$(SUFFIX)
	@rm -f -- tune$(SUFFIX)
	@rm -f -- mini.cpp
	@rm -f -- checkpoint.txt