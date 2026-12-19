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

.PHONY: quark mini tcec mini-bench v1 v2 v3 release minifier check tuner clean

quark:
	g++ -DNDEBUG -std=c++23 -O3 -march=native -pthread $(OSFLAG) src/main.cpp -o $(EXE)$(SUFFIX)

mini: minifier
	./mini | ./compress.sh | cat launcher.sh - >quark-mini
	chmod +x quark-mini
	@echo compressed size: `du -b quark-mini`

tcec: minifier
	./mini tcec | ./compress.sh | cat launcher.sh - >quark-tcec
	chmod +x quark-tcec
	@echo compressed size: `du -b quark-tcec`

mini-bench: minifier
	./mini bench
	g++ -DNDEBUG -std=c++23 -O3 -march=native -pthread $(OSFLAG) mini.cpp -o quark-mini-bench$(SUFFIX)

v1:
	g++ -DNDEBUG -std=c++23 -O3 -march=x86-64 -pthread $(OSFLAG) src/main.cpp -o $(BIN_X86_64_V1)

v2:
	g++ -DNDEBUG -std=c++23 -O3 -march=x86-64-v2 -pthread $(OSFLAG) src/main.cpp -o $(BIN_X86_64_V2)

v3:
	g++ -DNDEBUG -std=c++23 -O3 -march=x86-64-v3 -pthread $(OSFLAG) src/main.cpp -o $(BIN_X86_64_V3)

release: clean v1 v2 v3 mini tcec

minifier:
	g++ -O3 -std=c++23 $(OSFLAG) minifier/*.cpp -o mini$(SUFFIX)

check:
	./check.sh

tuner:
	g++ -DUNICODE -O3 -std=c++23 $(OSFLAG) tuner/chess/*.cpp tuner/*.cpp -o tune$(SUFFIX)

clean:
	@rm -f -- $(EXE)$(SUFFIX)
	@rm -f -- quark-mini
	@rm -f -- quark-tcec
	@rm -f -- quark-mini-bench$(SUFFIX)
	@rm -f -- $(BIN_X86_64_V1)
	@rm -f -- $(BIN_X86_64_V2)
	@rm -f -- $(BIN_X86_64_V3)
	@rm -f -- mini$(SUFFIX)
	@rm -f -- tune$(SUFFIX)
	@rm -f -- mini.cpp
	@rm -f -- checkpoint.txt