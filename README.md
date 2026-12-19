# Quark

Quark is a C++23 chess engine with a UCI interface.
The full engine keeps search history between moves, caches pawn evaluation,
and filters replies to check before scoring them. It uses BMI2 instructions
for sliding attacks when available at compile time.

## Build and run

Use GNU Make and a C++23 version of g++.

```sh
make quark
./quark bench
./quark perft 5
```

The native build targets the CPU that compiled it. Run `make v1`, `make v2`
or `make v3` for the corresponding x86-64 target.

Select the `quark` executable in a UCI chess GUI. For a quick terminal game,
run `./quark` and enter these commands.

```text
uci
isready
ucinewgame
position startpos
go wtime 30000 btime 30000
```

Wait for `bestmove` before sending the next position. Send `ucinewgame` between
games to clear the transposition table and move histories. Quark implements
a subset of UCI and generates only queen promotions.

## Mini and tests

On Linux, `make mini` builds `quark-mini` using Bash and xz. The launcher
compiles the embedded source with g++ at startup. Mini preserves the original
4 KiB engine. The performance changes described above apply to the full build.

Run `make check` to test move generation, compare mini against a reference
build, and verify the 4 KiB size limit. See the [experiment log](docs/EXPERIMENTS.md)
for benchmarks and match results.

## Acknowledgments

Thanks to the **c4ke** team for sharing the 4 KiB chess engine and minifier
that Quark builds on.
