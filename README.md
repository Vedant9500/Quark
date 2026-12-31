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
go wtime 30000 btime 30000 winc 200 binc 200
```

The full engine accepts `movestogo` with the clocks. For analysis, try
`go depth 12`, `go nodes 100000`, `go movetime 500` (milliseconds), or
`go infinite`. Send `stop` to interrupt a search. A `go ponder` search starts
its clock on `ponderhit`. Hash sizes are in MiB. Threads range from 1 to 128.

The full engine defaults to one thread. To try four workers with a shared
16 MiB table, send these commands after `uci` and before `isready`.

```text
setoption name Threads value 4
setoption name Hash value 16
```

The workers share search results through the transposition table. For timed
searches they also vote on the final move using completed iterations.
`go depth` keeps the main worker's result. UCI node counts and NPS include
the helpers, so they can include repeated work. `./quark bench` remains
single-threaded. To compare completed depth and throughput across 12
openings at 100 ms per move, run

```sh
python3 scripts/threads.py ./quark tests/openings.fen --threads 1 2 4 8
```

Wait for `bestmove` before sending the next position. Send `ucinewgame` between
games to clear the transposition table and move histories. Quark implements
a subset of UCI. Both builds generate all four promotions and count three
occurrences for a repetition draw during search. The full engine also detects
insufficient material and hashes en passant only when a legal capture exists.

## Quark Full · 256 KiB

On Linux, run `make full` to pack the engine and the 384-unit NNUE in
`nnue/full/` into `./quark-full`. The launcher needs xz and a C++23 g++
on the playing machine. Allow time for compilation when starting it.
`make check-full` builds the launcher and runs the UCI tests.

To test another network without replacing the release, use
`make check-full FULL_NET=path/to/full_net.bin FULL_OUT=./candidate`
with the matching `full_meta.h` beside the weights.
See [the Full results](docs/NNUE_IMPROVEMENTS.md#86-confirmation-and-release).

## Nano, mini, and tests

For the [frozen Nano and tuned Mini builds](docs/COMPACT.md), run
`python3 tests/frozen.py --out compact-release` from the repository root.
This checks the size and SHA-256 of each launcher before copying it.

On Linux, `make nano` builds the 4 KiB `quark-nano` launcher. Building nano
and TCEC requires Bash, Python 3 with the `brotli` module, and the `brotli`
command. The launcher needs the Brotli command and a C++23 g++ with LTO support.
It compiles the embedded source into a temporary executable on startup
and removes it on exit.

Nano uses PEXT for sliding attacks when built on x86-64 with BMI2.
Other build hosts select the portable attack generator automatically.
Use `make nano NANO_MODE=portable` to ship to a machine without BMI2.
The same setting works for `make nano-bench`. Nano accepts clocks in
the order `go wtime 30000 btime 30000`.

After exporting weights, run `make nnue` for full search with an equal blend
of NNUE and hand evaluation, or `make nnue-pure` for NNUE alone. Both embed
the network and support the full UCI interface. `make quark` keeps the
hand-evaluated baseline.

`make mini` builds the 32 KiB engine with NNUE, increment-aware clocks and
persistent history. It uses the bundled network in `nnue/mini/`. To try
an exported network, run `make mini MINI_NET=nnue/build/mini_net.bin`.
For Adaptive search with the 128-unit network, run `make mini-tuned`
and use `nnue/build/quark-mini-tuned`.
Like Nano, it selects PEXT on BMI2 build hosts. Use
`make mini MINI_MODE=portable` before moving it to a machine without BMI2.
It accepts `position startpos moves ...` and
`go wtime 30000 btime 30000 winc 100 binc 100`. Send `ucinewgame` between
games. See the [NNUE guide](nnue/README.md) for tests, training and export.

Run `make check` with Python 3 installed to test move generation and UCI,
compare nano against a reference build, and verify the 4 KiB size limit.
The perft cases run on both the full engine and the minified nano bench.
The check also tests two consecutive searches with the nano launcher,
portable Nano, a reduced-hash TCEC build and both Mini move generators.
See the [experiment log](docs/EXPERIMENTS.md) for benchmarks and match results.

## Acknowledgments

Thanks to the **c4ke** team for sharing the 4 KiB chess engine and minifier
that Quark builds on.
