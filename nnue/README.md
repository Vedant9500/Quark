# Quark 32 KiB NNUE

`make mini` packs the small UCI engine and the bundled network into
`quark-mini`. It checks the **32,768-byte limit** before replacing the
executable. The launcher compiles the engine at startup and loads the weights
from a temporary file. The original 4 KiB hand-evaluated engine is `make nano`.

## Building the engines

Run these commands from the repository root. Mini uses `nnue/mini/mini_net.bin`
and the adjacent `mini_meta.h`. Set `MINI_NET=path` to supply a different
network and `MINI_META=path` if its header is in another directory.
The full NNUE engines require a separate export in `nnue/build/mini_net.bin`.
They embed the network at compile time, so they can
run outside the repository without PyTorch, xz or an external weights file.

| Command | Binary | Evaluation |
| --- | --- | --- |
| `make quark` | `quark` | Full search with hand evaluation |
| `make nnue` | `quark-nnue` | Full search with the average of hand and NNUE scores |
| `make nnue-pure` | `quark-nnue-pure` | Full search with NNUE alone |
| `make mini` | `quark-mini` | Compact search with bundled NNUE |
| `make mini-tuned` | `nnue/build/quark-mini-tuned` | Adaptive search with the 128-unit AV network and tuned clock |
| `make mini-teacher` | `nnue/build/quark-mini-teacher` | Experimental search fitted to Stockfish development branch counts |
| `make mini-effort` | `nnue/build/quark-mini-effort` | Protect quiet root moves with more than 1% prior search effort |
| `make mini-lmr` | `nnue/build/quark-mini-lmr` | Apply fitted late move reductions at the root |
| `make mini-checks` | `nnue/build/quark-mini-checks` | Prioritize direct checks before quiet pruning |
| `make mini-prune` | `nnue/build/quark-mini-prune` | Add a pruning rule fitted to deeper Mini replays |
| `make mini-reduced` | `nnue/build/quark-mini-reduced` | Estimate reduced depth for quiet futility pruning |
| `make mini-adaptive` | `nnue/build/quark-mini-adaptive` | Switch pruning and check ordering using king pressure and piece threats |

The tuned target uses the first epoch of `warm_h128_avonly` from
`nnue/mini/avonly/`. The 24,916-byte network has 32 threat rows at
half the piece weight scale. Its benchmark uses separate weights so
it can coexist with the 96-unit default. To profile the tuned build, run

```sh
make mini-tuned
python3 tests/packed.py --tuned
QUARK_NET=nnue/build/mini-tuned.raw nnue/build/quark-mini-tuned-bench bench
QUARK_NET=nnue/build/mini-tuned.raw nnue/build/quark-mini-tuned-bench profile 120000 branches < tests/openings.fen
```

See the [direct comparison against the December 27 engine](search.md#december-31-tuned-mini)
for the distinction between the saved launcher and the Adaptive search used in tuning.

The full builds accept `NET=path` for another compressed network or the raw
payload from `export.py --full-out`. The default `NNUE_FLAGS=-march=native`
uses the build CPU's instruction set. To target AVX2, use
`make nnue NNUE_FLAGS=-march=x86-64-v3`.

Full search stores accumulators per worker and ply. A child records its
parent and move after singular verification. Only nodes that need a score
apply the pending updates. The blend averages the two scores before applying
correction history once. This is separate from the trainer's `--hybrid`
material and piece-square term.

Run `make check-nnue` with the exported weights. It compares incremental
updates with a full refresh across special moves and null moves, exercises
full UCI and runs the Python and packed mini tests. `make check` covers
the HCE, Nano and bundled Mini targets.

## Measuring Mini's search width

Build the profiling binary from the repository root. The first command
below also writes the uncompressed weights to `nnue/build/mini-bench.raw`.

```sh
make mini-bench
python3 scripts/mini_depth.py
python3 scripts/mini_depth.py --nodes 120000 --fens tests/openings.fen --stockfish /path/to/stockfish
QUARK_NET=nnue/build/mini-bench.raw ./quark-mini-bench profile 120000 < tests/openings.fen
```

Use one nonterminal FEN per line. The last command prints the zero-based
position index, completed depth, cumulative nodes, score and move. Each
position starts with empty search histories and an empty transposition
table. The threat network also uses an 8 MiB evaluation cache shared
between positions. It retains static scores and attack information
before any history adjustments. The script reports
how many positions reached each depth. It counts unfinished positions
above the budget when calculating the median and leaves the median
unavailable when half or more fall short. The optional Stockfish run
uses one thread and 8 MiB of hash. It searches 1,000 nodes beyond the
sample point to avoid counting the final interrupted iteration.
Engines count nodes and extend or reduce lines differently, so use
paired games to measure playing strength.

For a per-move breakdown, append `branches` to the profile command.
Each row then includes pairs of UCI moves and cumulative subtree node
counts, with promotion choices tracked separately. See
[Search tuning with Stockfish](search.md) to generate teacher traces,
fit quiet move weights and compare them with Mini.

## Before training

Run from the repository root on Linux with Python 3, NumPy, PyTorch, Make,
g++ supporting C++23, and xz. The tests use synthetic data and temporary
checkpoints. They compare integer inference against C++ for all eight layouts
and run a packed engine.

```sh
python3 nnue/test_nnue.py -v
python3 -c 'import torch; print(torch.cuda.is_available())'
```

Use `--device cuda` to fail early if CUDA is unavailable. The default
`--device auto` falls back to CPU. Both the trainer and sweep accept
`--data-dirs` and `--val` for custom datasets.

## Data and metrics

The two default sources contain pre-shuffled 160-byte `REC_DT_V2` rows
under `/mnt/games/lily_v4flash/`.

| Directory | Training rows | Rows passing score and check filters |
| --- | ---: | ---: |
| `shards-hf-mpv3-110m` | 110,000,000 | 86,546,396 |
| `shards-av-full` | 40,686,208 | 35,948,369 |

The counts above precede validation exclusions. By default the trainer uses
the first 100,000 rows of the HF `val.bin` and excludes matching boards from
both training sources. It also excludes reflections when mirroring is enabled.
With `--half-input`, it matches the folded feature representation. Training
interleaves shuffled shards from each directory in proportion to shard count.

`--positions` caps rows after excluding validation boards. The log records
this count as `seen`. The trainer skips positions in check and scores outside
`-10000 < v_cp < 10000`, then logs the remaining examples as `kept`.
`REC_DT_V2` also stores the top-12 moves at `[96:120]` (`to = m & 63`,
`from = (m >> 6) & 63`, `promo = m >> 12`) and their sorted centipawn scores
at `[120:144]`. Use `--tactical-filter quiet` (skip best-move captures, en
passant, and promotions), `--tactical-filter quiet_strict` (also skip
`best_gives_check`, `flags & 4`), or `--tactical-weight <0..1>` to downweight
non-quiet rows.
`--epochs` limits passes through the files. The last partial batch is used.
Horizontal augmentation applies only without castling or en passant rights.

The model sums piece-square features from both perspectives, applies squared
clipped ReLU, and predicts centipawns for the side to move. It supports
ternary, int3, int4 and int8 quantization-aware training and an fp32 reference.
`--hybrid` adds a learned symmetric material and piece-square score.
`--wdl-blend` uses game outcomes only where present.

Checkpoints keep the lowest validation MSE between sigmoid-transformed
predictions and teacher scores. `val_mae_450` measures centipawn error for
teacher scores strictly between −450 and 450. `--resume` loads model weights
for fine-tuning and starts a fresh optimizer and learning-rate schedule.

## Sweep, train and pack

```sh
python3 nnue/sweep.py --device cuda --positions 20000000
```

Read `/mnt/games/quark-nnue/sweep/summary.json` for the validation metrics,
float-to-integer error, network bytes and complete packed size. The compressed
network must fit alongside the actual launcher and engine. A 28 KiB network
can exceed the total budget. Recheck size after training because compression
depends on the weights.

The example below matches the original `h96_l1_16_b8_4ep_qs` network
(`768 -> 96x2 -> 16 -> 8 buckets`, `int4`, `ENC_I4_2D_COL`). Choose the
configuration from the sweep before committing to the long run.

```sh
python3 nnue/train.py --device cuda --quant int4 --hidden 96 --l1 16 \
  --out-buckets 8 --tactical-filter quiet_strict \
  --tv-reg 8.5e-4 --mir-reg 4.2e-4 --sparsity-l1 2.4e-4 --ema 0.999 \
  --lr 4e-3 --min-lr 1e-4 --wd 1e-4 --batch 16384 \
  --epochs 4 --positions 610000000 --eval-every 1500 \
  --out /mnt/games/quark-nnue/v3/h96_l1_16_b8_4ep_qs.pt

python3 nnue/export.py /mnt/games/quark-nnue/v3/h96_l1_16_b8_4ep_qs.pt --tune-lzma
make mini MINI_NET=nnue/build/mini_net.bin
```

Export checks the first 2,048 validation rows by default and chooses the
smallest LZMA encoding. It writes `nnue/build/mini_net.bin` and
`nnue/build/mini_meta.h`. Use `--full-out PATH` for the uncompressed row-major
payload accepted by `nnue::load_file` in `mini_eval.h`.

## Mini search width, December 29, 2026

At non-root nodes with 3–10 plies remaining, Mini now spends one less
ply on the remaining moves each time a non-mate score raises alpha
without reaching beta. The transposition table records the reduced
depth. This leaves the root search and the NNUE weights unchanged.

I used 96 openings for tuning, then measured 128 more from entries
32001–32128 of `8moves_v3.pgn`. Each position had a 120,000-node budget.

| Engine | Mean completed depth | Median nodes to depth 12 | Reached depth 14 |
| --- | ---: | ---: | ---: |
| Mini at `402b32d` | 12.99 | 60,802 | 32/128 |
| Mini with the reduction | 13.60 | 40,603 | 68/128 |
| Stockfish 19 | 14.94 | 28,967 | 118/128 |

The reduction reached depth 12 more cheaply on 109 of 128 openings.
At the node limit, it finished deeper on 67 positions, at the same
depth on 56 and shallower on five.

On 1,000 separate Lichess puzzles, the first move matched the solution
in 792, 873 and 904 positions at 5,000, 15,000 and 30,000 nodes, respectively.
The previous Mini got 796, 865 and 908. This sample used puzzles rated
1900–2600 with at least 50 plays and three legal replies, excluding
mate in one and the 640 tuning puzzles.

Against `402b32d`, the change scored 116 wins, 282 draws and 102 losses
at 1+0.01 (+9.73 ±19.55 Elo). Fastchess used entries 29501–29750 with
both colors, eight concurrent games and the same hardware as below.
The interval includes zero. A more aggressive search that also tightened
pruning margins and increased late move reductions scored 132 wins,
404 draws and 164 losses at the same clock (−15.89 ±16.24 Elo).
Updating quiet history from the change in static evaluation improved
the 30,000-node puzzle result to 920/1,000 when combined with the
reduction, but lost to `402b32d` by 34.28 ±18.76 Elo over 600 games.
Combining that history update with more aggressive pruning reached
15.26 plies on average but scored 193.5/400 (−11.30 ±22.52 Elo).
I kept only the in-window reduction.

The 31,455-byte working build scored **374/500 (74.80%, +189.00 ±28.32 Elo)**
against the original December 27 Mini, with 298 wins, 152 draws and
50 losses. Both used the local forced-mate stop. The match used entries
31001–31250, both colors at 1+0.01 and eight concurrent games. Some tests
shared the CPU. The pair counts were 3, 18, 51, 84 and 94. Assuming
independent opening pairs, the one-sided 95% Hoeffding upper bound is
`0.748 + sqrt(log(20) / 500) ≈ 0.825405`, or +269.85 Elo. This falls
short of the +340 target for this build and clock. It leaves the
strength of other 32 KiB designs open.

The clean 31,443-byte build and the working build matched on all 1,741
completed iterations in the 128-position sample. Native and portable
Mini both searched 2,536,451 nodes on the fixed-depth benchmark.

## Mini evaluation speed and matches, December 29, 2026

The 31,434-byte launcher scored **372.5/500 (74.50%, +186.25 ±25.10 Elo)**
against the original Mini from December 27. It won 280, drew 185 and
lost 35. Fastchess used entries 27501–27750 in `8moves_v3.pgn`, with both
colors at 1+0.01, eight concurrent games and the same hardware, compiler
and engine settings as the earlier matches below. Some tests shared
the CPU during the match. The five pair counts were 1, 13, 55, 102 and 79.
Both builds included the local forced-mate stop. The clean build without
that change used 31,421 bytes. The portable launcher with it used 31,359.

The score needed for +340 is 87.62%, or at least 438.5 points in 500
games. For this launcher the one-sided 95% Hoeffding upper bound on the
score is `0.745 + sqrt(log(20) / (2 * 250)) = 0.82240`, or +266.26 Elo,
assuming independent opening pairs. That does not establish a limit for
other networks, searches or clocks.

Mini now combines source, destination and capture updates into one pass
per accumulator. Quiet history reuses the attack map computed for neural
evaluation. In seven alternating benchmark runs, median throughput rose
from 3,134,021 to 3,191,058 nodes/s. Both versions searched 3,331,465
nodes. The engines produced identical output through depth six on 300
positions, including en passant, castling and promotion sequences.

A separate experiment cached neural scores in the transposition table
and changed reductions and history. Against the December 28 build it
scored +27.85 ±20.34 Elo at 0.5+0.005 and −9.04 ±19.21 Elo at 1+0.01,
each over 500 games. Against the original Mini it scored 669.5/900
(+185.23 Elo) across two 1+0.01 matches. On the original 200 opening
pairs, it gained 28.5 points over the December 27 result. The mixed
results led me to retain the December 28 search. A 128-unit model with
more inputs also lost to the experimental search by 32.67 ±23.05 Elo
in 480 games at 0.5+0.005 despite lower validation error.

## Bundled Mini, December 28, 2026

The packed launcher scored **384.5/500 (76.90%, +208.93 ±28.65 Elo)** against
the original December 27 starting Mini. It won 317, drew 135 and lost 48.
The original opponent used `h96_l1_16_b8_4ep_qs`. Both sides included the
same local forced-mate stopping rule. The tested launcher used 31,220 bytes,
comprising 241 bytes of shell, 8,240 bytes of compressed source and 22,739
bytes of weights.

The match used the same machine and Fastchess settings as the December 27
test below, with entries 25201–25450 in `8moves_v3.pgn` at 1+0.01. The
engines were compiled once from the launchers. All games ended normally.
The pair counts from zero to two points were 3, 13, 45, 90 and 99. Other
tests shared the CPU during this run. Fastchess reports a 95% interval.
Assuming independent opening pairs, a one-sided 95% Hoeffding upper bound
is `0.769 + sqrt(log(20) / (2 * 250)) = 0.84640`, or +296.48 Elo.
The bound describes this candidate at this clock and cannot establish a
ceiling on other 32 KiB implementations.

A prototype scored +231.21 ±27.62 Elo against the same baseline in a
separate 500-game match starting at opening 24201. It sometimes returned
a move from an incomplete iteration. The final build keeps the move
reported for the last completed iteration.

Mini splits quiet history by attacks on the source and destination squares.
The search also uses mate-distance pruning, ProbCut, a variable null-move
reduction and retuned search margins. Mini remembers principal variation
nodes in the transposition table and adjusts time allocation based on
move stability and score changes. Static scores scale with piece count.

The bundled int4 model keeps the 96-unit transformer, 16-unit hidden layer
and eight piece-count buckets. Each perspective mirrors files when its king
is on a–d. Header flag bit 3 signals this orientation and 32 additional rows
of feature weights at the end of the decoded payload. Each row stores two
signed weights per byte, low nibble first with an offset of eight. Their
quantization step is one quarter of the corresponding piece-square step.
Four lookup tables sum two groups of eight rows per side. Features include
attacks on higher-value pieces, the bishop pair, weak targets, passed pawns,
space and king pressure. This format is specific to Mini. The Python
exporter above produces the original format, which Mini still accepts.

A separate CPU trainer fine-tuned the original checkpoint on 47,432,690
quiet rows from the first 20 shards of each data source over 20,811 updates
of 8,192 samples. A second stage added passed-pawn, king and space features
and ran 12,720 more updates on the same data. Of 234,488 filtered validation
rows, 185,768 had scores within ±450 cp. Mean absolute integer error on
that subset fell from 79.88 to 74.95 cp after the first stage and to
73.76 cp after the second. The training filter excluded HF validation
boards and their reflections.
It did not explicitly exclude AV validation boards, so the match is the
primary evidence for playing strength.

## Mini search match, December 27, 2026

The updated Mini scored **267/400 (66.75%, +121.06 ±23.55 Elo)** against
the Mini built from the starting workspace. Fastchess reported 177 wins,
180 draws and 43 losses. Both builds used the same exported
`h96_l1_16_b8_4ep_qs` weights. Both matched builds included a local change
to stop searching after finding a forced mate. Without that separate change,
the updated Mini packed to 31,092 bytes. Both engines were compiled
once from the launchers and played with one thread and 8 MiB of hash.

| Packed component | Baseline bytes | Updated bytes |
| --- | ---: | ---: |
| Launcher | 241 | 241 |
| Compressed source | 6,304 | 6,898 |
| Compressed network | 23,969 | 23,969 |
| Total | 30,514 | 31,108 |

Mini now uses the check-evasion and reduction tables, tries the cached
move before scoring alternatives and preserves deeper transposition entries.
It searches all legal escapes in quiescence. The clock budget, aspiration
window and late move reductions also changed. The 16-output hidden layer
uses AVX-512 VNNI when the launcher compiler enables it. The portable and
native builds searched 2,377,930 bench nodes each on this network.

The match used Fastchess 1.8.3 alpha (319f46b), GCC 16.2.1 and a Ryzen 7
7840HS. Eight games ran concurrently at 1+0.01. The 200 openings started
at entry 3001 in `8moves_v3.pgn`, separate from the tuning matches. Each
opening was played with both colors and all 400 games ended normally.
The five pair counts from zero to two points were 1, 17, 62, 87 and 33.

Under the logistic Elo formula, +340 requires a score of 87.62% and
+360 requires 88.82%. Even a conservative one-sided 95% Hoeffding bound
on the mean score, treating each color pair as one independent observation
in [0, 1], gives `0.6675 + sqrt(log(20) / (2 * 200)) = 0.75404`, or about
+195 Elo. This bound applies to this candidate and match setup. It cannot
establish an upper limit for other 32 KiB engines or time controls.

## Original network h96_l1_16_b8_4ep_qs

Adding the `L1=16` (`int4`) + 8 piece-count output buckets head, `ENC_I4_2D_COL`
2D-predictor encoding, TV/mirror/L1 regularization with EMA, and strict quiet
filtering (`--tactical-filter quiet_strict`) produced `h96_l1_16_b8_4ep_qs`:

- Packed `quark-mini` at the time of the network sweep: **30,515 B** (`launcher=241 + src_xz=6,305 + net_xz=23,969`,
  **2.60 bpw**, **2,253 B free**).
- Exact AVX2 alignment: `2 * 96 = 192 = 6 * 32` (no tail padding). Median
  bench throughput is **3,692,321 NPS** (`+3.4%` vs `H=92` `d3`, `+5.9%` vs
  `H=100` which pads `200 -> 224`).

Fastchess matches at `1+0.01` on `8moves_v3.pgn` (`Threads=1`, `Hash=8`):

| Candidate | Opponent | Games | W / D / L | Score | Fastchess Elo ± 95% CI |
| --- | --- | ---: | ---: | ---: | ---: |
| Full pure `h96_4ep_qs` | Full 50/50 blend `h96_q` | 400 | 150 / 163 / 87 | 57.88% | +55.18 ± 25.66 |
| Full 50/50 blend `h96_4ep_qs` | Full 50/50 blend `h92_d3` | 400 | 115 / 213 / 72 | 55.38% | +37.49 ± 23.38 |
| Full 50/50 blend `h96_4ep_qs` | Full 50/50 blend `h96_q` | 400 | 117 / 193 / 90 | 53.37% | +23.49 ± 23.07 |
| Full 50/50 blend `h96_q` | Full 50/50 blend `h92_d3` | 400 | 112 / 193 / 95 | 52.12% | +14.77 ± 23.27 |
| Full pure `h96_qs` | Full HCE | 200 | 99 / 64 / 37 | 65.50% | +111.37 ± 40.73 |
| Full 50/50 blend `h96_q` | Full HCE | 200 | 86 / 89 / 25 | 65.25% | +109.45 ± 38.44 |
| Mini `h96_4ep_qs` | Mini `h96_q` | 200 | 59 / 87 / 54 | 51.25% | +8.69 ± 35.98 |
| Mini `h96_q` | Mini `i4_84_2ep` (`ENC_I4_2D_COL`) | 200 | 121 / 47 / 32 | 72.25% | +166.23 ± 44.88 |

## Search experiments with i4_84_2ep

Fastchess played both colors at 1+0.01 on `8moves_v3.pgn`. Each row covers
200 games. The full builds used one thread and 8 MiB of hash. Mini used its
fixed 8 MiB table. The mini engines were compiled once from their packed
sources and ran with the corresponding extracted weights.

| Candidate | Opponent | W / D / L | Score | Fastchess Elo ± 95% CI |
| --- | --- | ---: | ---: | ---: |
| Full NNUE alone | Full HCE | 59 / 45 / 96 | 40.75% | −65.02 ± 39.33 |
| Full NNUE scaled by 1.5 | Full NNUE alone | 52 / 96 / 52 | 50.00% | 0.00 ± 33.11 |
| Full 50/50 blend, openings 1–100 | Full HCE | 82 / 75 / 43 | 59.75% | +68.63 ± 36.20 |
| Full 50/50 blend, openings 101–200 | Full HCE | 70 / 91 / 39 | 57.75% | +54.29 ± 36.29 |
| Updated mini | Original mini, same weights | 89 / 70 / 41 | 62.00% | +85.04 ± 37.89 |
| Original mini with t176_sp | Original mini with i4_84_2ep | 22 / 33 / 145 | 19.25% | −249.08 ± 52.11 |

The first blend was an experimental build. The second used the final
`make nnue` target. Both searched 4,959,995 bench nodes. The first set of
matches used six concurrent games and the confirmation used five. Some
matches overlapped on the host. Treat the Elo estimates as short-clock
results. The mini comparison measures the combined effect of clock handling,
persistent history, two-entry buckets, PV pruning guards, singular extensions,
aspiration windows, completed-iteration move selection and evaluator changes.

The original mini from `68f7702` was 32,106 bytes. The updated one totaled
32,279 bytes with the same 26,480-byte network, leaving 489 bytes free.

### Throughput

Five alternating single-thread bench runs pinned to CPU 2 on the Ryzen 7
7840HS gave the following medians. The first two rows isolate the evaluator
change with identical full search and lazy accumulator updates.

| Build | Nodes | Median nodes/s |
| --- | ---: | ---: |
| Full NNUE with `mini_eval.h` from `68f7702` | 5,508,152 | 4,431,337 |
| Full NNUE alone | 5,508,152 | 4,852,997 |
| Full 50/50 blend | 4,959,995 | 3,649,738 |
| Full HCE | 5,397,173 | 4,906,520 |

The blend spends more time evaluating each node but performed best against
full HCE in the matches above. For a fresh comparison of the current targets,
run the following from the repository root.

```sh
make quark nnue nnue-pure
python3 scripts/bench.py ./quark ./quark-nnue ./quark-nnue-pure --runs 5
fastchess -engine cmd=./quark-nnue name=Blend -engine cmd=./quark name=HCE \
  -each tc=1+0.01 option.Threads=1 option.Hash=8 -rounds 100 -repeat \
  -openings file="$HOME/books/8moves_v3.pgn" format=pgn order=sequential start=101 \
  -concurrency 5 -pgnout file=nnue/build/blend-hce.pgn
```
