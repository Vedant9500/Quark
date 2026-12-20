# Quark 32 KiB NNUE

`make mini` packs the small UCI engine and an exported network into
`quark-mini`. It checks the **32,768-byte limit** before replacing the
executable. The launcher compiles the engine at startup and loads the weights
from a temporary file. The original 4 KiB hand-evaluated engine is `make nano`.

## Using an exported network

Run these commands from the repository root with `nnue/build/mini_net.bin`
available. The full engines embed the network at compile time, so they can
run outside the repository without PyTorch, xz or an external weights file.

| Command | Binary | Evaluation |
| --- | --- | --- |
| `make quark` | `quark` | Full search with hand evaluation |
| `make nnue` | `quark-nnue` | Full search with the average of hand and NNUE scores |
| `make nnue-pure` | `quark-nnue-pure` | Full search with NNUE alone |
| `make mini` | `quark-mini` | Compact search with NNUE alone, requires matching `mini_meta.h` |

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
the original HCE and nano targets.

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

The example below uses the `ht128_sp` settings. Choose the configuration from
the sweep before committing to the long run.

```sh
python3 nnue/train.py --device cuda --quant ternary --hidden 128 --hybrid \
  --ternary-thresh 1.25 --sparsity-l1 1e-4 \
  --positions 150000000 --out /mnt/games/quark-nnue/runs/ht128.pt

python3 nnue/export.py /mnt/games/quark-nnue/runs/ht128.pt --tune-lzma
make mini
```

Export checks the first 2,048 validation rows by default and chooses the
smallest LZMA encoding. It writes `nnue/build/mini_net.bin` and
`nnue/build/mini_meta.h`. Use `--full-out PATH` for the uncompressed row-major
payload accepted by `nnue::load_file` in `mini_eval.h`.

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
