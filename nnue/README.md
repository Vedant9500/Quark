# Quark 32 KiB NNUE

`make mini` packs the small UCI engine and an exported network into
`quark-mini`. It checks the **32,768-byte limit** before replacing the
executable. The launcher compiles the engine at startup and loads the weights
from a temporary file. The original 4 KiB hand-evaluated engine is `make nano`.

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
