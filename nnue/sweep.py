#!/usr/bin/env python3
"""Sweep ternary, hybrid-ternary, int3, and int4 NNUE configs inside a 28 KiB xz budget.

Runs each configuration on the local 150M REC_DT_V2 shards, exports the best
xz encoding, and prints a comparison table of accuracy vs exact compressed bytes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from dataset import DEFAULT_TRAIN_DIRS, DEFAULT_VAL_PATH
from pack_mini import LIMIT_BYTES, ROOT, engine_source, pack

CONFIGS = [
    # (name, extra_train_args)
    ("t128",      ["--quant", "ternary", "--hidden", "128", "--ternary-thresh", "1.0",  "--sparsity-l1", "0"]),
    ("t128_sp",   ["--quant", "ternary", "--hidden", "128", "--ternary-thresh", "1.25", "--sparsity-l1", "1e-4"]),
    ("ht128_sp",  ["--quant", "ternary", "--hidden", "128", "--hybrid", "--ternary-thresh", "1.25", "--sparsity-l1", "1e-4"]),
    ("ht192_sp",  ["--quant", "ternary", "--hidden", "192", "--hybrid", "--ternary-thresh", "1.45", "--sparsity-l1", "2e-4"]),
    ("i3_96",     ["--quant", "int3",    "--hidden", "96"]),
    ("i4_64",     ["--quant", "int4",    "--hidden", "64"]),
    ("i4_96",     ["--quant", "int4",    "--hidden", "96"]),
    ("hi3_96",    ["--quant", "int3",    "--hidden", "96", "--hybrid"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dirs", nargs="+", default=DEFAULT_TRAIN_DIRS)
    ap.add_argument("--val", default=DEFAULT_VAL_PATH)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--positions", type=int, default=20_000_000)
    ap.add_argument("--runs-dir", default="/mnt/games/quark-nnue/sweep")
    ap.add_argument("--budget", type=int, default=28 * 1024, help="Additional cap on compressed network bytes")
    ap.add_argument("--only", nargs="+", choices=[name for name, _ in CONFIGS])
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA requested but unavailable")
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    source = engine_source()

    for name, extra in CONFIGS:
        if args.only and name not in args.only:
            continue
        ckpt = runs_dir / f"{name}.pt"
        build_dir = runs_dir / f"{name}_build"
        print(f"\n=== [{name}] training {args.positions:,} positions ===", flush=True)
        subprocess.run(
            [sys.executable, ROOT / "nnue/train.py", "--device", args.device,
             "--data-dirs", *args.data_dirs, "--val", args.val,
             "--positions", str(args.positions), "--out", str(ckpt), *extra],
            check=True,
        )
        print(f"=== [{name}] exporting & benchmarking xz encodings ===", flush=True)
        proc = subprocess.run(
            [sys.executable, ROOT / "nnue/export.py", str(ckpt), "--out-dir", str(build_dir), "--val", args.val],
            stdout=subprocess.PIPE, text=True, check=True,
        )
        print(proc.stdout, flush=True)
        net = (build_dir / "mini_net.bin").read_bytes()
        meta = (build_dir / "mini_meta.h").read_text()
        packed, _, _ = pack(net, meta, source)
        fits = len(net) <= args.budget and len(packed) <= LIMIT_BYTES
        metrics = torch.load(ckpt, map_location="cpu", weights_only=True)["metrics"]
        parity = next(line for line in proc.stdout.splitlines() if line.startswith("Parity"))
        summary.append({"name": name, "xz_bytes": len(net), "packed_bytes": len(packed),
                        "fits": fits, "parity": parity, **metrics})
        (runs_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== SWEEP SUMMARY ===")
    for row in sorted(summary, key=lambda r: (not r["fits"], r["val_wdl_mse"])):
        print(f"{row['name']:10s} | net={row['xz_bytes']:,} B | packed={row['packed_bytes']:,} B | "
              f"{'FITS' if row['fits'] else 'OVER'} | val_mse={row['val_wdl_mse']:.6f} | {row['parity']}")


if __name__ == "__main__":
    main()
