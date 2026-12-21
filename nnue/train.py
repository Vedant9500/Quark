#!/usr/bin/env python3
"""Train a tiny quantized SCReLU NNUE on Quark's local REC_DT_V2 shards.

Example (ternary 768->128x2->1 on 50M positions, RTX 4060):
  python3 nnue/train.py --quant ternary --hidden 128 --positions 50000000 \\
      --sparsity-l1 1e-4 --out /mnt/games/quark-nnue/runs/t128.pt

Example (hybrid material+PST + sparse ternary residual 768->192x2->1):
  python3 nnue/train.py --quant ternary --hidden 192 --hybrid --ternary-thresh 1.25 \\
      --positions 110000000 --out /mnt/games/quark-nnue/runs/ht192.pt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import (
    DEFAULT_TRAIN_DIRS,
    DEFAULT_VAL_PATH,
    ShardStreamer,
    ValidationBoards,
    build_feature_luts,
    decode_batch_gpu,
    list_train_shards,
    load_val_tensor,
    shard_rows,
)
from model import NNUEConfig, TinyNNUE


def wdl_sigmoid(cp: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.sigmoid(cp / scale)


@torch.no_grad()
def prepare_validation(raw, luts, num_inputs, batch_size, device):
    batches = []
    for start in range(0, len(raw), batch_size):
        chunk = torch.from_numpy(raw[start:start + batch_size]).to(device)
        dec = decode_batch_gpu(chunk, *luts, num_inputs, mirror_aug=False)
        if dec is not None:
            batches.append(dec[:3])
    if not batches:
        raise ValueError("No validation positions passed the score/check filters")
    return batches


@torch.no_grad()
def evaluate(model: TinyNNUE, batches, wdl_scale: float) -> dict[str, float | None]:
    model.eval()
    sums = model.ft_weight.new_zeros(3)
    n_kept = 0
    for stm_idx, ntm_idx, v_cp in batches:
        pred = model(stm_idx, ntm_idx)
        err = wdl_sigmoid(pred, wdl_scale) - wdl_sigmoid(v_cp, wdl_scale)
        quiet = v_cp.abs() < 450
        sums[0] += err.square().sum()
        sums[1] += ((pred - v_cp).abs() * quiet).sum()
        sums[2] += quiet.sum()
        n_kept += len(v_cp)
    model.train()
    se_sum, ae_cp_sum, n_quiet = sums.tolist()
    if not math.isfinite(se_sum + ae_cp_sum):
        raise ValueError("Non-finite validation predictions")
    return {
        "val_wdl_mse": se_sum / n_kept,
        "val_mae_450": ae_cp_sum / n_quiet if n_quiet else None,
        "sparsity": model.sparsity(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--data-dirs", nargs="+", default=list(DEFAULT_TRAIN_DIRS))
    ap.add_argument("--val", default=DEFAULT_VAL_PATH)
    ap.add_argument("--val-rows", type=int, default=100_000)
    ap.add_argument("--out", required=True, help="Output checkpoint .pt path (keep large runs on /mnt/games)")
    ap.add_argument("--quant", choices=["fp32", "ternary", "int3", "int4", "int8"], default="ternary")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--l1", type=int, default=0, help="Optional int4 hidden layer size (2H -> L1 -> out_buckets)")
    ap.add_argument("--out-buckets", type=int, default=1, help="Piece-count output buckets (requires --l1 > 0)")
    ap.add_argument("--half-input", action="store_true", help="File-mirror inputs (384 instead of 768)")
    ap.add_argument("--hybrid", action="store_true", help="Add symmetric material+PST residual base")
    ap.add_argument("--no-per-neuron-scale", action="store_true")
    ap.add_argument("--ternary-thresh", type=float, default=1.0, help=">1.0 increases ternary zero sparsity")
    ap.add_argument("--sparsity-l1", type=float, default=0.0, help="L1 penalty on FT weights for smaller xz")
    ap.add_argument("--tv-reg", type=float, default=0.0, help="2D spatial total variation penalty on FT weights")
    ap.add_argument("--mir-reg", type=float, default=0.0, help="Mirror-file symmetry penalty on FT weights")
    ap.add_argument("--ema", type=float, default=0.0, help="Optional EMA decay (e.g. 0.998) for validation/saving")
    ap.add_argument("--positions", type=int, default=50_000_000)
    ap.add_argument("--batch", type=int, default=16_384)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--wdl-scale", type=float, default=400.0)
    ap.add_argument("--wdl-blend", type=float, default=0.0, help="Blend with game WDL when present (0..1)")
    ap.add_argument("--out-scale-cp", type=float, default=400.0)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--tactical-filter", choices=["none", "quiet", "quiet_strict"], default="none",
                    help="Filter non-quiet positions using REC_DT_V2 best move & flags")
    ap.add_argument("--tactical-weight", type=float, default=1.0,
                    help="Loss weight (<1.0) for non-quiet positions when not filtered out")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default=None, help="Optional checkpoint to initialize/fine-tune from")
    args = ap.parse_args()

    if min(args.positions, args.batch, args.epochs, args.eval_every, args.val_rows) <= 0:
        ap.error("positions, batch, epochs, eval-every and val-rows must be positive")
    if not 0 <= args.wdl_blend <= 1 or not (0 < args.wdl_scale < math.inf):
        ap.error("wdl-blend must be in [0, 1] and wdl-scale must be finite and positive")
    if not (0.0 < args.tactical_weight <= 1.0):
        ap.error("tactical-weight must be in (0, 1]")
    if not (0 <= args.min_lr <= args.lr < math.inf and args.lr > 0
            and 0 <= args.sparsity_l1 < math.inf and 0 <= args.wd < math.inf):
        ap.error("invalid learning rate, weight decay or sparsity penalty")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA requested but unavailable")
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(default_device if args.device == "auto" else args.device)

    cfg = NNUEConfig(
        hidden=args.hidden,
        half_input=args.half_input,
        quant=args.quant,
        hybrid=args.hybrid,
        per_neuron_scale=not args.no_per_neuron_scale,
        out_scale_cp=args.out_scale_cp,
        ternary_thresh=args.ternary_thresh,
        l1=args.l1,
        out_buckets=args.out_buckets,
    )
    model = TinyNNUE(cfg).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        print(f"Resumed weights from {args.resume}", flush=True)

    stm_lut, ntm_lut, _ = build_feature_luts(half_input=cfg.half_input)
    stm_lut_t = torch.from_numpy(stm_lut).to(device)
    ntm_lut_t = torch.from_numpy(ntm_lut).to(device)

    shards = list_train_shards(args.data_dirs)
    val_raw = load_val_tensor(args.val, max_rows=args.val_rows)
    val_batches = prepare_validation(val_raw, (stm_lut_t, ntm_lut_t), cfg.num_inputs, args.batch, device)
    holdout = ValidationBoards(val_raw, mirror=not args.no_mirror, half_input=cfg.half_input)
    capacity = sum(shard_rows(path) for path in shards) * args.epochs
    target = min(args.positions, capacity)
    print(
        f"device={device} quant={cfg.quant} inputs={cfg.num_inputs} H={cfg.hidden} "
        f"hybrid={cfg.hybrid} shards={len(shards)} val_rows={len(val_raw)} "
        f"positions={args.positions:,} available_before_holdout={capacity:,}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = math.ceil(target / args.batch)
    warmup_steps = min(200, total_steps // 20)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps - 1))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    streamer = ShardStreamer(
        shards, batch_size=args.batch, seed=args.seed,
        epochs=args.epochs, max_rows=args.positions, holdout=holdout,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".log.jsonl")

    t0 = time.time()
    seen = 0
    step = 0
    kept = 0
    loss_acc = torch.zeros((), device=device)
    loss_n = 0
    best_mse = float("inf")
    ema_sd = None

    def validate_and_save():
        nonlocal best_mse, loss_n
        mean_loss = loss_acc.item() / loss_n
        if not math.isfinite(mean_loss):
            raise ValueError("Non-finite training loss")
        elapsed = max(1e-3, time.time() - t0)
        saved_sd = None
        if ema_sd is not None:
            saved_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_sd, strict=True)
        metrics = evaluate(model, val_batches, args.wdl_scale)
        eval_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if saved_sd is not None:
            model.load_state_dict(saved_sd, strict=True)
        mae = metrics["val_mae_450"]
        mae_text = f"{mae:.1f}cp" if mae is not None else "n/a"
        row = {
            "step": step,
            "seen": seen,
            "kept": kept,
            "pos_per_s": round(seen / elapsed),
            "lr": round(lr, 6),
            "train_loss": round(mean_loss, 8),
            **metrics,
        }
        loss_acc.zero_()
        loss_n = 0
        print(
            f"step {step:5d}/{total_steps} | {seen/1e6:6.2f}M pos | "
            f"{row['pos_per_s']/1e3:6.1f}k pos/s | loss {row['train_loss']:.5f} | "
            f"val_mse {metrics['val_wdl_mse']:.5f} | mae450 {mae_text} | "
            f"zero {100*metrics['sparsity']:.1f}% | lr {lr:.2e}",
            flush=True,
        )
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if metrics["val_wdl_mse"] < best_mse:
            best_mse = metrics["val_wdl_mse"]
            tmp = out_path.with_suffix(".tmp.pt")
            torch.save({"cfg": cfg.__dict__, "state_dict": eval_sd, "metrics": metrics,
                        "step": step, "seen": seen, "kept": kept, "args": vars(args)}, tmp)
            tmp.replace(out_path)

    for raw_np in streamer:
        seen += len(raw_np)
        raw_t = torch.from_numpy(raw_np).to(device, non_blocking=True)
        use_tac_wt = args.tactical_weight < 1.0 and args.tactical_filter == "none"
        dec = decode_batch_gpu(
            raw_t, stm_lut_t, ntm_lut_t, cfg.num_inputs,
            mirror_aug=not args.no_mirror, max_cp=10000, skip_checks=True,
            tactical_filter=args.tactical_filter, return_quiet=use_tac_wt,
        )
        if dec is None:
            continue
        if use_tac_wt:
            stm_idx, ntm_idx, v_cp, wdl_game, is_quiet = dec
        else:
            stm_idx, ntm_idx, v_cp, wdl_game = dec
            is_quiet = None

        lr = get_lr(step)
        for pg in opt.param_groups:
            pg["lr"] = lr
        pred = model(stm_idx, ntm_idx)
        p_wdl = wdl_sigmoid(pred, args.wdl_scale)
        t_wdl = wdl_sigmoid(v_cp, args.wdl_scale)
        if args.wdl_blend > 0.0:
            g_val = wdl_game.float() * 0.5
            t_wdl = torch.where(wdl_game <= 2, torch.lerp(t_wdl, g_val, args.wdl_blend), t_wdl)

        sq_err = (p_wdl - t_wdl).square()
        if is_quiet is not None:
            rw = torch.where(is_quiet, 1.0, args.tactical_weight)
            loss = (sq_err * rw).sum() / rw.sum()
        else:
            loss = sq_err.mean()
        if args.sparsity_l1 > 0.0:
            loss = loss + args.sparsity_l1 * model.ft_weight.abs().mean()
        if args.tv_reg > 0.0 or args.mir_reg > 0.0:
            files = 4 if cfg.half_input else 8
            wt = model.ft_weight.view(2, 6, 8, files, cfg.hidden)
            if args.tv_reg > 0.0:
                loss = loss + args.tv_reg * (
                    (wt[:, :, 1:, :, :] - wt[:, :, :-1, :, :]).abs().mean()
                    + (wt[:, :, :, 1:, :] - wt[:, :, :, :-1, :]).abs().mean()
                )
            if args.mir_reg > 0.0 and not cfg.half_input:
                loss = loss + args.mir_reg * (wt[:, :, :, :4, :] - wt[:, :, :, 4:, :].flip(3)).abs().mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if args.ema > 0.0:
            with torch.no_grad():
                if ema_sd is None:
                    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    alpha = 1.0 - args.ema
                    for k, v in model.state_dict().items():
                        ema_sd[k].lerp_(v.detach(), alpha)

        kept += len(v_cp)
        step += 1
        loss_acc += loss.detach() * len(v_cp)
        loss_n += len(v_cp)

        if step % args.eval_every == 0:
            validate_and_save()

    if not step:
        raise ValueError("No training positions remained after holdout and score/check filters")
    if loss_n:
        validate_and_save()
    if seen < args.positions:
        print(f"Exhausted {args.epochs} epoch(s) after {seen:,} of {args.positions:,} rows", flush=True)

    print(f"Done in {time.time() - t0:.1f}s. Best val_wdl_mse={best_mse:.6f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
