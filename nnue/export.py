#!/usr/bin/env python3
"""Export, quantize, benchmark xz encodings, and verify parity for Quark NNUE.

Tests multiple byte layouts (row-major vs column-major, raw int8 vs base-3
ternary vs 2-bit ternary vs 4-bit nibble) with `xz --format=lzma` and picks
the smallest compressed `mini_net.bin` automatically!
"""
from __future__ import annotations

import argparse
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import (
    DEFAULT_VAL_PATH,
    build_feature_luts,
    decode_batch_gpu,
    load_val_tensor,
)
from model import NNUEConfig, TinyNNUE, forward_quantized_np

# Encoding IDs (must match nnue/mini_eval.h)
ENC_I8_ROW = 0
ENC_I8_COL = 1
ENC_B3_ROW = 2     # 5 trits per byte (0..2 representing -1..+1)
ENC_B3_COL = 3
ENC_I4_ROW = 4     # 2 signed int4 (+8 offset -> 0..15) per byte
ENC_I4_COL = 5
ENC_T2_ROW = 6     # 4 trits (2 bits each, 0..2 -> -1..+1) per byte
ENC_T2_COL = 7
ENC_I4_2D_COL = 8  # 2D avg-pred mod16, pawn r1/r8 skipped, col-major nibbles

ENC_NAMES = {
    ENC_I8_ROW: "i8_row",
    ENC_I8_COL: "i8_col",
    ENC_B3_ROW: "base3_row",
    ENC_B3_COL: "base3_col",
    ENC_I4_ROW: "i4_row",
    ENC_I4_COL: "i4_col",
    ENC_T2_ROW: "t2_row",
    ENC_T2_COL: "t2_col",
    ENC_I4_2D_COL: "i4_2d_col",
}


def pack_base3(arr: np.ndarray) -> bytes:
    """Pack {-1, 0, +1} flat int8 array into base-3 bytes (5 trits/byte)."""
    vals = (arr.astype(np.int16) + 1).astype(np.uint8)
    assert vals.min() >= 0 and vals.max() <= 2
    rem = (-len(vals)) % 5
    if rem:
        vals = np.concatenate([vals, np.ones(rem, dtype=np.uint8)])  # pad with 0 (code 1)
    v = vals.reshape(-1, 5)
    out = v[:, 0] + v[:, 1] * 3 + v[:, 2] * 9 + v[:, 3] * 27 + v[:, 4] * 81
    return out.astype(np.uint8).tobytes()


def pack_t2(arr: np.ndarray) -> bytes:
    """Pack {-1, 0, +1} flat int8 array into 2-bit codes (4 trits/byte)."""
    vals = (arr.astype(np.int16) + 1).astype(np.uint8)
    assert vals.min() >= 0 and vals.max() <= 2
    rem = (-len(vals)) % 4
    if rem:
        vals = np.concatenate([vals, np.ones(rem, dtype=np.uint8)])
    v = vals.reshape(-1, 4)
    out = v[:, 0] | (v[:, 1] << 2) | (v[:, 2] << 4) | (v[:, 3] << 6)
    return out.astype(np.uint8).tobytes()


def pack_i4(arr: np.ndarray) -> bytes:
    """Pack [-8, +7] flat int8 array into 4-bit nibbles offset by +8 (2/byte)."""
    vals = np.clip(arr.astype(np.int16) + 8, 0, 15).astype(np.uint8)
    if len(vals) & 1:
        vals = np.concatenate([vals, np.array([8], dtype=np.uint8)])
    v = vals.reshape(-1, 2)
    return (v[:, 0] | (v[:, 1] << 4)).astype(np.uint8).tobytes()


def pack_i4_2d_col(w: np.ndarray, half_input: bool) -> bytes:
    """2D avg-predicted mod-16 nibble packing, skipping impossible pawn ranks 1 & 8."""
    n_in, h = w.shape
    files = 4 if half_input else 8
    stride = 8 * files
    assert n_in == 12 * stride
    wt = w.astype(np.int16).reshape(2, 6, 8, files, h)
    out = np.empty(h * (n_in - 4 * files), dtype=np.uint8)
    k = 0
    for j in range(h):
        for c in range(2):
            for p in range(6):
                r0, r1 = (1, 7) if p == 0 else (0, 8)
                for r in range(r0, r1):
                    for f in range(files):
                        if r == r0 and f == 0:
                            pred = 0
                        elif r == r0:
                            pred = int(wt[c, p, r, f - 1, j])
                        elif f == 0:
                            pred = int(wt[c, p, r - 1, f, j])
                        else:
                            pred = (int(wt[c, p, r - 1, f, j]) + int(wt[c, p, r, f - 1, j])) >> 1
                        val = int(wt[c, p, r, f, j])
                        if val < -8 or val > 7:
                            raise ValueError(f"i4_2d_col weight out of [-8, 7]: {val}")
                        out[k] = (val - pred) & 15
                        k += 1
    if len(out) & 1:
        out = np.concatenate([out, np.zeros(1, dtype=np.uint8)])
    v = out.reshape(-1, 2)
    return (v[:, 0] | (v[:, 1] << 4)).astype(np.uint8).tobytes()


def build_raw_payload(blob: dict, enc: int) -> bytes:
    h = int(blob["hidden"])
    n_in = int(blob["num_inputs"])
    l1 = int(blob.get("l1", 0))
    buckets = int(blob.get("out_buckets", 1))
    flags = (1 if int(blob["hybrid"]) else 0) | (2 if int(blob["half_input"]) else 0) | (4 if l1 > 0 else 0)
    reserved = (l1 | (buckets << 8)) if l1 > 0 else 0
    header = struct.pack(
        "<HHBBHBBHiq",
        h, n_in, enc, flags, int(blob["QA"]),
        int(blob["s_shift"]), int(blob["out_shift"]), reserved,
        int(blob["out_mul"]), int(blob["b_out_q"]),
    )
    meta = blob["s_q"].astype("<u2").tobytes() + blob["b_ft_q"].astype("<i2").tobytes()
    if l1 > 0:
        meta += (
            blob["w_out_q"].astype("<i2").tobytes()
            + blob["out_b_q"].astype("<i4").tobytes()
            + struct.pack("<H", int(blob["l1_s_q"]))
            + blob["l1_b_q"].astype("<i4").tobytes()
            + pack_i4(blob["l1_w_q"].astype(np.int8).ravel())
        )
    else:
        meta += blob["w_out_q"].astype("<i2").tobytes()
    if flags & 1:
        meta += blob["base_half_q"].astype("<i2").tobytes()

    w = blob["w_ft_q"].astype(np.int8)  # (n_in, h)
    if enc == ENC_I4_2D_COL:
        wbytes = pack_i4_2d_col(w, bool(flags & 2))
    else:
        if enc in (ENC_I8_COL, ENC_B3_COL, ENC_I4_COL, ENC_T2_COL):
            flat = np.ascontiguousarray(w.T).reshape(-1)
        else:
            flat = np.ascontiguousarray(w).reshape(-1)

        if enc in (ENC_I8_ROW, ENC_I8_COL):
            wbytes = flat.tobytes()
        elif enc in (ENC_B3_ROW, ENC_B3_COL):
            wbytes = pack_base3(flat)
        elif enc in (ENC_T2_ROW, ENC_T2_COL):
            wbytes = pack_t2(flat)
        elif enc in (ENC_I4_ROW, ENC_I4_COL):
            wbytes = pack_i4(flat)
        else:
            raise ValueError(enc)
    return header + meta + wbytes


def xz_compress(data: bytes, params: str = "preset=9e,lc=3,lp=0,pb=0") -> bytes:
    proc = subprocess.run(
        ["xz", "--format=lzma", f"--lzma1={params}"],
        input=data, capture_output=True, check=True,
    )
    return proc.stdout


def candidate_encodings(blob: dict) -> list[int]:
    q = str(blob["quant"])
    if q == "ternary":
        return [ENC_I8_ROW, ENC_I8_COL, ENC_B3_ROW, ENC_B3_COL, ENC_T2_ROW, ENC_T2_COL]
    if q in ("int3", "int4"):
        return [ENC_I8_ROW, ENC_I8_COL, ENC_I4_ROW, ENC_I4_COL, ENC_I4_2D_COL]
    return [ENC_I8_ROW, ENC_I8_COL]


def verify_parity(model: TinyNNUE, blob: dict, val_path: str, n: int = 2048):
    cfg = model.cfg
    stm_lut, ntm_lut, _ = build_feature_luts(half_input=cfg.half_input)
    raw = load_val_tensor(val_path, max_rows=n)
    dec = decode_batch_gpu(torch.from_numpy(raw), torch.from_numpy(stm_lut),
                           torch.from_numpy(ntm_lut), cfg.num_inputs, mirror_aug=False)
    if dec is None:
        raise ValueError("No positions passed the parity filters")
    stm, ntm, scores, _ = dec
    stm_np, ntm_np, v_cp = stm.numpy(), ntm.numpy(), scores.numpy()
    device = next(model.parameters()).device
    with torch.no_grad():
        pred_f = model(stm.to(device), ntm.to(device)).cpu().numpy()
    pred_q = forward_quantized_np(blob, stm_np, ntm_np)
    diff = np.abs(pred_f - pred_q)
    if not np.isfinite(diff).all():
        raise ValueError("Non-finite parity results")
    quiet = np.abs(v_cp) < 450
    mae_f = float(np.abs(pred_f[quiet] - v_cp[quiet]).mean()) if quiet.any() else None
    mae_q = float(np.abs(pred_q[quiet] - v_cp[quiet]).mean()) if quiet.any() else None
    mae = f"float={mae_f:.2f}cp int={mae_q:.2f}cp" if quiet.any() else "n/a"
    print(f"Parity ({len(scores)} pos): max|float-int|={diff.max():.2f}cp, mean={diff.mean():.2f}cp | MAE450 {mae}")
    return {"max_diff_cp": float(diff.max()), "mean_diff_cp": float(diff.mean()), "mae450_float": mae_f, "mae450_int": mae_q}


def write_meta_header(path: Path, blob: dict, enc: int, xz_size: int, raw_size: int):
    h = int(blob["hidden"])
    n_in = int(blob["num_inputs"])
    half = int(blob["half_input"])
    hybrid = int(blob["hybrid"])
    l1 = int(blob.get("l1", 0))
    buckets = int(blob.get("out_buckets", 1))
    text = f"""// Auto-generated by nnue/export.py — do not edit by hand.
#pragma once
#define NNUE_HIDDEN {h}
#define NNUE_INPUTS {n_in}
#define NNUE_HALF_INPUT {half}
#define NNUE_HYBRID {hybrid}
#define NNUE_L1 {l1}
#define NNUE_BUCKETS {buckets}
#define NNUE_ENC {enc}
#define NNUE_QA {int(blob["QA"])}
#define NNUE_S_SHIFT {int(blob["s_shift"])}
#define NNUE_OUT_SHIFT {int(blob["out_shift"])}
#define NNUE_NET_RAW_BYTES {raw_size}
#define NNUE_NET_XZ_BYTES {xz_size}
"""
    path.write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", help="Path to trained .pt checkpoint")
    ap.add_argument("--out-dir", default="nnue/build", help="Directory for mini_net.bin and mini_meta.h")
    ap.add_argument("--val", default=DEFAULT_VAL_PATH)
    ap.add_argument("--full-out", default=None, help="Optional uncompressed raw payload for full quark")
    ap.add_argument("--tune-lzma", action="store_true", help="Sweep lc/lp/pb for extra ~1-5%% compression")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = NNUEConfig(**ckpt["cfg"])
    model = TinyNNUE(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    blob = model.export_quantized()
    sparsity = float((blob["w_ft_q"] == 0).mean())
    print(f"Loaded {args.ckpt}: quant={cfg.quant} inputs={cfg.num_inputs} H={cfg.hidden} hybrid={cfg.hybrid} sparsity={100*sparsity:.1f}%")
    verify_parity(model, blob, args.val)

    best = None
    lzma_params = ["preset=9e,lc=3,lp=0,pb=0"]
    if args.tune_lzma:
        lzma_params = [
            f"preset=9e,lc={lc},lp={lp},pb={pb}"
            for lc in (0, 2, 3) for lp in (0, 1, 2) for pb in (0, 1, 2)
            if lc + lp <= 4
        ]

    for enc in candidate_encodings(blob):
        raw = build_raw_payload(blob, enc)
        for p in lzma_params:
            comp = xz_compress(raw, p)
            if best is None or len(comp) < len(best[2]):
                best = (enc, raw, comp, p)
        if not args.tune_lzma:
            bpw = 8.0 * len(comp) / (cfg.num_inputs * cfg.hidden)
            print(f"  {ENC_NAMES[enc]:10s}: raw={len(raw):6d} B -> xz={len(comp):6d} B ({bpw:.2f} bits/w)")

    enc, raw, comp, best_p = best
    bpw = 8.0 * len(comp) / (cfg.num_inputs * cfg.hidden)
    print(f"BEST: {ENC_NAMES[enc]} ({best_p}) -> raw={len(raw):,} B, xz={len(comp):,} B ({bpw:.2f} bits/w)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net_path = out_dir / "mini_net.bin"
    meta_path = out_dir / "mini_meta.h"
    net_path.write_bytes(comp)
    write_meta_header(meta_path, blob, enc, len(comp), len(raw))
    print(f"Wrote {net_path} ({len(comp):,} B) and {meta_path}")

    if args.full_out:
        full_enc = ENC_I8_ROW
        full_raw = build_raw_payload(blob, full_enc)
        Path(args.full_out).write_bytes(full_raw)
        print(f"Wrote uncompressed full net: {args.full_out} ({len(full_raw):,} B)")


if __name__ == "__main__":
    main()
