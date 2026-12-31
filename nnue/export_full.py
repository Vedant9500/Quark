#!/usr/bin/env python3
"""Export a checkpoint trained by nnue/train_full.py into full_net.bin + full_net.raw + full_meta.h.

Matches nnue/full_rt.h (magic QF01) bit-for-bit.
"""
from __future__ import annotations

import argparse
import math
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch

import train_full as tf
import train_gpu as tg

QA = 256
S_SHIFT = 10
OUT_SHIFT = 32


def pack_flat_delta_i4(d_q: np.ndarray, dqmax: int) -> tuple[bytes, bool]:
    """Pack KB x 768 x H delta skipping pawn ranks 1 & 8 (flat trit or offset nibble)."""
    K, _, H = d_q.shape
    chunks = []
    is_trit = dqmax <= 1
    for kb in range(K):
        dk = d_q[kb].reshape(2, 6, 8, 8, H)
        parts = []
        for c in range(2):
            for p in range(6):
                r0, r1 = (1, 7) if p == 0 else (0, 8)
                parts.append(dk[c, p, r0:r1, :, :].reshape(-1, H))
        flat_d = np.concatenate(parts, axis=0).T.reshape(-1)
        if is_trit:
            t = (flat_d + 1).astype(np.uint8).reshape(-1, 4)
            chunks.append((t[:, 0] | (t[:, 1] << 2) | (t[:, 2] << 4) | (t[:, 3] << 6)).astype(np.uint8).tobytes())
        else:
            nib = (flat_d.astype(np.int16) + 8).astype(np.uint8)
            chunks.append((nib[0::2] | (nib[1::2] << 4)).astype(np.uint8).tobytes())
    return b"".join(chunks), is_trit


def pack_2d_delta_i4(d_q: np.ndarray) -> bytes:
    return b"".join(tf.pack_2d_col_vec(d_q[kb], 7) for kb in range(d_q.shape[0]))


def xz_best_thorough(data: bytes) -> tuple[bytes, str]:
    best = None
    best_p = ""
    for lc in (1, 2, 3, 4):
        for pb in (0, 1):
            p = f"preset=9e,lc={lc},lp=0,pb={pb}"
            out = subprocess.run(
                ["xz", "--format=lzma", f"--lzma1={p}"],
                input=data, capture_output=True, check=True,
            ).stdout
            if best is None or len(out) < len(best):
                best, best_p = out, p
    return best, best_p


def rebase_i4(base: np.ndarray, delta: np.ndarray, anchor: int):
    """Move as much as possible of one bucket into the shared int4 table."""
    baked = base.astype(np.int16) + delta
    # Each entry must satisfy -8 <= base <= 7 and -8 <= baked[k] - base <= 7.
    lower = np.maximum(-8, baked.max(axis=0) - 7)
    upper = np.minimum(7, baked.min(axis=0) + 8)
    if np.any(lower > upper):
        raise ValueError("King-bucket weights cannot be represented by int4 base and deltas")
    new_base = np.clip(baked[anchor], lower, upper).astype(np.int8)
    new_delta = (baked - new_base).astype(np.int8)
    np.testing.assert_array_equal(new_base.astype(np.int16) + new_delta, baked)
    return new_base, new_delta


def export_full(ckpt_path: Path, out_dir: Path, verify: bool = True, rebase: bool = False) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    sd = {k: v.float().numpy() for k, v in ckpt["state_dict"].items()}

    H = int(cfg["hidden"])
    K = int(cfg["king_buckets"])
    T = int(cfg["threats"])
    L1 = int(cfg["l1"])
    L2 = int(cfg["l2"])
    B = int(cfg["buckets"])
    ft_qmax = int(cfg["ft_qmax"])
    dqmax = int(cfg["delta_qmax"])
    l1_qmax = int(cfg["l1_qmax"])
    l2_qmax = int(cfg.get("l2_qmax", 7))
    ext_div = int(cfg.get("ext_div", 2))
    pw = bool(cfg.get("pairwise", False))
    learn_scale = bool(cfg.get("learn_scale", False))
    scale_cp = float(cfg.get("scale_cp", 400.0))

    assert H % 64 == 0, f"H={H} must be a multiple of 64"
    assert K in (1, 2, 4, 8)
    assert T in (0, 32)
    assert L1 == 32 and L2 in (0, 32)
    # Cap L1/L2 at 64 so AVX2 _mm256_maddubs_epi16 (255 * qmax * 2 <= 32767) never saturates.
    assert l1_qmax <= 64 and l2_qmax <= 64
    assert ext_div in (1, 2, 4)

    ft = sd["ft_weight"].copy()
    ft_b = sd["ft_bias"].copy()
    if "ft_s_base" in sd and int(sd.get("smooth_locked", 0)):
        s_vec = np.maximum(sd["ft_s_base"].copy(), 1e-4)
    else:
        s_vec = np.maximum(np.abs(ft).max(axis=0) / max(1, ft_qmax), 1e-4)
    if learn_scale:
        s_vec = np.maximum(s_vec * np.exp(np.clip(sd["ft_log_sm"], -1.0, 1.5)), 1e-4)
    s_unit = QA << S_SHIFT
    s_q = np.clip(np.rint(s_vec * s_unit), 1, 65535).astype(np.uint16)
    s_eff = s_q.astype(np.float64) / s_unit

    l1_w = sd["l1_weight"].copy()
    if pw:
        h2 = H // 2
        keys = s_q[:h2].astype(np.int64) * 1_000_000 + np.rint(np.abs(ft[:, :h2]).sum(0)).astype(np.int64)
        p_half = np.argsort(keys, kind="mergesort")
        perm = np.concatenate([p_half, p_half + h2])
        l1_perm = np.concatenate([p_half, p_half + h2])
    else:
        perm = np.lexsort((np.abs(l1_w[:H]).sum(1) + np.abs(l1_w[H:]).sum(1),
                           np.abs(ft).sum(0), s_q))
        l1_perm = np.concatenate([perm, perm + H])

    ft = ft[:, perm]
    ft_b = ft_b[perm]
    s_q = s_q[perm]
    s_eff = s_eff[perm]
    l1_w = l1_w[l1_perm, :]

    ft_i8 = ft_qmax > 7
    ft_q = np.clip(np.rint(ft / s_eff[None, :]), -ft_qmax, ft_qmax).astype(np.int8)
    b_ft_q = np.clip(np.rint(ft_b * QA), -32767, 32767).astype(np.int16)

    # Quantize L1
    if "l1_s_base" in sd and int(sd.get("smooth_locked", 0)):
        l1_s_f = max(float(sd["l1_s_base"]), 1e-4)
    else:
        l1_s_f = max(float(np.abs(l1_w).max()) / l1_qmax, 1e-4)
    if learn_scale:
        l1_s_f *= float(np.exp(np.clip(sd["l1_log_sm"], -1.0, 1.5)))
    l1_s_q = max(1, min(65535, int(round(l1_s_f * 65536.0))))
    l1_s_eff = l1_s_q / 65536.0
    l1_w_q = np.clip(np.rint(l1_w / l1_s_eff), -l1_qmax, l1_qmax).astype(np.int8)
    l1_b_q = np.clip(np.rint(sd["l1_bias"] * QA / l1_s_eff), -10**9, 10**9).astype(np.int32)

    l1_i8 = l1_qmax > 7
    l2_i8 = l2_qmax > 7
    # Quantize L2 (bucketed)
    l2_payload = b""
    l2_s_q = l2_b_q = l2_w_q = None
    if L2 > 0:
        l2_w = sd["l2_weight"]
        if "l2_s_base" in sd and int(sd.get("smooth_locked", 0)):
            l2_s = np.maximum(sd["l2_s_base"].copy(), 1e-4)
        else:
            l2_s = np.maximum(np.abs(l2_w).max(axis=(1, 2)) / l2_qmax, 1e-4)
        if learn_scale and "l2_log_sm" in sd:
            l2_s = np.maximum(l2_s * np.exp(np.clip(sd["l2_log_sm"], -1.0, 1.5)), 1e-4)
        l2_s_q = np.clip(np.rint(l2_s * 65536.0), 1, 65535).astype(np.uint16)
        l2_s_eff = l2_s_q.astype(np.float64) / 65536.0
        l2_w_q = np.clip(np.rint(l2_w / l2_s_eff[:, None, None]), -l2_qmax, l2_qmax).astype(np.int8)
        l2_b_q = np.clip(np.rint(sd["l2_bias"] * QA / l2_s_eff[:, None]), -10**9, 10**9).astype(np.int32)
        l2_w_bytes = l2_w_q.tobytes() if l2_i8 else tf.pack_flat_i4(l2_w_q)
        l2_payload = (
            l2_s_q.astype("<u2").tobytes()
            + l2_b_q.astype("<i4").tobytes()
            + l2_w_bytes
        )

    # Quantize output layer (int64 safe)
    out_w = sd["out_weight"]
    out_b = sd["out_bias"]
    units = scale_cp * (1 << OUT_SHIFT) / (QA * QA)
    out_mul = max(1, math.ceil(float(np.abs(out_w).max()) * units / 4096))
    w_out_scale = out_mul / units
    w_out_q = np.rint(out_w / w_out_scale).astype(np.int16)
    out_b_q = np.rint(out_b / w_out_scale * (QA * QA)).astype(np.int32)
    bound = int(np.abs(out_b_q.astype(np.int64)).max()) + QA * QA * int(np.abs(w_out_q.astype(np.int64)).sum(axis=1).max())
    assert out_mul < 2**31 and bound * out_mul < 2**63, "output overflow"

    # Encode FT base
    ft_bytes = tf.pack_2d_col_vec(ft_q, ft_qmax)

    # Encode delta (compare flat vs 2D-pred under LZMA when dqmax > 1)
    dlt_bytes = b""
    dlt_2d = False
    dlt_trit = False
    d_q = None
    if K > 1:
        d = sd["ft_delta"][:, :, perm]
        if d.shape[0] == 1 and K > 1:
            d_full = np.zeros((K, 768, H), dtype=d.dtype)
            d_full[0] = d[0]
            d = d_full
        d_q = np.clip(np.rint(d / s_eff[None, None, :]), -dqmax, dqmax).astype(np.int8)
        flat_b, is_trit = pack_flat_delta_i4(d_q, dqmax)
        if is_trit:
            dlt_bytes = flat_b
            dlt_trit = True
        else:
            b2d = pack_2d_delta_i4(d_q)
            xz_flat, _ = xz_best_thorough(flat_b)
            xz_2d, _ = xz_best_thorough(b2d)
            if len(xz_2d) < len(xz_flat):
                dlt_bytes = b2d
                dlt_2d = True
                print(f"delta encoding: 2D-pred wins ({len(xz_2d):,} vs flat {len(xz_flat):,} B)")
            else:
                dlt_bytes = flat_b
                dlt_2d = False
                print(f"delta encoding: flat wins ({len(xz_flat):,} vs 2D {len(xz_2d):,} B)")

    # Encode threats
    ext_bytes = b""
    ext_q = None
    if T > 0:
        ext = sd["ext_weight"][:, perm]
        ext_q = np.clip(np.rint(ext / (s_eff[None, :] / float(ext_div))), -7, 7).astype(np.int8)
        ext_bytes = tf.pack_flat_i4(ext_q)

    # Header (32 bytes, QF01)
    ext_bits = {1: 0, 2: 1, 4: 2}[ext_div] << 4
    flags = (
        (1 if pw else 0)
        | (2 if dlt_2d else 0)
        | (4 if dlt_trit else 0)
        | (8 if ft_i8 else 0)
        | ext_bits
        | (64 if l1_i8 else 0)
        | (128 if l2_i8 else 0)
    )
    hdr = struct.pack(
        "<4sHBBBBBBHBBiHHQ",
        b"QF01", H, K, T, L1, L2, B, flags,
        QA, S_SHIFT, OUT_SHIFT, out_mul, l1_s_q, 0, 0
    )
    assert len(hdr) == 32

    l1_w_bytes = l1_w_q.tobytes() if l1_i8 else tf.pack_flat_i4(l1_w_q)
    head = (
        hdr
        + s_q.astype("<u2").tobytes()
        + b_ft_q.astype("<i2").tobytes()
        + w_out_q.astype("<i2").tobytes()
        + out_b_q.astype("<i4").tobytes()
        + l1_b_q.astype("<i4").tobytes()
        + l1_w_bytes
        + l2_payload
    )
    raw = head + ft_bytes + dlt_bytes + ext_bytes

    # Verify baked FT range fits cleanly in int8 and AVX-512 mulhrs range
    baked = ft_q.astype(np.int16) + (d_q if d_q is not None else 0)
    max_baked = int(np.abs(baked).max())
    assert max_baked <= 127, f"baked weight overflow: {max_baked}"

    net_xz, best_p = xz_best_thorough(raw)
    if rebase and not ft_i8 and K > 1 and not dlt_trit:
        # Compare complete payloads. The original encoding remains a candidate.
        flat_head = bytearray(head)
        flat_head[struct.calcsize("<4sHBBBBB")] &= ~2  # clear 2D delta flag
        for anchor in range(K):
            base, delta = rebase_i4(ft_q, d_q, anchor)
            trial = bytes(flat_head) + tf.pack_2d_col_vec(base, 7) + pack_flat_delta_i4(delta, 7)[0] + ext_bytes
            compressed, params = xz_best_thorough(trial)
            print(f"int4 base from bucket {anchor}: {len(compressed):,} B")
            if len(compressed) < len(net_xz):
                raw, net_xz, best_p = trial, compressed, params
                ft_q, d_q = base, delta
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "full_net.raw"
    xz_path = out_dir / "full_net.bin"
    meta_path = out_dir / "full_meta.h"
    raw_path.write_bytes(raw)
    xz_path.write_bytes(net_xz)

    meta = "\n".join([
        "// Auto-generated by nnue/export_full.py — do not edit by hand.",
        "#pragma once",
        f"#define NNUE_HIDDEN {H}",
        f"#define NNUE_KING_BUCKETS {K}",
        f"#define NNUE_THREATS {T}",
        f"#define NNUE_EXT_DIV {ext_div}",
        f"#define NNUE_L1 {L1}",
        f"#define NNUE_L2 {L2}",
        f"#define NNUE_BUCKETS {B}",
        f"#define NNUE_PAIRWISE {int(pw)}",
        f"#define NNUE_S_SHIFT {S_SHIFT}",
        f"#define NNUE_NET_RAW_BYTES {len(raw)}",
        f"#define NNUE_NET_XZ_BYTES {len(net_xz)}",
        "",
    ])
    meta_path.write_text(meta)
    print(f"Exported {xz_path}: raw={len(raw):,} B, xz={len(net_xz):,} B ({best_p}), max_baked={max_baked}")

    if verify:
        verify_int_eval(
            H, K, T, L1, L2, B, pw, ext_div, ft_q, d_q, ext_q,
            s_q, b_ft_q, l1_s_q, l1_b_q, l1_w_q, l2_s_q, l2_b_q, l2_w_q, w_out_q, out_b_q, out_mul
        )

    return {"raw_bytes": len(raw), "xz_bytes": len(net_xz), "xz_params": best_p, "max_baked": max_baked}


def verify_int_eval(H, K, T, L1, L2, B, pw, ext_div, ft_q, d_q, ext_q,
                    s_q, b_ft_q, l1_s_q, l1_b_q, l1_w_q, l2_s_q, l2_b_q, l2_w_q, w_out_q, out_b_q, out_mul):
    """Evaluate 2,048 fresh AV + LTB rows with exact integer math matching full_rt.h."""
    es = {4: 2, 2: 1, 1: 0}[ext_div]
    sh = S_SHIFT + es
    kb_map = tg.make_king_bucket_map(K)
    half = H // 2 if pw else H

    def check_set(name, path):
        cp, n, sq, f32 = tf.load_part_ext16(path, max_rows=2048)
        preds = np.empty(len(cp), dtype=np.float64)
        for i in range(len(cp)):
            ni = int(n[i])
            srow = sq[i, :ni]
            pcs = srow >> 6
            sqs = srow & 63
            wk = int(sqs[pcs == 5][0])
            bk = int(sqs[pcs == 11][0])
            wm = 0 if (wk & 4) else 7
            bm = 0 if (bk & 4) else 7
            wkb = int(kb_map[wk ^ wm])
            bkb = int(kb_map[(bk ^ 56) ^ bm])
            fl = int(f32[i])
            a8 = np.zeros(2 * half, dtype=np.int64)
            for p, (m, bk_i, is_b) in enumerate(((wm, wkb, False), (bm, bkb, True))):
                acc = np.zeros(H, dtype=np.int64)
                for k_val in srow:
                    ki = int(k_val)
                    fi = (int(tg.FLIP_TABLE[ki]) ^ m) if is_b else (ki ^ m)
                    acc += ft_q[fi]
                    if d_q is not None:
                        acc += d_q[bk_i, fi]
                ts = np.zeros(H, dtype=np.int64)
                if T > 0:
                    for b_i in range(32):
                        bit = (fl >> (b_i ^ (8 if is_b else 0))) & 1
                        if bit:
                            ts += ext_q[b_i]
                raw = (acc << es) + ts
                x = b_ft_q.astype(np.int64) + ((raw * s_q.astype(np.int64) + (1 << (sh - 1))) >> sh)
                x = np.clip(x, 0, 256)
                if pw:
                    a8[p * half:(p + 1) * half] = np.minimum(255, (x[:half] * x[half:]) >> 8)
                else:
                    a8[p * H:(p + 1) * H] = np.minimum(255, (x * x) >> 8)
            ob = max(0, min(B - 1, (ni - 2) // (32 // B)))
            d1 = l1_b_q.astype(np.int64) + a8 @ l1_w_q.astype(np.int64)
            h1 = np.clip((d1 * int(l1_s_q) + 32768) >> 16, 0, 256)
            if L2 > 0:
                h1_8 = np.minimum(255, (h1 * h1) >> 8)
                d2 = l2_b_q[ob].astype(np.int64) + h1_8 @ l2_w_q[ob].astype(np.int64)
                h2 = np.clip((d2 * int(l2_s_q[ob]) + 32768) >> 16, 0, 256)
                s = int(out_b_q[ob]) + int((h2 * h2 * w_out_q[ob].astype(np.int64)).sum())
            else:
                s = int(out_b_q[ob]) + int((h1 * h1 * w_out_q[ob].astype(np.int64)).sum())
            preds[i] = (s * out_mul) >> OUT_SHIFT
        cp_f = cp.astype(np.float64)
        wdl_mse = float(((1 / (1 + np.exp(-preds / 400.0)) - 1 / (1 + np.exp(-cp_f / 400.0))) ** 2).mean())
        m = np.abs(cp_f) < 450
        mae = float(np.abs(preds[m] - cp_f[m]).mean())
        print(f"INT-VERIFY {name}: wdl_mse={wdl_mse:.6f} mae450={mae:.2f} cp")

    check_set("FRESH_AV", tf.VAL_FRESH)
    check_set("LTBC", tf.VAL_LTB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--rebase", action="store_true",
                    help="Try equivalent int4 king-bucket decompositions and keep the smallest payload")
    args = ap.parse_args()
    export_full(args.ckpt, args.out_dir, verify=not args.no_verify, rebase=args.rebase)


if __name__ == "__main__":
    main()
