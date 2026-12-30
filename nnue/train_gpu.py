#!/usr/bin/env python3
"""Fast GPU QAT trainer for Quark Mini threat-aware NNUE on /mnt/games/quark-train.

Supports:
  - Variable hidden width H (96, 128, 160, 192, ...)
  - 32 or 48 pre-extracted threat/positional features (.part + .part.ext4)
  - Factorized king buckets: W[kb, f] = W_base[f] + W_delta[kb, f] (kb in {1,2,4,8})
  - SCReLU or Pairwise CReLU feature activation
  - Optional direct output skip connection (2H -> buckets)
  - Exact compression-aware QAT losses (2D-pred TV, L1 sparsity on FT/delta/L1/ext)
  - Exact integer export & LZMA size check (matches mini_rt.h / mini_eval.h)
"""
from __future__ import annotations

import argparse
import glob
import json
import lzma
import math
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DATA_DIR = Path("/mnt/games/quark-train")
VAL_DIR = Path("nnue/build/val48")

# Mirrored king square (files e..h = 4..7, ranks 0..7) -> bucket index
def make_king_bucket_map(num_buckets: int) -> np.ndarray:
    m = np.zeros(64, dtype=np.int64)
    for sq in range(64):
        r = sq >> 3
        f = sq & 7
        mf = f if f >= 4 else 7 - f  # 4..7 after king mirroring
        if num_buckets == 1:
            b = 0
        elif num_buckets == 2:
            # Castled corner (g/h on rank 1-2) vs rest
            b = 0 if (r <= 1 and mf >= 6) else 1
        elif num_buckets == 4:
            # 0: g/h rank 1-2, 1: e/f rank 1-2, 2: g/h rank 3-8, 3: e/f rank 3-8
            b = (0 if r <= 1 else 2) + (0 if mf >= 6 else 1)
        elif num_buckets == 8:
            rb = 0 if r == 0 else (1 if r == 1 else (2 if r <= 3 else 3))
            b = rb * 2 + (0 if mf >= 6 else 1)
        else:
            raise ValueError(f"Unsupported king_buckets={num_buckets}")
        m[sq] = b
    return m


# Build (768,) flip table: swap color, flip rank
FLIP_TABLE = np.array([((i + 384) % 768) ^ 56 for i in range(768)], dtype=np.int64)


def ste_round_clamp(x: torch.Tensor, qmax: int) -> torch.Tensor:
    xc = x.clamp(-qmax, qmax)
    return xc + (xc.round() - xc).detach()


def load_part(part_path: Path, max_rows: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a .part (70B/row) and its .ext4 (4B/row) into compact numpy arrays."""
    raw = np.fromfile(part_path, dtype="<u2").reshape(-1, 35)
    ext4 = np.fromfile(str(part_path) + ".ext4", dtype="<u4")
    assert len(raw) == len(ext4), f"size mismatch: {part_path}"
    if max_rows and len(raw) > max_rows:
        raw = raw[:max_rows]
        ext4 = ext4[:max_rows]
    cp = raw[:, 0].view("<i2").copy()
    n = raw[:, 1].astype(np.uint8)
    feat16 = raw[:, 2].astype(np.uint32)
    sq = raw[:, 3:].copy()  # (M, 32) uint16
    feats48 = feat16.astype(np.uint64) | (ext4.astype(np.uint64) << np.uint64(16))
    return cp, n, sq, feats48


def build_features_gpu(
    n_t: torch.Tensor,
    sq_t: torch.Tensor,
    f48_t: torch.Tensor,
    flip_t: torch.Tensor,
    kb_map_t: torch.Tensor,
    num_threats: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert raw (B, 32) sq & (B,) feats48 into white/black mirrored indices, king buckets, and threat bits.

    Padding index for pieces is 768.
    """
    B = sq_t.shape[0]
    ar = torch.arange(32, device=device)[None, :]
    valid = ar < n_t[:, None]
    sq = sq_t.long()
    piece = sq >> 6
    square = sq & 63
    # Find white king (piece == 5) and black king (piece == 11)
    is_wk = valid & (piece == 5)
    is_bk = valid & (piece == 11)
    wk_sq = (square * is_wk.long()).sum(dim=1)
    bk_sq = (square * is_bk.long()).sum(dim=1)
    # Mirror mask: 0 if file >= 4 (bit 2 set), else 7
    wm = torch.where((wk_sq & 4) != 0, 0, 7)
    bm = torch.where((bk_sq & 4) != 0, 0, 7)
    # White perspective: k ^ wm; Black perspective: flip[k] ^ bm
    w_idx = torch.where(valid, sq ^ wm[:, None], 768)
    b_idx = torch.where(valid, flip_t[sq.clamp(0, 767)] ^ bm[:, None], 768)
    # King buckets from mirrored king square (white sees wk, black sees flipped bk)
    w_kb = kb_map_t[wk_sq ^ wm]
    b_kb = kb_map_t[(bk_sq ^ 56) ^ bm]
    # Output bucket (total pieces)
    ob = ((n_t.long() - 2) // 4).clamp(0, 7)
    # Threat bits (B, num_threats) as float32 or bitmask
    # Using bit shift on int64 directly in PyTorch (signed int64 holds 48 bits easily)
    shifts = torch.arange(num_threats, device=device, dtype=torch.int64)[None, :]
    tw = ((f48_t[:, None] >> shifts) & 1).float()
    # Black flips bit ^= 8 within each 16-bit group
    b_shifts = shifts ^ 8
    tb = ((f48_t[:, None] >> b_shifts) & 1).float()
    return w_idx, b_idx, w_kb, b_kb, ob, tw, tb


class MiniThreatNNUE(nn.Module):
    def __init__(
        self,
        hidden: int = 96,
        l1: int = 16,
        out_buckets: int = 8,
        num_threats: int = 32,
        king_buckets: int = 1,
        pairwise: bool = False,
        out_scale_cp: float = 400.0,
        skip_out: bool = False,
        ext_div: float = 4.0,
        init_from_vec: str | None = None,
    ):
        super().__init__()
        self.hidden = hidden
        self.l1 = l1
        self.out_buckets = out_buckets
        self.num_threats = num_threats
        self.king_buckets = king_buckets
        self.pairwise = pairwise
        self.out_scale_cp = out_scale_cp
        self.skip_out = skip_out
        self.ext_div = ext_div

        # Base FT weights (768, H)
        self.ft_weight = nn.Parameter(torch.empty(768, hidden))
        nn.init.normal_(self.ft_weight, 0.0, 1.0 / math.sqrt(64))
        self.ft_bias = nn.Parameter(torch.zeros(hidden))

        # Factorized king-bucket delta (KB, 768, H), initialized to 0 so KB=1 == KB>1 at start
        if king_buckets > 1:
            self.ft_delta = nn.Parameter(torch.zeros(king_buckets, 768, hidden))
        else:
            self.register_parameter("ft_delta", None)

        # Threat feature weights (num_threats, H) — quantized with scale = s_ft / 4
        if num_threats > 0:
            self.ext_weight = nn.Parameter(torch.zeros(num_threats, hidden))
        else:
            self.register_parameter("ext_weight", None)

        l1_in = hidden if pairwise else 2 * hidden
        self.l1_weight = nn.Parameter(torch.empty(l1_in, l1))
        nn.init.normal_(self.l1_weight, 0.0, 1.0 / math.sqrt(l1_in))
        self.l1_bias = nn.Parameter(torch.zeros(l1))

        self.out_weight = nn.Parameter(torch.empty(out_buckets, l1))
        nn.init.normal_(self.out_weight, 0.0, 1.0 / math.sqrt(l1))
        self.out_bias = nn.Parameter(torch.zeros(out_buckets))

        if skip_out:
            self.skip_weight = nn.Parameter(torch.zeros(out_buckets, l1_in))
        else:
            self.register_parameter("skip_weight", None)

    def quant_ft(self):
        # Per-neuron scale based on base FT (and delta if any)
        w = self.ft_weight
        s = (w.abs().amax(dim=0, keepdim=True) / 7.0).clamp(min=1e-4)
        w_q = ste_round_clamp(w / s, 7)
        w_eff = w_q * s
        if self.ext_weight is not None:
            se = s / self.ext_div
            e_q = ste_round_clamp(self.ext_weight / se, 7)
            e_eff = e_q * se
        else:
            e_q = e_eff = None
        if self.ft_delta is not None:
            # Delta uses same per-neuron scale s (integer sum fits seamlessly!)
            d_q = ste_round_clamp(self.ft_delta / s.unsqueeze(0), 7)
            d_eff = d_q * s.unsqueeze(0)
        else:
            d_q = d_eff = None
        return w_eff, w_q, s, e_eff, e_q, d_eff, d_q

    def quant_l1(self):
        w = self.l1_weight
        s = (w.abs().amax() / 7.0).clamp(min=1e-4)
        q = ste_round_clamp(w / s, 7)
        return q * s, q, s

    def forward(self, w_idx, b_idx, w_kb, b_kb, ob, tw, tb):
        w_eff, _, _, e_eff, _, d_eff, _ = self.quant_ft()
        H = self.hidden
        B = w_idx.shape[0]
        if self.king_buckets == 1:
            pad = w_eff.new_zeros((1, H))
            w_pad = torch.cat([w_eff, pad], dim=0)
            acc = F.embedding_bag(
                torch.cat((w_idx, b_idx), dim=0), w_pad, mode="sum", padding_idx=768
            ) + self.ft_bias
            aw, ab = acc[:B], acc[B:]
        else:
            # Base accumulation via embedding_bag + sparse king-bucket delta via embedding_bag on offset indices
            pad = w_eff.new_zeros((1, H))
            w_pad = torch.cat([w_eff, pad], dim=0)
            acc = F.embedding_bag(
                torch.cat((w_idx, b_idx), dim=0), w_pad, mode="sum", padding_idx=768
            ) + self.ft_bias
            aw, ab = acc[:B], acc[B:]
            # Delta: flatten (KB * 768, H) + pad at KB * 768
            K = self.king_buckets
            d_flat = d_eff.reshape(K * 768, H)
            d_pad = torch.cat([d_flat, d_flat.new_zeros((1, H))], dim=0)
            pad_id = K * 768
            dw_idx = torch.where(w_idx < 768, w_idx + w_kb[:, None] * 768, pad_id)
            db_idx = torch.where(b_idx < 768, b_idx + b_kb[:, None] * 768, pad_id)
            dacc = F.embedding_bag(
                torch.cat((dw_idx, db_idx), dim=0), d_pad, mode="sum", padding_idx=pad_id
            )
            aw = aw + dacc[:B]
            ab = ab + dacc[B:]

        if e_eff is not None:
            aw = aw + tw @ e_eff
            ab = ab + tb @ e_eff

        if self.pairwise:
            h2 = H // 2
            cw = aw.clamp(0.0, 1.0)
            cb = ab.clamp(0.0, 1.0)
            pw = cw[:, :h2] * cw[:, h2:]
            pb = cb[:, :h2] * cb[:, h2:]
            feats = torch.cat([pw, pb], dim=1)
        else:
            aw_a = aw.clamp(0.0, 1.0).square()
            ab_a = ab.clamp(0.0, 1.0).square()
            feats = torch.cat([aw_a, ab_a], dim=1)

        l1_eff, _, _ = self.quant_l1()
        h1 = (feats @ l1_eff + self.l1_bias).clamp(0.0, 1.0).square()
        raw = (h1 * self.out_weight[ob]).sum(dim=1) + self.out_bias[ob]
        if self.skip_weight is not None:
            raw = raw + (feats * self.skip_weight[ob]).sum(dim=1)
        return raw

    def reg_loss(self, tv_reg: float, l1_reg: float, ext_l1_reg: float, delta_l1_reg: float, l1w_reg: float):
        # Raw (un-normalized) L1/TV penalties matching nnue/train.py.
        # Dividing by per-neuron absmax causes a death spiral where shrinking
        # neurons get exponentially larger regularization and die.
        loss = self.ft_weight.new_zeros(())
        if l1_reg > 0:
            loss = loss + l1_reg * self.ft_weight.abs().mean()
        if tv_reg > 0:
            w = self.ft_weight.view(2, 6, 8, 8, self.hidden)
            # Rank and file smoothness (matches 2D predictor without killing neurons)
            loss = loss + tv_reg * (
                (w[:, :, 1:, :, :] - w[:, :, :-1, :, :]).abs().mean()
                + (w[:, :, :, 1:, :] - w[:, :, :, :-1, :]).abs().mean()
            )
        if ext_l1_reg > 0 and self.ext_weight is not None:
            loss = loss + ext_l1_reg * self.ext_weight.abs().mean()
        if delta_l1_reg > 0 and self.ft_delta is not None:
            loss = loss + delta_l1_reg * self.ft_delta.abs().mean()
        if l1w_reg > 0:
            loss = loss + l1w_reg * self.l1_weight.abs().mean()
        return loss


def pack_i4_2d_col(w: np.ndarray) -> bytes:
    """Exact 2D-pred packing matching mini_eval.h / mini_rt.h (skipping pawn ranks 1 & 8)."""
    n_in, h = w.shape
    assert n_in == 768
    wt = w.astype(np.int16).reshape(2, 6, 8, 8, h)
    out = np.empty(h * 736, dtype=np.uint8)
    k = 0
    for j in range(h):
        for c in range(2):
            for p in range(6):
                r0, r1 = (1, 7) if p == 0 else (0, 8)
                for r in range(r0, r1):
                    for f in range(8):
                        if r == r0 and f == 0:
                            pred = 0
                        elif r == r0:
                            pred = int(wt[c, p, r, f - 1, j])
                        elif f == 0:
                            pred = int(wt[c, p, r - 1, f, j])
                        else:
                            pred = (int(wt[c, p, r - 1, f, j]) + int(wt[c, p, r, f - 1, j])) >> 1
                        val = int(wt[c, p, r, f, j])
                        out[k] = (val - pred) & 15
                        k += 1
    v = out.reshape(-1, 2)
    return (v[:, 0] | (v[:, 1] << 4)).astype(np.uint8).tobytes()


def pack_i4_flat(arr: np.ndarray) -> bytes:
    vals = np.clip(arr.astype(np.int16) + 8, 0, 15).astype(np.uint8).ravel()
    if len(vals) & 1:
        vals = np.concatenate([vals, np.array([8], dtype=np.uint8)])
    v = vals.reshape(-1, 2)
    return (v[:, 0] | (v[:, 1] << 4)).astype(np.uint8).tobytes()


def estimate_xz_size(model: MiniThreatNNUE) -> dict[str, int]:
    """Export quantized int weights and measure exact LZMA compressed byte sizes."""
    with torch.no_grad():
        _, w_q, _, _, e_q, _, d_q = model.quant_ft()
        _, l1_q, _ = model.quant_l1()
        ft_np = w_q.cpu().numpy().astype(np.int8)
        l1_np = l1_q.cpu().numpy().astype(np.int8)
        ext_np = e_q.cpu().numpy().astype(np.int8) if e_q is not None else np.zeros((0, model.hidden), np.int8)
        # Estimate raw + xz bytes
        ft_b = pack_i4_2d_col(ft_np)
        l1_b = pack_i4_flat(l1_np)
        ext_b = pack_i4_flat(ext_np)
        delta_b = b""
        if d_q is not None:
            d_np = d_q.cpu().numpy().astype(np.int8)
            # Pack deltas as sparse 2D or flat centered at 0
            delta_b = pack_i4_flat(d_np)
        meta_len = 24 + 4 * model.hidden + model.out_buckets * (2 * model.l1 + 4) + 2 + 4 * model.l1
        raw = bytearray(meta_len) + l1_b + ft_b + ext_b + delta_b
        # Realistic meta entropy ~650 B for h=96
        payload = l1_b + ft_b + ext_b + delta_b
        xz_p = min(
            len(subprocess.run(["xz", "--format=lzma", f"--lzma1=preset=9e,lc={lc},lp=0,pb={pb}"],
                               input=payload, capture_output=True, check=True).stdout)
            for lc in (2, 3) for pb in (0, 1)
        )
        est_meta = int(meta_len * 0.92)
        return {
            "raw_payload": len(payload),
            "xz_payload": xz_p,
            "est_net_xz": xz_p + est_meta,
            "ft_zeros": float((ft_np == 0).mean()),
            "dead_neurons": int(((ft_np == 0).mean(axis=0) > 0.95).sum()),
            "l1_zeros": float((l1_np == 0).mean()),
            "ext_zeros": float((ext_np == 0).mean()) if ext_np.size else 0.0,
            "delta_zeros": float((d_q.cpu().numpy() == 0).mean()) if d_q is not None else 0.0,
            "ft_xz": len(lzma.compress(ft_b, format=lzma.FORMAT_ALONE, preset=9 | lzma.PRESET_EXTREME)),
            "l1_xz": len(lzma.compress(l1_b, format=lzma.FORMAT_ALONE, preset=9 | lzma.PRESET_EXTREME)),
            "ext_xz": len(lzma.compress(ext_b, format=lzma.FORMAT_ALONE, preset=9 | lzma.PRESET_EXTREME)) if ext_b else 0,
            "delta_xz": len(lzma.compress(delta_b, format=lzma.FORMAT_ALONE, preset=9 | lzma.PRESET_EXTREME)) if delta_b else 0,
        }


@torch.no_grad()
def evaluate_val(model: MiniThreatNNUE, val_data, flip_t, kb_map_t, device, batch_size=16384):
    model.eval()
    cp, n, sq, f48 = val_data
    M = len(cp)
    sq_loss = 0.0
    mae_sum = 0.0
    mae_cnt = 0
    for i in range(0, M, batch_size):
        j = min(M, i + batch_size)
        cp_t = torch.from_numpy(cp[i:j]).to(device, non_blocking=True).float()
        n_t = torch.from_numpy(n[i:j]).to(device, non_blocking=True)
        sq_t = torch.from_numpy(sq[i:j]).to(device, non_blocking=True)
        f48_t = torch.from_numpy(f48[i:j].view(np.int64)).to(device, non_blocking=True)
        wi, bi, wk, bk, ob, tw, tb = build_features_gpu(n_t, sq_t, f48_t, flip_t, kb_map_t, model.num_threats, device)
        pred = model(wi, bi, wk, bk, ob, tw, tb)
        z = torch.sigmoid(pred)
        g = torch.sigmoid(cp_t / model.out_scale_cp)
        sq_loss += float(((z - g) ** 2).sum().item())
        mask = cp_t.abs() < 450
        if mask.any():
            pred_cp = pred[mask] * model.out_scale_cp
            mae_sum += float((pred_cp - cp_t[mask]).abs().sum().item())
            mae_cnt += int(mask.sum().item())
    model.train()
    return sq_loss / M, mae_sum / max(1, mae_cnt), mae_cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--l1", type=int, default=16)
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--threats", type=int, default=32)
    ap.add_argument("--king-buckets", type=int, default=1)
    ap.add_argument("--pairwise", action="store_true")
    ap.add_argument("--skip-out", action="store_true")
    ap.add_argument("--scale-cp", type=float, default=400.0)
    ap.add_argument("--shards", type=int, default=0, help="0 = all 76 shards")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--tv-reg", type=float, default=8e-4)
    ap.add_argument("--l1-reg", type=float, default=3e-4)
    ap.add_argument("--ext-l1-reg", type=float, default=1e-4)
    ap.add_argument("--delta-l1-reg", type=float, default=1e-3)
    ap.add_argument("--l1w-reg", type=float, default=1e-4)
    ap.add_argument("--ext-div", type=float, default=4.0)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--measure-xz", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(42)
    np.random.seed(42)

    flip_t = torch.from_numpy(FLIP_TABLE).to(device)
    kb_map_t = torch.from_numpy(make_king_bucket_map(args.king_buckets)).to(device)

    # Load validation (exact 234,488 HF+AV rows)
    vhf = load_part(VAL_DIR / "val_hf.part")
    vav = load_part(VAL_DIR / "val_av.part")
    val_all = tuple(np.concatenate([vhf[k], vav[k]], axis=0) for k in range(4))
    print(f"Loaded val: HF={len(vhf[0])}, AV={len(vav[0])}, total={len(val_all[0])}", flush=True)

    hf_parts = sorted(DATA_DIR.glob("hf_*.part"))
    av_parts = sorted(DATA_DIR.glob("av_*.part"))
    # Interleave HF and AV shards evenly
    all_parts = []
    if args.shards > 0:
        n_hf = max(1, round(args.shards * len(hf_parts) / (len(hf_parts) + len(av_parts))))
        n_av = max(0, args.shards - n_hf)
        hf_use, av_use = hf_parts[:n_hf], av_parts[:n_av]
    else:
        hf_use, av_use = hf_parts, av_parts
    # Round-robin interleave
    hi = ai = 0
    while hi < len(hf_use) or ai < len(av_use):
        if hi < len(hf_use):
            all_parts.append(hf_use[hi]); hi += 1
        if ai < len(av_use) and (hi * len(av_use) >= ai * len(hf_use)):
            all_parts.append(av_use[ai]); ai += 1
    print(f"Training on {len(all_parts)} shards ({len(hf_use)} HF + {len(av_use)} AV) x {args.epochs} ep, device={device}", flush=True)

    model = MiniThreatNNUE(
        hidden=args.hidden,
        l1=args.l1,
        out_buckets=args.buckets,
        num_threats=args.threats,
        king_buckets=args.king_buckets,
        pairwise=args.pairwise,
        out_scale_cp=args.scale_cp,
        skip_out=args.skip_out,
        ext_div=args.ext_div,
    ).to(device)
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    total_est_steps = args.epochs * len(all_parts) * (1_140_000 // args.batch)
    step = 0
    best_mse = 1e9
    best_sd = None
    t0 = time.time()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(args.log, "w") if args.log else None

    for ep in range(args.epochs):
        perm = np.random.default_rng(ep + 100).permutation(len(all_parts))
        for pi_idx, pi in enumerate(perm):
            cp, n, sq, f48 = load_part(all_parts[pi])
            order = np.random.default_rng(ep * 1000 + pi).permutation(len(cp))
            M = len(cp)
            for off in range(0, M - args.batch + 1, args.batch):
                idx = order[off : off + args.batch]
                cp_t = torch.from_numpy(cp[idx]).to(device, non_blocking=True).float()
                n_t = torch.from_numpy(n[idx]).to(device, non_blocking=True)
                sq_t = torch.from_numpy(sq[idx]).to(device, non_blocking=True)
                f48_t = torch.from_numpy(f48[idx].view(np.int64)).to(device, non_blocking=True)
                wi, bi, wk, bk, ob, tw, tb = build_features_gpu(
                    n_t, sq_t, f48_t, flip_t, kb_map_t, args.threats, device
                )
                # Cosine LR
                prog = min(1.0, step / max(1, total_est_steps))
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
                pred = model(wi, bi, wk, bk, ob, tw, tb)
                z = torch.sigmoid(pred)
                g = torch.sigmoid(cp_t / args.scale_cp)
                mse = ((z - g) ** 2).mean()
                reg = model.reg_loss(args.tv_reg, args.l1_reg, args.ext_l1_reg, args.delta_l1_reg, args.l1w_reg)
                loss = mse + reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                # EMA update
                d = args.ema
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        ema_sd[k].mul_(d).add_(v, alpha=1.0 - d)
                step += 1

            # Eval after every 12 shards (or last shard)
            if (pi_idx + 1) % 12 == 0 or (pi_idx + 1) == len(all_parts):
                bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_sd)
                vmse, vmae, vcnt = evaluate_val(model, val_all, flip_t, kb_map_t, device)
                dt = time.time() - t0
                rps = (step * args.batch) / max(1e-3, dt)
                rec = {
                    "ep": ep, "shard": pi_idx + 1, "step": step, "lr": round(lr, 6),
                    "val_mse": round(vmse, 6), "val_mae450": round(vmae, 3),
                    "rows_per_s": int(rps), "elapsed_s": round(dt, 1),
                }
                if vmse < best_mse:
                    best_mse = vmse
                    best_sd = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
                    rec["best"] = True
                print(json.dumps(rec), flush=True)
                if log_f:
                    log_f.write(json.dumps(rec) + "\n"); log_f.flush()
                model.load_state_dict(bak)
        if args.measure_xz:
            bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_sd)
            print(f"EP{ep}_SIZE:", json.dumps(estimate_xz_size(model)), flush=True)
            model.load_state_dict(bak)

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    vmse_hf, vmae_hf, _ = evaluate_val(model, vhf, flip_t, kb_map_t, device)
    vmse_av, vmae_av, _ = evaluate_val(model, vav, flip_t, kb_map_t, device)
    vmse_all, vmae_all, _ = evaluate_val(model, val_all, flip_t, kb_map_t, device)
    summary = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "best_all_mse": round(vmse_all, 6), "best_all_mae450": round(vmae_all, 3),
        "best_hf_mse": round(vmse_hf, 6), "best_hf_mae450": round(vmae_hf, 3),
        "best_av_mse": round(vmse_av, 6), "best_av_mae450": round(vmae_av, 3),
    }
    if args.measure_xz:
        summary["size"] = estimate_xz_size(model)
    print("SUMMARY:", json.dumps(summary), flush=True)
    if log_f:
        log_f.write("SUMMARY " + json.dumps(summary) + "\n")
        log_f.close()
    torch.save({"config": vars(args), "state_dict": best_sd, "summary": summary}, args.out)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
