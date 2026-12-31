#!/usr/bin/env python3
"""GPU QAT trainer & architecture sweep for Quark Full (256 KiB target).

Supports:
  - Variable hidden width H (256, 384, 512, 768, 1024, ...)
  - Factorized king buckets KB in {1, 2, 4, 8}: W[kb] = W_base + W_delta[kb]
  - Variable FT quantization qmax in {7 (int4), 15 (int5), 31 (int6), 127 (int8)}
  - Independent delta quantization dqmax in {1, 3, 7}
  - Optional threat rows T in {0, 32} (ext_div in {1, 2, 4})
  - SCReLU or Pairwise CReLU feature activation
  - L1 (int4 or int8) + optional bucketed L2 (int8) + B output buckets (8 or 16)
  - Fast vectorized ENC_I4_2D_COL / ENC_I8_2D_COL compression & LZMA-9e size check
  - Lossless neuron permutation sorting (by scale + L1 signature) before LZMA
  - Saves checkpoints/logs under /mnt/games/quark-full/ (avoids filling /mnt/data)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import train_gpu as tg

AV1_DIR = Path("/mnt/games/quark-train")
AV2_DIR = Path("/mnt/games/quark-train-av2")
LTBC_DIR = Path("/mnt/games/quark-train-curated-ltb")
VAL48_DIR = Path("nnue/build/val48")

VAL_FRESH = AV2_DIR / "val_av_fresh.part"
VAL_LTB = LTBC_DIR / "val_ltb_curated.part"

QA = 256
OUT_SHIFT = 32
S_SHIFT = 10


def load_part_ext16(part_path: Path, max_rows: int = 0, offset: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load .part (70B/row) + .ext (2B/row) or low-16 of .ext4 (4B/row)."""
    count = max_rows or -1
    raw = np.fromfile(part_path, dtype="<u2", offset=offset * 70,
                      count=35 * max_rows if max_rows else -1).reshape(-1, 35)
    ext_path = Path(str(part_path) + ".ext")
    if ext_path.exists():
        ext = np.fromfile(ext_path, dtype="<u2", offset=offset * 2, count=count)
    else:
        ext4 = np.fromfile(str(part_path) + ".ext4", dtype="<u4", offset=offset * 4, count=count)
        ext = (ext4 & np.uint32(0xFFFF)).astype("<u2")
    assert len(raw) == len(ext), f"size mismatch: {part_path} ({len(raw)} vs {len(ext)})"
    cp = raw[:, 0].view("<i2").copy()
    n = raw[:, 1].astype(np.uint8)
    feat16 = raw[:, 2].astype(np.uint32)
    sq = raw[:, 3:].copy()
    feats32 = (feat16 | (ext.astype(np.uint32) << np.uint32(16))).astype(np.uint64)
    return cp, n, sq, feats32


def pack_2d_col_vec(w: np.ndarray, qmax: int) -> bytes:
    """Vectorized 2D avg-pred col-major encoding skipping pawn ranks 1 & 8.

    Matches mini_eval.h / mini_rt.h bit-for-bit for qmax <= 7 (mod 16 nibble-packed).
    For qmax > 7, uses mod 256 byte-packed residuals.
    """
    n_in, h = w.shape
    assert n_in == 768
    wt = w.astype(np.int16).reshape(2, 6, 8, 8, h)
    # Build residuals per (c, p) in exact iteration order: j, c, p, r, f
    # Allocate (h, 2, 736//2=368) -> flatten
    chunks = []
    for c in range(2):
        for p in range(6):
            r0, r1 = (1, 7) if p == 0 else (0, 8)
            sub = wt[c, p, r0:r1, :, :]  # (R, 8, H)
            pred = np.zeros_like(sub)
            # r == r0, f > 0: left
            pred[0, 1:, :] = sub[0, :-1, :]
            # r > r0, f == 0: up
            if sub.shape[0] > 1:
                pred[1:, 0, :] = sub[:-1, 0, :]
                # r > r0, f > 0: (up + left) >> 1 (arithmetic right shift on int16!)
                pred[1:, 1:, :] = (sub[:-1, 1:, :] + sub[1:, :-1, :]) >> 1
            res = sub - pred  # (R, 8, H)
            chunks.append(res.reshape(-1, h))
    flat = np.concatenate(chunks, axis=0)  # (736, H)
    # Transpose to (H, 736) = j-outermost order!
    flat_t = flat.T.reshape(-1)
    if qmax <= 7:
        nib = (flat_t & 15).astype(np.uint8)
        packed = (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8)
        return packed.tobytes()
    return (flat_t & 255).astype(np.uint8).tobytes()


def pack_flat_i4(w: np.ndarray) -> bytes:
    """Flat nibble packing (val + 8), low nibble first."""
    v = (w.reshape(-1).astype(np.int16) + 8).astype(np.uint8)
    assert np.all(v < 16)
    if len(v) & 1:
        v = np.append(v, np.uint8(8))
    return (v[0::2] | (v[1::2] << 4)).astype(np.uint8).tobytes()


def pack_flat_i8(w: np.ndarray) -> bytes:
    return np.clip(w, -128, 127).astype(np.int8).tobytes()


def xz_best(data: bytes, fast: bool = False) -> tuple[bytes, str]:
    configs = [(2, 0), (3, 0)] if fast else [(1, 0), (2, 0), (3, 0), (2, 1), (3, 1)]
    best = None
    best_p = ""
    for lc, pb in configs:
        p = f"preset=9e,lc={lc},lp=0,pb={pb}"
        out = subprocess.run(
            ["xz", "--format=lzma", f"--lzma1={p}"],
            input=data, capture_output=True, check=True,
        ).stdout
        if best is None or len(out) < len(best):
            best, best_p = out, p
    return best, best_p


def ste_round_clamp(x: torch.Tensor, qmax: int) -> torch.Tensor:
    xc = x.clamp(-qmax, qmax)
    return xc + (xc.round() - xc).detach()


def ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (x.round() - x).detach()


def clip_qa(x: torch.Tensor) -> torch.Tensor:
    """The runtime adds half a unit before shifting, including at exact ties."""
    x = x.clamp(0, 256)
    return x + ((x + 0.5).floor() - x).detach()


def byte_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    x = (a * b / 256).clamp(max=255)
    return x + (x.floor() - x).detach()


def make_king_bucket_map_ext(num_buckets: int) -> np.ndarray:
    """Mirrored king square (file 4..7, rank 0..7) -> bucket 0..K-1."""
    if num_buckets in (1, 2, 4, 8):
        return tg.make_king_bucket_map(num_buckets)
    raise ValueError(f"Unsupported king_buckets={num_buckets}")


class FullNNUE(nn.Module):
    def __init__(
        self,
        hidden: int = 512,
        king_buckets: int = 1,
        threats: int = 32,
        l1: int = 32,
        l2: int = 0,
        out_buckets: int = 16,
        ft_qmax: int = 7,
        delta_qmax: int = 7,
        l1_qmax: int = 7,
        l2_qmax: int = 127,
        ext_div: int = 2,
        pairwise: bool = False,
        scale_cp: float = 400.0,
        mirror_reg_use: bool = True,
        learn_scale: bool = False,
        single_delta: bool = False,
        runtime_qat: bool = False,
    ):
        super().__init__()
        self.hidden = hidden
        self.king_buckets = king_buckets
        self.threats = threats
        self.l1 = l1
        self.l2 = l2
        self.out_buckets = out_buckets
        self.ft_qmax = ft_qmax
        self.delta_qmax = delta_qmax
        self.l1_qmax = l1_qmax
        self.l2_qmax = l2_qmax
        self.ext_div = ext_div
        self.pairwise = pairwise
        self.scale_cp = scale_cp
        self.mirror_reg_use = mirror_reg_use
        self.learn_scale = learn_scale
        self.single_delta = single_delta
        self.runtime_qat = runtime_qat
        if runtime_qat and (not pairwise or single_delta or king_buckets < 2 or
                            threats != 32 or not l2 or min(ft_qmax, l1_qmax, l2_qmax) <= 0):
            raise ValueError("Runtime QAT needs a pairwise network with full king deltas, 32 threats and quantized L1/L2")

        # Feature transformer base (768, H)
        self.ft_weight = nn.Parameter(torch.empty(768, hidden))
        nn.init.normal_(self.ft_weight, 0.0, 1.0 / math.sqrt(64))
        self.ft_bias = nn.Parameter(torch.zeros(hidden))

        if king_buckets > 1:
            # With single_delta only bucket 0 (castled corner) receives a
            # learned delta; all other buckets share the base weights.  The
            # remaining buckets stay zero in the exported QF01 payload.
            n_delta = 1 if single_delta else king_buckets
            self.ft_delta = nn.Parameter(torch.zeros(n_delta, 768, hidden))
        else:
            self.register_parameter("ft_delta", None)

        if threats > 0:
            self.ext_weight = nn.Parameter(torch.zeros(threats, hidden))
        else:
            self.register_parameter("ext_weight", None)

        # Optional learned log-multiplier on scale (prevents hard saturation & absmax jumps)
        if learn_scale:
            self.ft_log_sm = nn.Parameter(torch.zeros(hidden))
            self.l1_log_sm = nn.Parameter(torch.zeros(()))
            if l2 > 0:
                self.l2_log_sm = nn.Parameter(torch.zeros(out_buckets))
            else:
                self.register_parameter("l2_log_sm", None)
        else:
            self.register_parameter("ft_log_sm", None)
            self.register_parameter("l1_log_sm", None)
            self.register_parameter("l2_log_sm", None)
        # Registered buffers for smooth-scale QAT (frozen base step, no outlier spikes)
        self.register_buffer("ft_s_base", torch.zeros(hidden))
        self.register_buffer("l1_s_base", torch.zeros(()))
        self.register_buffer("l2_s_base", torch.zeros(max(1, out_buckets)))
        self.register_buffer("qat_active", torch.tensor(1, dtype=torch.uint8))
        self.register_buffer("smooth_locked", torch.tensor(0, dtype=torch.uint8))

        l1_in = hidden if pairwise else 2 * hidden
        self.l1_weight = nn.Parameter(torch.empty(l1_in, l1))
        nn.init.normal_(self.l1_weight, 0.0, 1.0 / math.sqrt(l1_in))
        self.l1_bias = nn.Parameter(torch.zeros(l1))

        if l2 > 0:
            self.l2_weight = nn.Parameter(torch.empty(out_buckets, l1, l2))
            nn.init.normal_(self.l2_weight, 0.0, 1.0 / math.sqrt(l1))
            self.l2_bias = nn.Parameter(torch.zeros(out_buckets, l2))
            self.out_weight = nn.Parameter(torch.empty(out_buckets, l2))
            nn.init.normal_(self.out_weight, 0.0, 1.0 / math.sqrt(l2))
        else:
            self.register_parameter("l2_weight", None)
            self.register_parameter("l2_bias", None)
            self.out_weight = nn.Parameter(torch.empty(out_buckets, l1))
            nn.init.normal_(self.out_weight, 0.0, 1.0 / math.sqrt(l1))
        self.out_bias = nn.Parameter(torch.zeros(out_buckets))

    @torch.no_grad()
    def enable_qat_smooth(self, quantile: float = 0.998):
        """Transition from FP32 warmup to smooth QAT using robust percentile scales."""
        if self.ft_qmax > 0:
            # Per-neuron quantile avoids a single outlier crushing the other 767 weights
            q_val = torch.quantile(self.ft_weight.abs().float(), quantile, dim=0)
            self.ft_s_base.copy_((q_val / float(self.ft_qmax)).clamp(min=1e-3))
        if self.l1_qmax > 0:
            ql1 = torch.quantile(self.l1_weight.abs().float().reshape(-1), quantile)
            self.l1_s_base.copy_((ql1 / float(self.l1_qmax)).clamp(min=1e-3))
        if self.l2_weight is not None and self.l2_qmax > 0:
            ql2 = torch.quantile(self.l2_weight.abs().float().reshape(self.out_buckets, -1), quantile, dim=1)
            self.l2_s_base.copy_((ql2 / float(self.l2_qmax)).clamp(min=1e-3))
        if self.learn_scale:
            self.ft_log_sm.zero_()
            self.l1_log_sm.zero_()
            if self.l2_log_sm is not None:
                self.l2_log_sm.zero_()
        self.smooth_locked.fill_(1)
        self.qat_active.fill_(1)

    def _ft_scale(self) -> torch.Tensor:
        if self.ft_qmax <= 0:
            return self.ft_weight.new_ones(self.hidden)
        if self.smooth_locked.item():
            s = self.ft_s_base.clamp(min=1e-4)
        else:
            s = (self.ft_weight.detach().abs().amax(dim=0) / self.ft_qmax).clamp(min=1e-4)
        if self.learn_scale:
            s = s * self.ft_log_sm.clamp(-1.0, 1.5).exp()
        return s

    def quant_ft(self):
        if self.ft_qmax <= 0 or not self.qat_active.item():
            return self.ft_weight, self.ft_delta, self.ext_weight, None
        s = self._ft_scale()
        w_q = ste_round_clamp(self.ft_weight / s[None, :], self.ft_qmax)
        w_eff = w_q * s[None, :]
        d_eff = None
        if self.ft_delta is not None:
            d_q = ste_round_clamp(self.ft_delta / s[None, None, :], self.delta_qmax)
            d_eff = d_q * s[None, None, :]
        e_eff = None
        if self.ext_weight is not None:
            se = s / float(self.ext_div)
            e_q = ste_round_clamp(self.ext_weight / se[None, :], 7)
            e_eff = e_q * se[None, :]
        return w_eff, d_eff, e_eff, s

    def _l1_scale(self):
        if self.smooth_locked.item():
            s = self.l1_s_base.clamp(min=1e-4)
        else:
            s = (self.l1_weight.detach().abs().amax() / self.l1_qmax).clamp(min=1e-4)
        if self.learn_scale:
            s = s * self.l1_log_sm.clamp(-1.0, 1.5).exp()
        return s

    def quant_l1(self):
        if self.l1_qmax <= 0 or not self.qat_active.item():
            return self.l1_weight
        s = self._l1_scale()
        return ste_round_clamp(self.l1_weight / s, self.l1_qmax) * s

    def _l2_scale(self):
        if self.smooth_locked.item():
            s = self.l2_s_base.clamp(min=1e-4)[:, None, None]
        else:
            s = (self.l2_weight.detach().abs().amax(dim=(1, 2), keepdim=True) / self.l2_qmax).clamp(min=1e-4)
        if self.learn_scale and self.l2_log_sm is not None:
            s = s * self.l2_log_sm.clamp(-1.0, 1.5).exp()[:, None, None]
        return s

    def quant_l2(self):
        if self.l2_weight is None or self.l2_qmax <= 0 or not self.qat_active.item():
            return self.l2_weight
        s = self._l2_scale()
        return ste_round_clamp(self.l2_weight / s, self.l2_qmax) * s

    def forward_runtime(self, wi, bi, wk, bk, ob, tw, tb):
        """Train on the QF01 integer activations. Keep the final logit continuous."""
        unit = QA << S_SHIFT
        s = ste_round(self._ft_scale().clamp(min=1e-4) * unit).clamp(1, 65535) / unit
        w = ste_round_clamp(self.ft_weight / s, self.ft_qmax)
        d = ste_round_clamp(self.ft_delta / s, self.delta_qmax)
        # Bake king-bucket weights before lookup, as in full_rt.h.
        table = (w + d).flatten(0, 1)
        pad = len(table)
        idx = torch.cat((wi, bi))
        kb = torch.cat((wk, bk))
        idx = torch.where(idx < 768, idx + kb[:, None] * 768, pad)
        if table.is_cuda and self.king_buckets == 2:
            # At K=2, a batch of 16k positions fits in ~192 MiB. A dense
            # matrix product beats sorting a million indices in the backward
            # pass. Each occupied piece-square occurs once per perspective.
            occupied = table.new_zeros((len(idx), pad + 1))
            occupied.scatter_(1, idx, 1)
            acc = occupied[:, :pad] @ table
        else:
            acc = F.embedding_bag(idx, F.pad(table, (0, 0, 0, 1)), mode="sum", padding_idx=pad)
        ext = ste_round_clamp(self.ext_weight / (s / self.ext_div), 7)
        acc = acc + (torch.cat((tw, tb)) @ ext) / self.ext_div
        acc = clip_qa(acc * (QA * s) + ste_round(self.ft_bias * QA))
        left, right = acc.chunk(2, dim=1)
        feats = torch.cat(byte_product(left, right).chunk(2), dim=1)

        s1 = ste_round(self._l1_scale() * 65536).clamp(1, 65535) / 65536
        w1 = ste_round_clamp(self.l1_weight / s1, self.l1_qmax)
        bias1 = ste_round(self.l1_bias * QA / s1)
        h1 = clip_qa((feats @ w1 + bias1) * s1)
        h1 = byte_product(h1, h1)

        s2 = ste_round(self._l2_scale().clamp(min=1e-4) * 65536).clamp(1, 65535) / 65536
        w2 = ste_round_clamp(self.l2_weight / s2, self.l2_qmax)
        # One matrix product avoids gathering a 32x32 matrix for every position.
        all_dots = h1 @ w2.transpose(0, 1).flatten(1)
        dots = all_dots.view(-1, self.out_buckets, self.l2)[torch.arange(len(ob), device=ob.device), ob]
        bias2 = ste_round(self.l2_bias * QA / s2.squeeze(-1))
        h2 = clip_qa((dots + bias2[ob]) * s2.squeeze(-1)[ob])
        return ((h2 / QA).square() * self.out_weight[ob]).sum(1) + self.out_bias[ob]

    def forward(self, w_idx, b_idx, w_kb, b_kb, ob, tw, tb):
        if self.runtime_qat and self.qat_active.item():
            return self.forward_runtime(w_idx, b_idx, w_kb, b_kb, ob, tw, tb)
        B = w_idx.shape[0]
        H = self.hidden
        w_eff, d_eff, e_eff, _ = self.quant_ft()
        w_pad = torch.cat([w_eff, w_eff.new_zeros((1, H))], dim=0)
        acc = F.embedding_bag(torch.cat((w_idx, b_idx), dim=0), w_pad, mode="sum", padding_idx=768) + self.ft_bias
        aw = acc[:B]
        ab = acc[B:]

        if d_eff is not None:
            if self.single_delta:
                # Only bucket 0 (the first/rare castled bucket) uses the delta.
                d_flat = d_eff.reshape(768, H)
                d_pad = torch.cat([d_flat, d_flat.new_zeros((1, H))], dim=0)
                pad_id = 768
                dw_idx = torch.where((w_idx < 768) & (w_kb[:, None] == 0), w_idx, pad_id)
                db_idx = torch.where((b_idx < 768) & (b_kb[:, None] == 0), b_idx, pad_id)
            else:
                K = self.king_buckets
                d_flat = d_eff.reshape(K * 768, H)
                d_pad = torch.cat([d_flat, d_flat.new_zeros((1, H))], dim=0)
                pad_id = K * 768
                dw_idx = torch.where(w_idx < 768, w_idx + w_kb[:, None] * 768, pad_id)
                db_idx = torch.where(b_idx < 768, b_idx + b_kb[:, None] * 768, pad_id)
            dacc = F.embedding_bag(torch.cat((dw_idx, db_idx), dim=0), d_pad, mode="sum", padding_idx=pad_id)
            aw = aw + dacc[:B]
            ab = ab + dacc[B:]

        if e_eff is not None:
            aw = aw + tw @ e_eff
            ab = ab + tb @ e_eff

        if self.pairwise:
            h2 = H // 2
            cw = aw.clamp(0.0, 1.0)
            cb = ab.clamp(0.0, 1.0)
            feats = torch.cat([cw[:, :h2] * cw[:, h2:], cb[:, :h2] * cb[:, h2:]], dim=1)
        else:
            feats = torch.cat([aw.clamp(0.0, 1.0).square(), ab.clamp(0.0, 1.0).square()], dim=1)

        l1_eff = self.quant_l1()
        h1 = (feats @ l1_eff + self.l1_bias).clamp(0.0, 1.0).square()
        if self.l2 > 0:
            l2_eff = self.quant_l2()
            h2 = (torch.einsum("bl,blk->bk", h1, l2_eff[ob]) + self.l2_bias[ob]).clamp(0.0, 1.0).square()
            raw = (h2 * self.out_weight[ob]).sum(dim=1) + self.out_bias[ob]
        else:
            raw = (h1 * self.out_weight[ob]).sum(dim=1) + self.out_bias[ob]
        return raw

    def reg_loss(self, tv_reg: float, mir_reg: float, l1_reg: float, delta_l1_reg: float, delta_tv_reg: float, ext_l1_reg: float, l1w_reg: float):
        loss = self.ft_weight.new_zeros(())
        if l1_reg > 0:
            loss = loss + l1_reg * self.ft_weight.abs().mean()
        if tv_reg > 0 or mir_reg > 0:
            w = self.ft_weight.view(2, 6, 8, 8, self.hidden)
            if tv_reg > 0:
                loss = loss + tv_reg * (
                    (w[:, :, 1:, :, :] - w[:, :, :-1, :, :]).abs().mean()
                    + (w[:, :, :, 1:, :] - w[:, :, :, :-1, :]).abs().mean()
                )
            if mir_reg > 0 and self.mirror_reg_use:
                loss = loss + mir_reg * (w - w.flip(3)).abs().mean()
        if self.ft_delta is not None:
            if delta_l1_reg > 0:
                loss = loss + delta_l1_reg * self.ft_delta.abs().mean()
            if delta_tv_reg > 0:
                d = self.ft_delta.view(self.ft_delta.shape[0], 2, 6, 8, 8, self.hidden)
                loss = loss + delta_tv_reg * (
                    (d[:, :, :, 1:, :, :] - d[:, :, :, :-1, :, :]).abs().mean()
                    + (d[:, :, :, :, 1:, :] - d[:, :, :, :, :-1, :]).abs().mean()
                )
        if ext_l1_reg > 0 and self.ext_weight is not None:
            loss = loss + ext_l1_reg * self.ext_weight.abs().mean()
        if l1w_reg > 0:
            loss = loss + l1w_reg * self.l1_weight.abs().mean()
        return loss


def measure_compressed_size(model: FullNNUE, fast: bool = False) -> dict:
    """Measure exact quantized & LZMA-9e compressed bytes (with lossless neuron perm sort)."""
    sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    H = model.hidden
    K = model.king_buckets
    T = model.threats
    L1 = model.l1
    L2 = model.l2
    B = model.out_buckets
    ft_qmax = model.ft_qmax
    dqmax = model.delta_qmax
    l1_qmax = model.l1_qmax
    l2_qmax = model.l2_qmax

    ft = sd["ft_weight"].copy()
    ft_b = sd["ft_bias"].copy()
    if "ft_s_base" in sd and sd.get("smooth_locked", 0):
        s_vec = np.maximum(sd["ft_s_base"].copy(), 1e-4)
    else:
        s_vec = np.maximum(np.abs(ft).max(axis=0) / max(1, ft_qmax), 1e-4)
    if model.learn_scale:
        sm = np.exp(np.clip(sd["ft_log_sm"], -1.0, 1.5))
        s_vec = np.maximum(s_vec * sm, 1e-4)
    s_unit = QA << S_SHIFT
    s_q = np.clip(np.rint(s_vec * s_unit), 1, 65535).astype(np.uint16)
    s_eff = s_q.astype(np.float64) / s_unit

    # Lossless neuron permutation sort by (s_q, |ft| sum, L1 L1-norm)
    # Note: for pairwise, keep (j, j+H//2) paired!
    l1_w = sd["l1_weight"].copy()
    if model.pairwise:
        h2 = H // 2
        keys = (s_q[:h2].astype(np.int64) * 1000000
                + np.rint(np.abs(ft[:, :h2]).sum(0)).astype(np.int64))
        p_half = np.argsort(keys, kind="mergesort")
        perm = np.concatenate([p_half, p_half + h2])
        l1_perm = p_half
        l1_perm_full = np.concatenate([l1_perm, l1_perm + h2])
    else:
        keys = np.lexsort((np.abs(l1_w[:H]).sum(1) + np.abs(l1_w[H:]).sum(1),
                           np.abs(ft).sum(0), s_q))
        perm = keys
        l1_perm_full = np.concatenate([perm, perm + H])

    ft = ft[:, perm]
    ft_b = ft_b[perm]
    s_q = s_q[perm]
    s_eff = s_eff[perm]
    l1_w = l1_w[l1_perm_full, :]

    ft_q = np.clip(np.rint(ft / s_eff[None, :]), -ft_qmax, ft_qmax).astype(np.int8)
    ft_clip = float((np.abs(ft_q) == ft_qmax).mean())
    ft_zero = float((ft_q == 0).mean())
    dead_neurons = int((np.abs(ft_q).sum(axis=0) == 0).sum())

    # Encode raw payload sections
    ft_bytes = pack_2d_col_vec(ft_q, ft_qmax)
    delta_bytes = b""
    delta_zero = 0.0
    if K > 1:
        d = sd["ft_delta"][:, :, perm]
        if d.shape[0] == 1 and K > 1:
            d_full = np.zeros((K, 768, H), dtype=d.dtype)
            d_full[0] = d[0]
            d = d_full
        d_q = np.clip(np.rint(d / s_eff[None, None, :]), -dqmax, dqmax).astype(np.int8)
        delta_zero = float((d_q == 0).mean())
        # Compare 2D-pred vs direct zero-centered packing (flat wins when very sparse)
        chunks_d = []
        for kb in range(K):
            # Skip pawn ranks 1 & 8
            dk = d_q[kb].reshape(2, 6, 8, 8, H)
            parts = []
            for c in range(2):
                for p in range(6):
                    r0, r1 = (1, 7) if p == 0 else (0, 8)
                    parts.append(dk[c, p, r0:r1, :, :].reshape(-1, H))
            flat_d = np.concatenate(parts, axis=0).T.reshape(-1)  # (H*736,)
            if dqmax <= 1:
                # 2 bits per trit (val+1 in 0..2), 4 weights per byte
                t = (flat_d + 1).astype(np.uint8)
                t = t.reshape(-1, 4)
                chunks_d.append((t[:, 0] | (t[:, 1] << 2) | (t[:, 2] << 4) | (t[:, 3] << 6)).astype(np.uint8).tobytes())
            elif dqmax <= 7:
                # Offset nibble packing (val+8)
                nib = (flat_d.astype(np.int16) + 8).astype(np.uint8)
                chunks_d.append((nib[0::2] | (nib[1::2] << 4)).astype(np.uint8).tobytes())
            else:
                chunks_d.append(flat_d.astype(np.int8).tobytes())
        delta_bytes = b"".join(chunks_d)
    ext_bytes = b""
    ext_zero = 0.0
    if T > 0:
        ext = sd["ext_weight"][:, perm]
        ext_q = np.clip(np.rint(ext / (s_eff[None, :] / float(model.ext_div))), -7, 7).astype(np.int8)
        ext_zero = float((ext_q == 0).mean())
        ext_bytes = pack_flat_i4(ext_q)

    if "l1_s_base" in sd and sd.get("smooth_locked", 0):
        l1_s_f = max(float(sd["l1_s_base"]), 1e-4)
    else:
        l1_s_f = max(float(np.abs(l1_w).max()) / max(1, l1_qmax), 1e-4)
    if model.learn_scale:
        l1_s_f *= float(np.exp(np.clip(sd["l1_log_sm"], -1.0, 1.5)))
    l1_s_q = max(1, min(65535, int(round(l1_s_f * 65536.0))))
    l1_s_eff = l1_s_q / 65536.0
    l1_w_q = np.clip(np.rint(l1_w / l1_s_eff), -l1_qmax, l1_qmax).astype(np.int8)
    l1_w_bytes = pack_flat_i4(l1_w_q) if l1_qmax <= 7 else pack_flat_i8(l1_w_q)
    l1_b_q = np.clip(np.rint(sd["l1_bias"] * QA / l1_s_eff), -10**9, 10**9).astype(np.int32)

    l2_bytes = b""
    if L2 > 0:
        l2_w = sd["l2_weight"]
        if "l2_s_base" in sd and int(sd.get("smooth_locked", 0)):
            l2_s = np.maximum(sd["l2_s_base"].copy(), 1e-4)
        else:
            l2_s = np.maximum(np.abs(l2_w).max(axis=(1, 2)) / max(1, l2_qmax), 1e-4)
        if model.learn_scale and "l2_log_sm" in sd:
            l2_s = np.maximum(l2_s * np.exp(np.clip(sd["l2_log_sm"], -1.0, 1.5)), 1e-4)
        l2_sq = np.clip(np.rint(l2_w / l2_s[:, None, None]), -l2_qmax, l2_qmax).astype(np.int8)
        l2_w_bytes = pack_flat_i4(l2_sq) if l2_qmax <= 7 else l2_sq.tobytes()
        l2_s_q = np.clip(np.rint(l2_s * 65536.0), 1, 65535).astype("<u2")
        l2_b_q = np.clip(np.rint(sd["l2_bias"] * QA / l2_s[:, None]), -32767, 32767).astype("<i2")
        l2_bytes = l2_s_q.tobytes() + l2_b_q.tobytes() + l2_w_bytes

    hdr = struct.pack("<HHBBHBBHiq", H, 768, 8 if ft_qmax <= 7 else 9, 0, QA, S_SHIFT, OUT_SHIFT, L1 | (B << 8), 0, 0)
    head_bytes = (
        hdr + s_q.astype("<u2").tobytes() + np.rint(ft_b * QA).astype("<i2").tobytes()
        + np.rint(sd["out_weight"] * 1024).astype("<i2").tobytes()
        + np.rint(sd["out_bias"] * 1024).astype("<i4").tobytes()
        + struct.pack("<H", l1_s_q) + l1_b_q.astype("<i4").tobytes() + l1_w_bytes + l2_bytes
    )
    raw_all = head_bytes + ft_bytes + delta_bytes + ext_bytes
    xz_all, best_p = xz_best(raw_all, fast=fast)
    # Approximate component breakdown
    ft_xz = len(xz_best(ft_bytes, fast=True)[0])
    delta_xz = len(xz_best(delta_bytes, fast=True)[0]) if delta_bytes else 0
    ext_xz = len(xz_best(ext_bytes, fast=True)[0]) if ext_bytes else 0
    head_xz = len(xz_best(head_bytes, fast=True)[0])
    return {
        "raw_bytes": len(raw_all),
        "xz_bytes": len(xz_all),
        "xz_params": best_p,
        "head_xz": head_xz,
        "ft_xz": ft_xz,
        "delta_xz": delta_xz,
        "ext_xz": ext_xz,
        "ft_zero": round(ft_zero, 4),
        "ft_clip": round(ft_clip, 4),
        "dead_neurons": dead_neurons,
        "delta_zero": round(delta_zero, 4),
        "ext_zero": round(ext_zero, 4),
    }


@torch.no_grad()
def eval_dataset(model: FullNNUE, data, flip_t, kb_t, device, bs=16384):
    model.eval()
    cp, n, sq, f32 = data
    M = len(cp)
    mse = mae = cnt = eg_mse = eg_cnt = 0.0
    for i in range(0, M, bs):
        j = min(M, i + bs)
        cp_t = torch.from_numpy(cp[i:j]).to(device).float()
        n_t = torch.from_numpy(n[i:j]).to(device)
        sq_t = torch.from_numpy(sq[i:j]).to(device)
        f32_t = torch.from_numpy(f32[i:j].view(np.int64)).to(device)
        wi, bi, wkb, bkb, _, tw, tb = tg.build_features_gpu(
            n_t, sq_t, f32_t, flip_t, kb_t, max(1, model.threats), device
        )
        if model.threats == 0:
            tw = tb = None
        ob = ((n_t.long() - 2) // (32 // model.out_buckets)).clamp(0, model.out_buckets - 1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=False):
            pred = model(wi, bi, wkb, bkb, ob, tw, tb).float()
        err2 = (torch.sigmoid(pred) - torch.sigmoid(cp_t / model.scale_cp)) ** 2
        mse += float(err2.sum())
        m = cp_t.abs() < 450
        if m.any():
            mae += float((pred[m] * model.scale_cp - cp_t[m]).abs().sum())
            cnt += float(m.sum())
        eg = n_t <= 10
        if eg.any():
            eg_mse += float(err2[eg].sum())
            eg_cnt += float(eg.sum())
    model.train()
    return mse / M, mae / max(1.0, cnt), eg_mse / max(1.0, eg_cnt)


# hf_00053/54 are the sealed final holdout source shards; never train on them.
SEALED_HOLDOUT_SHARDS = {"hf_00053.part", "hf_00054.part"}


def epoch_plan(parts, rng, mix_sources):
    """Split each shuffled source across the epoch without changing row weights."""
    sources = {}
    for i in rng.permutation(len(parts)):
        path = parts[i]
        n = path.stat().st_size // 70
        if not mix_sources:
            yield [(path, 0, n)]
        else:
            sources.setdefault(path.parent, []).append((path, n))
    if not mix_sources:
        return
    plan = [[] for _ in parts]
    for files in sources.values():
        total = sum(n for _, n in files)
        offset = 0
        for path, n in files:
            for i in range(len(parts)):
                start = max(0, total * i // len(parts) - offset)
                end = min(n, total * (i + 1) // len(parts) - offset)
                if end > start:
                    plan[i].append((path, start, end - start))
            offset += n
    yield from plan


def load_window(window):
    chunks = [load_part_ext16(path, n, offset) for path, offset, n in window]
    if len(chunks) == 1:
        return chunks[0]
    return tuple(np.concatenate(col) for col in zip(*chunks))


def collect_shards(
    mode: str,
    ltb_mult: int = 1,
    max_av1: int = 0,
    max_av2: int = 0,
    max_hf: int = 0,
    av1_dir: Path | None = None,
    av2_dir: Path | None = None,
    hf_dir: Path | None = None,
    ltbc_dir: Path | None = None,
    extra_av_dirs: tuple[Path, ...] = (),
) -> list[Path]:
    av1_dir = av1_dir or AV1_DIR
    av2_dir = av2_dir or AV2_DIR
    hf_dir = hf_dir or AV1_DIR
    ltbc_dir = ltbc_dir or LTBC_DIR
    av1 = sorted(av1_dir.glob("av_*.part"))
    av2 = sorted(p for p in av2_dir.glob("*.part") if not p.name.startswith("val_"))
    for directory in extra_av_dirs:
        extra = sorted(p for p in directory.glob("*.part") if not p.name.startswith("val_"))
        if not extra:
            raise ValueError(f"No AV training shards in {directory}")
        av2.extend(extra)
    hf = sorted(p for p in hf_dir.glob("hf_*.part") if p.name not in SEALED_HOLDOUT_SHARDS)
    ltbc = sorted(p for p in ltbc_dir.glob("*.part") if not p.name.startswith("val_"))
    if max_av1:
        av1 = av1[:max_av1]
    if max_av2:
        av2 = av2[:max_av2]
    if max_hf:
        hf = hf[:max_hf]
    if mode == "av_ltb":
        return av1 + av2 + ltbc * ltb_mult
    if mode == "av_only":
        return av1 + av2
    if mode == "all":
        return av1 + av2 + hf + ltbc * ltb_mult
    raise ValueError(f"Unknown data mode: {mode}")


@torch.no_grad()
def warm_start(model: FullNNUE, checkpoint: dict):
    """Copy a QAT checkpoint, optionally duplicating feature pairs or widening L1/L2 qmax."""
    cfg, state = checkpoint["config"], checkpoint["state_dict"].copy()
    for key in ("king_buckets", "threats", "ext_div", "l1", "l2", "ft_qmax", "delta_qmax",
                "learn_scale", "pairwise", "single_delta"):
        if cfg.get(key, False) != getattr(model, key):
            raise ValueError(f"Warm start requires matching {key}")
    if not state["smooth_locked"].item() or not state["qat_active"].item():
        raise ValueError("Warm start requires a checkpoint with locked QAT scales")
    # Allow widening L1/L2 quantization range (e.g. int4 -> 7-bit int8) from the same checkpoint.
    for qkey, bkey in (("l1_qmax", "l1_s_base"), ("l2_qmax", "l2_s_base")):
        old_q = int(cfg.get(qkey, 0))
        new_q = int(getattr(model, qkey))
        if old_q != new_q:
            if new_q < old_q or old_q <= 0 or bkey not in state:
                raise ValueError(f"Warm start requires matching or wider {qkey} ({old_q} -> {new_q})")
            ratio = min(4.0, float(new_q) / float(old_q))
            state[bkey] = (state[bkey] / ratio).clamp(min=1e-4)
    old = cfg["hidden"]
    if old != model.hidden:
        if not model.pairwise or not old < model.hidden <= old * 2 or model.hidden % 64:
            raise ValueError("Widen pairwise networks by up to 2x in multiples of 64")
        # Each pair feeds one row per perspective. Split those rows in integer
        # space so the duplicated activations still give the exact same dot.
        half = old // 2
        scale = state["l1_s_base"].clamp(min=1e-4)
        if model.learn_scale:
            scale = scale * state["l1_log_sm"].clamp(-1, 1.5).exp()
        scale = (scale * 65536).round().clamp(1, 65535) / 65536
        q = (state["l1_weight"] / scale).round().clamp(-model.l1_qmax, model.l1_qmax)
        importance = q.view(2, half, -1).abs().sum((0, 2))
        selected = importance.argsort(descending=True, stable=True)[:(model.hidden - old) // 2]
        idx = torch.cat((torch.arange(half), selected))
        both = torch.cat((idx, idx + half))
        for name in ("ft_weight", "ft_bias", "ft_delta", "ext_weight", "ft_s_base", "ft_log_sm"):
            if name in state:
                state[name] = state[name].index_select(-1, both)
        duplicate = torch.cat((selected, selected + half))
        part = (q[duplicate] / 2).trunc()
        q[duplicate] -= part
        widened = torch.cat((q.view(2, half, -1), part.view(2, len(selected), -1)), dim=1)
        state["l1_weight"] = widened.reshape(model.hidden, model.l1) * scale
    model.load_state_dict(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--king-buckets", type=int, default=1)
    ap.add_argument("--threats", type=int, default=32, choices=(0, 32))
    ap.add_argument("--ext-div", type=int, default=2, choices=(1, 2, 4))
    ap.add_argument("--l1", type=int, default=32)
    ap.add_argument("--l2", type=int, default=0)
    ap.add_argument("--buckets", type=int, default=16)
    ap.add_argument("--ft-qmax", type=int, default=7)
    ap.add_argument("--delta-qmax", type=int, default=7)
    ap.add_argument("--l1-qmax", type=int, default=7)
    ap.add_argument("--l2-qmax", type=int, default=127)
    ap.add_argument("--pairwise", action="store_true")
    ap.add_argument("--learn-scale", action="store_true")
    ap.add_argument("--single-delta", action="store_true",
                    help="Train only the first king-bucket delta; other buckets share the base weights")
    ap.add_argument("--data", choices=("av_ltb", "av_only", "all"), default="av_ltb")
    ap.add_argument("--clean-root", type=Path, default=None,
                    help="Optional filtered training root with av/, avf/, hf/, ltbc/ shard directories")
    ap.add_argument("--extra-av-dir", action="append", default=[],
                    help="Extra clean AV .part/.ext shards (repeat for additional directories)")
    ap.add_argument("--init", help="Start from a locked QAT checkpoint at the same or a smaller width")
    ap.add_argument("--runtime-qat", action="store_true", help="Simulate the packed network's integer activations")
    ap.add_argument("--freeze-scales", action="store_true", help="Keep the checkpoint's quantization scales fixed")
    ap.add_argument("--mix-sources", action="store_true",
                    help="Mix training directories in proportion to their row counts within each shuffled window")
    ap.add_argument("--max-hf", type=int, default=0, help="Limit HF shards in --data all (0 uses all)")
    ap.add_argument("--ltb-mult", type=int, default=2)
    ap.add_argument("--max-shards", type=int, default=0, help="Cap total shards per epoch (0 = all)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.9985)
    ap.add_argument("--tv-reg", type=float, default=6e-4)
    ap.add_argument("--mir-reg", type=float, default=3e-4)
    ap.add_argument("--l1-reg", type=float, default=1.5e-4)
    ap.add_argument("--delta-l1-reg", type=float, default=4e-4)
    ap.add_argument("--delta-tv-reg", type=float, default=4e-4)
    ap.add_argument("--ext-l1-reg", type=float, default=5e-5)
    ap.add_argument("--l1w-reg", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=0, help="Eval every N shards (0 = end of epoch)")
    ap.add_argument("--qat-warmup-frac", type=float, default=0.0, help="Fraction of training in smooth FP32 before locking percentile QAT scales")
    ap.add_argument("--qat-quantile", type=float, default=0.998)
    ap.add_argument("--fast-xz", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    if args.init and args.qat_warmup_frac:
        ap.error("--init preserves locked scales and cannot restart FP32 warmup")
    if args.freeze_scales and not args.init:
        ap.error("--freeze-scales requires --init")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = vars(args).copy()
    cfg["out_dir"] = str(args.out_dir)
    if cfg.get("clean_root") is not None:
        cfg["clean_root"] = str(cfg["clean_root"])

    model = FullNNUE(
        hidden=args.hidden,
        king_buckets=args.king_buckets,
        threats=args.threats,
        l1=args.l1,
        l2=args.l2,
        out_buckets=args.buckets,
        ft_qmax=args.ft_qmax,
        delta_qmax=args.delta_qmax,
        l1_qmax=args.l1_qmax,
        l2_qmax=args.l2_qmax,
        ext_div=args.ext_div,
        pairwise=args.pairwise,
        learn_scale=args.learn_scale,
        single_delta=args.single_delta,
        runtime_qat=args.runtime_qat,
    ).to(device)
    if args.init:
        warm_start(model, torch.load(args.init, map_location="cpu", weights_only=True))
    if args.freeze_scales:
        for name, param in model.named_parameters():
            if name.endswith("_log_sm"):
                param.requires_grad_(False)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    flip_t = torch.from_numpy(tg.FLIP_TABLE).to(device)
    kb_t = torch.from_numpy(make_king_bucket_map_ext(args.king_buckets)).to(device)

    vhf = load_part_ext16(VAL48_DIR / "val_hf.part")
    vav = load_part_ext16(VAL48_DIR / "val_av.part")
    vfresh = load_part_ext16(VAL_FRESH)
    vltb = load_part_ext16(VAL_LTB)

    extra_dirs = tuple(map(Path, args.extra_av_dir))
    if args.clean_root is not None:
        all_parts = collect_shards(
            args.data, ltb_mult=args.ltb_mult,
            av1_dir=args.clean_root / "av", av2_dir=args.clean_root / "avf",
            hf_dir=args.clean_root / "hf", ltbc_dir=args.clean_root / "ltbc",
            extra_av_dirs=extra_dirs, max_hf=args.max_hf,
        )
    else:
        all_parts = collect_shards(args.data, ltb_mult=args.ltb_mult, extra_av_dirs=extra_dirs, max_hf=args.max_hf)
    if not all_parts:
        ap.error("No training shards found")
    rng = np.random.default_rng(args.seed)
    if args.max_shards and len(all_parts) > args.max_shards:
        # Stratified sample keeping AV and LTB proportional
        idx = np.linspace(0, len(all_parts) - 1, args.max_shards, dtype=int)
        parts = [all_parts[i] for i in idx]
    else:
        parts = list(all_parts)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"RUN {args.out_dir.name} | H={args.hidden} KB={args.king_buckets} T={args.threats} "
        f"L1={args.l1} L2={args.l2} B={args.buckets} Q={args.ft_qmax}/{args.delta_qmax}/{args.l1_qmax} "
        f"pw={int(args.pairwise)} params={n_params:,} | shards={len(parts)}×{args.epochs}ep",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    # Filtering produces uneven shard sizes. Match the actual last-batch rule.
    rows = [sum(n for _, _, n in window) for window in epoch_plan(parts, copy.deepcopy(rng), args.mix_sources)]
    cfg["shards"] = [str(p) for p in parts]
    est_steps = max(1, args.epochs * sum(n // args.batch + (n % args.batch >= 256) for n in rows))
    print(f"Training rows per epoch: {sum(rows):,}, total steps: {est_steps:,}", flush=True)
    qat_start_step = int(est_steps * args.qat_warmup_frac)
    if qat_start_step > 0:
        model.qat_active.fill_(0)
        ema_model.qat_active.fill_(0)
    step = 0
    seen = 0
    t0 = time.time()
    best_score = 1e9
    history = []

    def lr_at(s: int) -> float:
        p = min(1.0, s / max(1, est_steps))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * p))

    for ep in range(args.epochs):
        for si, window in enumerate(epoch_plan(parts, rng, args.mix_sources), 1):
            cp, n, sq, f32 = load_window(window)
            M = len(cp)
            seen += M
            perm = rng.permutation(M)
            for i in range(0, M, args.batch):
                if qat_start_step > 0 and step == qat_start_step and not model.smooth_locked.item():
                    model.enable_qat_smooth(args.qat_quantile)
                    # Reset EMA smoothly to the freshly locked QAT model
                    ema_model.load_state_dict(model.state_dict())
                    print(f"--- ENABLED SMOOTH QAT at step={step} (q={args.qat_quantile}, ft_s_p50={float(model.ft_s_base.median()):.4f}, l1_s={float(model.l1_s_base):.4f}) ---", flush=True)
                idx = perm[i : i + args.batch]
                if len(idx) < 256:
                    continue
                lr = lr_at(step)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                cp_t = torch.from_numpy(cp[idx]).to(device, non_blocking=True).float()
                n_t = torch.from_numpy(n[idx]).to(device, non_blocking=True)
                sq_t = torch.from_numpy(sq[idx]).to(device, non_blocking=True)
                f32_t = torch.from_numpy(f32[idx].view(np.int64)).to(device, non_blocking=True)
                wi, bi, wkb, bkb, _, tw, tb = tg.build_features_gpu(
                    n_t, sq_t, f32_t, flip_t, kb_t, max(1, args.threats), device
                )
                if args.threats == 0:
                    tw = tb = None
                ob = ((n_t.long() - 2) // (32 // args.buckets)).clamp(0, args.buckets - 1)
                pred = model(wi, bi, wkb, bkb, ob, tw, tb).float()
                mse = ((torch.sigmoid(pred) - torch.sigmoid(cp_t / model.scale_cp)) ** 2).mean()
                reg = model.reg_loss(
                    args.tv_reg, args.mir_reg, args.l1_reg,
                    args.delta_l1_reg, args.delta_tv_reg, args.ext_l1_reg, args.l1w_reg
                )
                loss = mse + reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                # Update EMA (keep buffers in sync with model!)
                d = min(args.ema, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.lerp_(pm, 1.0 - d)
                    for be, bm in zip(ema_model.buffers(), model.buffers()):
                        be.copy_(bm)
                step += 1

            do_eval = (si == len(parts)) or (args.eval_every and si % args.eval_every == 0)
            if do_eval:
                hf_m, hf_a, _ = eval_dataset(ema_model, vhf, flip_t, kb_t, device)
                av_m, av_a, _ = eval_dataset(ema_model, vav, flip_t, kb_t, device)
                fr_m, fr_a, fr_eg = eval_dataset(ema_model, vfresh, flip_t, kb_t, device)
                lt_m, lt_a, lt_eg = eval_dataset(ema_model, vltb, flip_t, kb_t, device)
                blend = 0.65 * fr_m + 0.35 * lt_m
                dt = time.time() - t0
                rec = {
                    "ep": ep, "shard": si, "step": step, "seen": seen, "sec": round(dt, 1),
                    "hf_mse": round(hf_m, 6), "hf_mae": round(hf_a, 2),
                    "av_mse": round(av_m, 6), "av_mae": round(av_a, 2),
                    "fresh_mse": round(fr_m, 6), "fresh_mae": round(fr_a, 2), "fresh_eg": round(fr_eg, 6),
                    "ltb_mse": round(lt_m, 6), "ltb_mae": round(lt_a, 2), "ltb_eg": round(lt_eg, 6),
                    "blend": round(blend, 6),
                }
                history.append(rec)
                print(
                    f"ep={ep} s={si}/{len(parts)} ({dt:5.1f}s) {'QAT' if model.qat_active.item() else 'FP32'} lr={lr:.5f} | "
                    f"FR={fr_m:.6f}({fr_a:.2f}) EG={fr_eg:.5f} | "
                    f"LTB={lt_m:.6f}({lt_a:.2f}) EG={lt_eg:.5f} | "
                    f"HF={hf_m:.6f} | BL={blend:.6f}",
                    flush=True,
                )
                if model.qat_active.item() and blend < best_score:
                    best_score = blend
                    torch.save({"config": cfg, "state_dict": ema_model.state_dict(), "metrics": rec},
                               args.out_dir / "best.pt")
                if si == len(parts):
                    torch.save({"config": cfg, "state_dict": ema_model.state_dict(), "metrics": rec},
                               args.out_dir / f"ep{ep}.pt")

    # Measure final EMA model size (exact LZMA-9e)
    sz = measure_compressed_size(ema_model, fast=args.fast_xz)
    summary = {"config": cfg, "params": n_params, "best_blend": best_score, "history": history, "size": sz}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"DONE {args.out_dir.name} | xz={sz['xz_bytes']:,} B ({sz['xz_bytes']/1024:.1f} KiB) "
        f"[head={sz['head_xz']:,} ft={sz['ft_xz']:,} dlt={sz['delta_xz']:,} ext={sz['ext_xz']:,}] "
        f"ft_z={sz['ft_zero']:.3f} clip={sz['ft_clip']:.3f} dead={sz['dead_neurons']} dlt_z={sz['delta_zero']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
