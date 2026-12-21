"""Quantization-aware tiny SCReLU NNUE for Quark (ternary, int3, int4, int8, hybrid).

Architecture: (num_inputs -> H) x 2 -> 1 with SCReLU activation:
  acc_stm = b_ft + sum_{f in stm} W_ft[f]
  acc_ntm = b_ft + sum_{f in ntm} W_ft[f]
  out_cp  = out_scale * (b_out + dot(w_out[:H], screlu(acc_stm)) + dot(w_out[H:], screlu(acc_ntm)))
            + (optional symmetric base material/PST residual)

Quantization modes (`quant` / `qmax`):
  - "ternary"  : W_q in {-1, 0, +1}  (1.58-bit raw, ~0.8-1.4 bits/w after xz with sparsity)
  - "int3"     : W_q in [-3, +3]     (2.81-bit raw, ~2.0-2.5 bits/w after xz)
  - "int4"     : W_q in [-7, +7]     (3.91-bit raw, ~2.8-3.4 bits/w after xz)
  - "int8"     : W_q in [-127, +127] (baseline)
  - "fp32"     : unquantized reference

Per-neuron scale trick for ternary / low-bit QAT:
  Each hidden neuron j has a positive scale s_j (absmean for ternary, or
  absmax/qmax for int3/int4/int8). The integer accumulator stores raw sums of
  W_q in {-qmax..+qmax}, requiring ZERO multiplications during incremental
  board updates. At leaf evaluation, s_j is applied once per neuron (only H
  scalar multiplies total per leaf eval) and costs just 1-2 bytes/neuron.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

QA = 256      # fixed-point activation scale (1.0 == 256)
MAX_S_SHIFT = 16  # use as many fractional bits as fit in uint16 scales
OUT_SHIFT = 32  # output fixed-point multiplier shift (int64 safe, ~0.015% precision)
QMAX_MAP = {
    "fp32": 0,
    "ternary": 1,
    "int3": 3,
    "int4": 7,
    "int8": 127,
}

# Standard symmetric piece values (centipawns) to initialize optional hybrid base.
INIT_PIECE_CP = [100.0, 320.0, 330.0, 500.0, 950.0, 0.0]


def ste_round_clamp(x: torch.Tensor, qmax: int) -> torch.Tensor:
    # Clip gradient outside [-qmax, qmax] so outliers cannot drift and blow up absmean scale.
    xc = x.clamp(-qmax, qmax)
    return xc + (xc.round() - xc).detach()


@dataclass
class NNUEConfig:
    hidden: int = 128
    half_input: bool = False       # False -> 768, True -> 384 (file-mirrored)
    quant: str = "ternary"         # fp32 | ternary | int3 | int4 | int8
    hybrid: bool = False           # add symmetric linear material+PST residual base
    per_neuron_scale: bool = True  # per-neuron scale s_j (critical for ternary!)
    out_scale_cp: float = 400.0    # multiplier converting unit output to centipawns
    ternary_thresh: float = 1.0    # scale factor on absmean (>1 increases zero sparsity)
    l1: int = 0                    # optional hidden L1 layer (2H -> L1 -> out_buckets), int4 weights
    out_buckets: int = 1           # material/piece-count output buckets (used when l1 > 0)

    def __post_init__(self):
        if not 1 <= self.hidden <= 65535:
            raise ValueError("hidden must fit a positive uint16")
        if not 0 <= self.l1 <= 255:
            raise ValueError("l1 must fit uint8")
        if not 1 <= self.out_buckets <= 16:
            raise ValueError("out_buckets must be in [1, 16]")
        if self.l1 == 0 and self.out_buckets != 1:
            raise ValueError("out_buckets > 1 requires l1 > 0")
        if not all(math.isfinite(x) and x > 0 for x in (self.out_scale_cp, self.ternary_thresh)):
            raise ValueError("out_scale_cp and ternary_thresh must be positive and finite")

    @property
    def num_inputs(self) -> int:
        return 384 if self.half_input else 768

    @property
    def qmax(self) -> int:
        if self.quant not in QMAX_MAP:
            raise ValueError(f"Unknown quant mode: {self.quant}")
        return QMAX_MAP[self.quant]


class TinyNNUE(nn.Module):
    def __init__(self, cfg: NNUEConfig):
        super().__init__()
        self.cfg = cfg
        n_in, h = cfg.num_inputs, cfg.hidden

        # Extra padding row at index `n_in` fixed to 0 for padded EmbeddingBag lookups.
        self.ft_weight = nn.Parameter(torch.empty(n_in, h))
        nn.init.normal_(self.ft_weight, mean=0.0, std=0.05 if cfg.quant == "ternary" else 1.0 / math.sqrt(32 * 2))
        self.ft_bias = nn.Parameter(torch.zeros(h))

        if cfg.l1 > 0:
            self.l1_weight = nn.Parameter(torch.empty(2 * h, cfg.l1))
            nn.init.normal_(self.l1_weight, mean=0.0, std=1.0 / math.sqrt(2 * h))
            self.l1_bias = nn.Parameter(torch.zeros(cfg.l1))
            self.out_weight = nn.Parameter(torch.empty(cfg.out_buckets, cfg.l1))
            nn.init.normal_(self.out_weight, mean=0.0, std=1.0 / math.sqrt(cfg.l1))
            self.out_bias = nn.Parameter(torch.zeros(cfg.out_buckets))
        else:
            self.register_parameter("l1_weight", None)
            self.register_parameter("l1_bias", None)
            self.out_weight = nn.Parameter(torch.empty(2 * h))
            nn.init.normal_(self.out_weight, mean=0.0, std=1.0 / math.sqrt(2 * h))
            self.out_bias = nn.Parameter(torch.zeros(1))

        # Optional symmetric linear base (only STM half: 384 or 192 floats).
        # STM pieces add +base_half[t, sq]; NTM pieces subtract base_half[t, sq].
        if cfg.hybrid:
            half_size = n_in // 2
            per_type = half_size // 6
            init = torch.zeros(half_size)
            for t in range(6):
                init[t * per_type:(t + 1) * per_type] = INIT_PIECE_CP[t] / cfg.out_scale_cp
            self.base_half = nn.Parameter(init)
        else:
            self.register_parameter("base_half", None)

    def quant_ft_weight(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(w_eff, w_q, scale)` where `w_eff = w_q * scale` (with STE)."""
        w = self.ft_weight
        qmax = self.cfg.qmax
        if qmax == 0:
            ones = torch.ones((1, self.cfg.hidden), device=w.device, dtype=w.dtype)
            return w, w, ones

        if self.cfg.per_neuron_scale:
            dims = (0,)
        else:
            dims = (0, 1)

        if self.cfg.quant == "ternary":
            # BitNet-style absmean scaling; ternary_thresh > 1 pushes more weights to 0.
            s = (w.abs().mean(dim=dims, keepdim=True) * self.cfg.ternary_thresh).clamp(min=1e-4)
        else:
            s = (w.abs().amax(dim=dims, keepdim=True) / qmax).clamp(min=1e-4)

        w_q = ste_round_clamp(w / s, qmax)
        w_eff = w_q * s
        return w_eff, w_q, s

    def _base_cp(self, stm_idx: torch.Tensor, ntm_idx: torch.Tensor) -> torch.Tensor:
        # Color-symmetric PST base: index each side's pieces from its OWN perspective
        # (own pieces are in [0, half) in stm_idx; opponent's pieces are in [0, half) in ntm_idx).
        pad = self.base_half.new_zeros((1,))
        zeros = torch.zeros_like(self.base_half)
        tbl = torch.cat([self.base_half, zeros, pad], dim=0)
        return (tbl[stm_idx].sum(dim=1) - tbl[ntm_idx].sum(dim=1)) * self.cfg.out_scale_cp

    def quant_l1_weight(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.l1_weight
        s = (w.abs().amax() / 7.0).clamp(min=1e-4)
        q = ste_round_clamp(w / s, 7)
        return q * s, q, s

    def forward(self, stm_idx: torch.Tensor, ntm_idx: torch.Tensor) -> torch.Tensor:
        """Return predicted evaluation in centipawns (STM perspective), shape `(B,)`."""
        w_eff, _, _ = self.quant_ft_weight()
        pad = w_eff.new_zeros((1, w_eff.shape[1]))
        w_pad = torch.cat([w_eff, pad], dim=0)

        # Sum both perspectives without materializing two (B, 32, H) tensors.
        acc = F.embedding_bag(
            torch.cat((stm_idx, ntm_idx)), w_pad, mode="sum", padding_idx=self.cfg.num_inputs
        ) + self.ft_bias
        a = acc.clamp(0.0, 1.0).square()
        feats = torch.cat(a.chunk(2), dim=1)

        if self.cfg.l1 > 0:
            l1_eff, _, _ = self.quant_l1_weight()
            h1 = (feats @ l1_eff + self.l1_bias).clamp(0.0, 1.0).square()
            if self.cfg.out_buckets > 1:
                npieces = (stm_idx < self.cfg.num_inputs).sum(dim=1)
                div = 32 // self.cfg.out_buckets
                bkt = ((npieces - 2).clamp(0, 30) // div).clamp(0, self.cfg.out_buckets - 1)
                raw = (h1 * self.out_weight[bkt]).sum(dim=1) + self.out_bias[bkt]
            else:
                raw = h1 @ self.out_weight[0] + self.out_bias[0]
            cp = raw * self.cfg.out_scale_cp
        else:
            cp = (feats @ self.out_weight + self.out_bias) * self.cfg.out_scale_cp
        if self.base_half is not None:
            cp = cp + self._base_cp(stm_idx, ntm_idx)
        return cp

    @torch.no_grad()
    def sparsity(self) -> float:
        _, w_q, _ = self.quant_ft_weight()
        return float((w_q == 0).float().mean().item())

    @torch.no_grad()
    def export_quantized(self) -> dict[str, np.ndarray | int | float]:
        """Convert trained weights to exact integer representation matching `mini_eval.h`.

        Integer forward contract:
          acc_raw_stm[j] = sum_{f in stm} w_ft_q[f, j]          (int16)
          acc_raw_ntm[j] = sum_{f in ntm} w_ft_q[f, j]          (int16)
          a_stm[j] = clamp(b_ft_q[j] + round(acc_raw_stm[j] * s_q[j] / 2**s_shift), 0, 256)
          a_ntm[j] = clamp(b_ft_q[j] + round(acc_raw_ntm[j] * s_q[j] / 2**s_shift), 0, 256)
          acc_out  = b_out_q + sum_j (a_stm[j]^2 * w_out_q[j] + a_ntm[j]^2 * w_out_q[H+j])
          cp       = (acc_out * out_mul) >> OUT_SHIFT  (plus base_half_q sum if hybrid)
        """
        cfg = self.cfg
        if not all(torch.isfinite(p).all() for p in self.parameters()):
            raise ValueError("Cannot export non-finite weights")
        _, w_q_t, s_t = self.quant_ft_weight()
        if cfg.quant == "fp32":
            # Fallback to int8 export for fp32 checkpoints.
            s_t = (self.ft_weight.abs().amax(dim=0, keepdim=True) / 127.0).clamp(min=1e-4)
            w_q_t = (self.ft_weight / s_t).clamp(-127, 127).round()

        w_ft_q = w_q_t.cpu().numpy().astype(np.int8)  # (num_inputs, H)
        s_vec = s_t.cpu().numpy().reshape(-1)
        if s_vec.size == 1:
            s_vec = np.repeat(s_vec, cfg.hidden)
        # Small int8 scales lose several percent at a fixed 1/4096 resolution.
        s_shift = min(MAX_S_SHIFT, math.floor(math.log2(65535 / (QA * float(s_vec.max())))))
        if s_shift < 0:
            raise ValueError("Feature scale exceeds uint16 range")
        s_unit = QA << s_shift
        s_q = np.clip(np.round(s_vec * s_unit), 1, 65535).astype(np.uint16)
        b_ft_q = np.clip(np.round(self.ft_bias.cpu().numpy() * QA), -32767, 32767).astype(np.int16)

        # Output layer weights: keep int64 sums well below 2^63 while giving high precision.
        w_out_f = self.out_weight.cpu().numpy()
        units = cfg.out_scale_cp * (1 << OUT_SHIFT) / (QA * QA)
        out_mul = max(1, math.ceil(float(np.abs(w_out_f).max()) * units / 4096))
        w_out_scale = out_mul / units
        w_out_q = np.round(w_out_f / w_out_scale).astype(np.int16)

        if cfg.l1 > 0:
            _, l1_q_t, l1_s_t = self.quant_l1_weight()
            l1_w_q = l1_q_t.cpu().numpy().astype(np.int8)
            l1_s_f = float(l1_s_t.cpu().item())
            l1_s_q = max(1, min(65535, int(round(l1_s_f * (1 << 16)))))
            l1_b_f = self.l1_bias.cpu().numpy()
            l1_b_q = np.clip(np.round(l1_b_f * QA / l1_s_f), -1_000_000_000, 1_000_000_000).astype(np.int32)
            b_out_f = self.out_bias.cpu().numpy()
            out_b_q = np.round(b_out_f / w_out_scale * (QA * QA)).astype(np.int64)
            b_out_q = 0
            bound = int(np.abs(out_b_q).max()) + QA * QA * int(np.abs(w_out_q).sum(axis=1).max())
            if out_mul >= 2**31 or bound * out_mul >= 2**63:
                raise ValueError("Output layer exceeds fixed-point range")
        else:
            b_out_f = float(self.out_bias.cpu().item())
            b_out_q = round(b_out_f / w_out_scale * (QA * QA))
            bound = abs(b_out_q) + QA * QA * int(np.abs(w_out_q).sum())
            if out_mul >= 2**31 or bound * out_mul >= 2**63:
                raise ValueError("Output layer exceeds fixed-point range")

        blob: dict[str, np.ndarray | int | float] = {
            "hidden": int(cfg.hidden),
            "num_inputs": int(cfg.num_inputs),
            "half_input": int(cfg.half_input),
            "quant": cfg.quant,
            "qmax": int(max(1, cfg.qmax) if cfg.qmax else 127),
            "hybrid": int(cfg.hybrid),
            "l1": int(cfg.l1),
            "out_buckets": int(cfg.out_buckets),
            "QA": QA,
            "s_shift": s_shift,
            "out_shift": OUT_SHIFT,
            "out_mul": out_mul,
            "b_out_q": b_out_q,
            "w_ft_q": w_ft_q,
            "s_q": s_q,
            "b_ft_q": b_ft_q,
            "w_out_q": w_out_q,
        }
        if cfg.l1 > 0:
            blob["l1_w_q"] = l1_w_q
            blob["l1_b_q"] = l1_b_q
            blob["l1_s_q"] = l1_s_q
            blob["out_b_q"] = out_b_q.astype(np.int32)
        if self.base_half is not None:
            base_cp = np.round(self.base_half.cpu().numpy() * cfg.out_scale_cp)
            blob["base_half_q"] = np.clip(base_cp, -32767, 32767).astype(np.int16)
        return blob


def forward_quantized_np(
    blob: dict[str, np.ndarray | int | float],
    stm_idx: np.ndarray,
    ntm_idx: np.ndarray,
) -> np.ndarray:
    """Exact integer emulation matching `nnue/mini_eval.h` bit-for-bit."""
    h = int(blob["hidden"])
    w_ft = np.asarray(blob["w_ft_q"], dtype=np.int32)
    w_pad = np.vstack([w_ft, np.zeros((1, h), dtype=np.int32)])
    s_q = np.asarray(blob["s_q"], dtype=np.int32)[None, :]
    b_ft = np.asarray(blob["b_ft_q"], dtype=np.int32)[None, :]
    w_out = np.asarray(blob["w_out_q"], dtype=np.int64)
    b_out = np.int64(blob["b_out_q"])
    out_mul = np.int64(blob["out_mul"])
    qa = int(blob["QA"])
    s_shift = int(blob["s_shift"])
    out_shift = int(blob["out_shift"])
    half_s = 1 << (s_shift - 1) if s_shift > 0 else 0

    acc_stm = w_pad[stm_idx].sum(axis=1, dtype=np.int32)
    acc_ntm = w_pad[ntm_idx].sum(axis=1, dtype=np.int32)
    a_stm = np.clip(b_ft + ((acc_stm * s_q + half_s) >> s_shift), 0, qa).astype(np.int64)
    a_ntm = np.clip(b_ft + ((acc_ntm * s_q + half_s) >> s_shift), 0, qa).astype(np.int64)

    if int(blob.get("l1", 0)) > 0:
        l1 = int(blob["l1"])
        buckets = int(blob["out_buckets"])
        a1_s = np.minimum((a_stm * a_stm) >> np.int64(8), 255)
        a1_n = np.minimum((a_ntm * a_ntm) >> np.int64(8), 255)
        feats = np.concatenate([a1_s, a1_n], axis=1)  # (B, 2H) in [0, 256]
        l1_w = np.asarray(blob["l1_w_q"], dtype=np.int64)
        l1_b = np.asarray(blob["l1_b_q"], dtype=np.int64)[None, :]
        l1_s = np.int64(blob["l1_s_q"])
        sum1 = l1_b + feats @ l1_w  # (B, L1)
        h1 = np.clip((sum1 * l1_s + (1 << 15)) >> np.int64(16), 0, qa)
        h1_sq = h1 * h1
        w_out_2d = w_out.reshape(buckets, l1)
        out_b = np.asarray(blob["out_b_q"], dtype=np.int64)
        npieces = (stm_idx < int(blob["num_inputs"])).sum(axis=1)
        div = 32 // buckets
        bkt = np.clip((np.clip(npieces - 2, 0, 30) // div), 0, buckets - 1)
        acc_out = out_b[bkt] + (h1_sq * w_out_2d[bkt]).sum(axis=1, dtype=np.int64)
    else:
        acc_out = (
            b_out
            + ((a_stm * a_stm) * w_out[:h][None, :]).sum(axis=1, dtype=np.int64)
            + ((a_ntm * a_ntm) * w_out[h:][None, :]).sum(axis=1, dtype=np.int64)
        )
    # Match C++ signed arithmetic right shift via floor division on int64.
    cp = (acc_out * out_mul) >> np.int64(out_shift)

    if int(blob["hybrid"]):
        base_h = np.asarray(blob["base_half_q"], dtype=np.int64)
        tbl = np.concatenate([base_h, np.zeros_like(base_h), np.zeros(1, dtype=np.int64)])
        cp = cp + tbl[stm_idx].sum(axis=1, dtype=np.int64) - tbl[ntm_idx].sum(axis=1, dtype=np.int64)
    return cp.astype(np.int32)
