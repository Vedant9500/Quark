#!/usr/bin/env python3
"""Parse a QF01 full NNUE export and render weight heatmaps (PNG).

Matches nnue/full_rt.h (load_bytes) / nnue/export_full.py bit-for-bit.
Output PNGs can be dropped into any image viewer (e.g. Vea).
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

PIECES = ["P", "N", "B", "R", "Q", "K"]
ALPHA = 0.03


def unpack_flat_i4(data: bytes, count: int) -> np.ndarray:
    """Flat nibble packing (val + 8), low nibble first."""
    raw = np.frombuffer(data, dtype=np.uint8)
    vals = np.empty(raw.size * 2, dtype=np.int16)
    vals[0::2] = raw & 0x0F
    vals[1::2] = (raw >> 4) & 0x0F
    return (vals[:count] - 8).astype(np.int8)


def unpack_flat_delta(data: bytes, H: int, is_trit: bool) -> np.ndarray:
    """Decode flat delta (skipping pawn ranks 1 & 8). Shape (768, H) int8."""
    dst = np.zeros((768, H), dtype=np.int16)
    k = 0
    for j in range(H):
        for c in range(2):
            for q in range(6):
                r0, r1 = (1, 7) if q == 0 else (0, 8)
                bs = (c * 6 + q) * 64
                for r in range(r0, r1):
                    for fl in range(8):
                        i = bs + r * 8 + fl
                        if is_trit:
                            v = ((data[k >> 2] >> (2 * (k & 3))) & 3) - 1
                        else:
                            v = ((data[k >> 1] >> (4 * (k & 1))) & 15) - 8
                        dst[i, j] = v
                        k += 1
    return dst.astype(np.int8)


def decode_2d(data: bytes, H: int, is_i8: bool = False) -> np.ndarray:
    """Decode 2D-predicted int4/int8 residuals into (768, H) int8 weights."""
    dst = np.zeros((768, H), dtype=np.int16)
    k = 0
    for j in range(H):
        for c in range(2):
            for q in range(6):
                r0, r1 = (1, 7) if q == 0 else (0, 8)
                bs = (c * 6 + q) * 64
                for r in range(r0, r1):
                    for fl in range(8):
                        i = bs + r * 8 + fl
                        if r == r0 and fl == 0:
                            pr = 0
                        elif r == r0:
                            pr = int(dst[i - 1, j])
                        elif fl == 0:
                            pr = int(dst[i - 8, j])
                        else:
                            pr = (int(dst[i - 8, j]) + int(dst[i - 1, j])) >> 1
                        if is_i8:
                            v = (pr + data[k]) & 255
                            if v >= 128:
                                v -= 256
                        else:
                            res = (data[k >> 1] >> (4 * (k & 1))) & 15
                            v = ((pr + res + 8) & 15) - 8
                        dst[i, j] = v
                        k += 1
    return dst.astype(np.int8)


def load_qf01(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < 32 or data[:4] != b"QF01":
        raise SystemExit(f"{path}: not a QF01 full network")
    (
        magic, H, K, T, L1, L2, B, flags,
        QA, S_SHIFT, OUT_SHIFT, out_mul, l1_s_q, _z1, _z2,
    ) = struct.unpack("<4sHBBBBBBHBBiHHQ", data[:32])

    pw = bool(flags & 1)
    dlt_2d = bool(flags & 2)
    dlt_trit = bool(flags & 4)
    ft_i8 = bool(flags & 8)
    ext_div = 1 << ((flags >> 4) & 3)
    l1_in = H if pw else 2 * H
    l_out = L2 if L2 > 0 else L1

    o = 32

    def take(n: int) -> bytes:
        nonlocal o
        if o + n > len(data):
            raise SystemExit(f"truncated at offset {o} (+{n}) of {len(data)}")
        out = data[o:o + n]
        o += n
        return out

    s_q = np.frombuffer(take(H * 2), dtype="<u2").copy()
    b_ft_q = np.frombuffer(take(H * 2), dtype="<i2").copy()
    w_out_q = np.frombuffer(take(B * l_out * 2), dtype="<i2").copy().reshape(B, l_out)
    out_b_q = np.frombuffer(take(B * 4), dtype="<i4").copy()
    l1_b_q = np.frombuffer(take(L1 * 4), dtype="<i4").copy()
    l1_w_q = unpack_flat_i4(take((l1_in * L1 + 1) // 2), l1_in * L1).reshape(l1_in, L1)
    l2_s_q = l2_b_q = l2_w_q = None
    if L2 > 0:
        l2_s_q = np.frombuffer(take(B * 2), dtype="<u2").copy()
        l2_b_q = np.frombuffer(take(B * L2 * 4), dtype="<i4").copy().reshape(B, L2)
        l2_w_q = unpack_flat_i4(take((B * L1 * L2 + 1) // 2), B * L1 * L2).reshape(B, L1, L2)

    ft_bytes = H * 736 if ft_i8 else H * 736 // 2
    ft_base = decode_2d(take(ft_bytes), H, is_i8=ft_i8)

    deltas = []
    W = [ft_base.astype(np.int16)]
    if K > 1:
        d_bytes = H * 736 // 4 if dlt_trit else H * 736 // 2
        for _ in range(K):
            raw = take(d_bytes)
            if dlt_trit:
                d = unpack_flat_delta(raw, H, is_trit=True)
            elif dlt_2d:
                d = decode_2d(raw, H, is_i8=False)
            else:
                d = unpack_flat_delta(raw, H, is_trit=False)
            deltas.append(d)
            W.append(d.astype(np.int16))
    if K > 1:
        deltas = np.stack(deltas)  # (K, 768, H)
        baked = np.stack([
            np.clip(ft_base.astype(np.int16) + deltas[kb], -127, 127).astype(np.int8)
            for kb in range(K)
        ])
    else:
        deltas = None
        baked = ft_base[None, :, :]

    ext_q = None
    if T > 0:
        ext_q = unpack_flat_i4(take(T * H // 2), T * H).reshape(T, H)

    if o != len(data):
        raise SystemExit(f"trailing bytes: parsed {o}, file {len(data)}")

    return {
        "path": path, "raw_len": len(data), "magic": magic,
        "H": H, "K": K, "T": T, "L1": L1, "L2": L2, "B": B, "flags": flags,
        "pw": pw, "dlt_2d": dlt_2d, "dlt_trit": dlt_trit, "ft_i8": ft_i8,
        "ext_div": ext_div, "QA": QA, "S_SHIFT": S_SHIFT, "OUT_SHIFT": OUT_SHIFT,
        "out_mul": out_mul, "l1_s_q": l1_s_q, "l1_in": l1_in, "l_out": l_out,
        "s_q": s_q, "b_ft_q": b_ft_q, "w_out_q": w_out_q, "out_b_q": out_b_q,
        "l1_b_q": l1_b_q, "l1_w_q": l1_w_q, "l2_s_q": l2_s_q, "l2_b_q": l2_b_q,
        "l2_w_q": l2_w_q, "ft_base": ft_base, "deltas": deltas, "baked": baked,
        "ext_q": ext_q,
    }


def sym_lim(a: np.ndarray, pct: float = 99.8) -> float:
    a = np.asarray(a)
    m = np.abs(a)
    if m.size == 0:
        return 1.0
    lim = float(np.percentile(m, pct))
    return max(lim, float(m.min()) if lim == 0 else lim, 1e-9)


def annotate_ft_rows(ax, H: int, L1: int | None = None):
    ax.set_yticks([i * 64 + 31.5 for i in range(12)])
    ax.set_yticklabels([f"own {p}" for p in PIECES] + [f"enemy {p}" for p in PIECES], fontsize=7)
    for i in range(1, 12):
        ax.axhline(i * 64 - 0.5, color="black", lw=0.35, alpha=0.5)
    ax.set_ylabel("piece-square feature")
    ax.set_xlabel("hidden neuron")


def render(d: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    H, K, T, L1, L2, B = d["H"], d["K"], d["T"], d["L1"], d["L2"], d["B"]
    written: list[Path] = []

    def save(fig, name):
        p = out_dir / name
        fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        written.append(p)
        return p

    # Storage is quantized integers; multiplying by the recorded per-column
    # scales recovers the actual weights the network evaluates with.
    ft_scale = d["s_q"].astype(np.float64) / (d["QA"] * (1 << d["S_SHIFT"]))
    base_eff = d["ft_base"].astype(np.float64) * ft_scale[None, :]
    deltas_eff = (d["deltas"].astype(np.float64) * ft_scale[None, None, :]
                  if d["deltas"] is not None else None)
    ext_eff = (d["ext_q"].astype(np.float64) * (ft_scale / d["ext_div"])[None, :]
               if d["ext_q"] is not None else None)
    l1_eff = d["l1_w_q"].astype(np.float64) * (d["l1_s_q"] / 65536.0)
    l2_eff = (d["l2_w_q"].astype(np.float64) * (d["l2_s_q"].astype(np.float64) / 65536.0)[:, None, None]
              if d["l2_w_q"] is not None else None)
    w_out_scale = d["out_mul"] / (400.0 * (1 << d["OUT_SHIFT"]) / (d["QA"] * d["QA"]))
    out_eff = d["w_out_q"].astype(np.float64) * w_out_scale

    # 00: overview contact sheet
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.0, 1.0, 1.0], hspace=0.35, wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    lim = sym_lim(base_eff)
    im = ax.imshow(base_eff, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    annotate_ft_rows(ax, H)
    ax.set_title(f"FT base effective W (features × {H} hidden)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    ax = fig.add_subplot(gs[0, 1])
    if deltas_eff is not None:
        dd = deltas_eff[1] if K > 1 else deltas_eff[0]
        limd = sym_lim(dd)
        im = ax.imshow(dd, aspect="auto", cmap="RdBu_r", vmin=-limd, vmax=limd, interpolation="nearest")
        ax.set_title(f"FT delta kb1 effective (own+enemy × {H})", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "no king bucket delta (K=1)", ha="center", va="center")
    annotate_ft_rows(ax, H)

    ax = fig.add_subplot(gs[1, 0])
    if ext_eff is not None:
        lim = sym_lim(ext_eff)
        im = ax.imshow(ext_eff, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                       interpolation="nearest")
        ax.set_title(f"Threat effective weights ({T} × {H})", fontsize=10)
        ax.set_ylabel("threat feature")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    else:
        ax.axis("off")

    ax = fig.add_subplot(gs[1, 1])
    lim = sym_lim(l1_eff)
    im = ax.imshow(l1_eff.T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                   interpolation="nearest")
    ax.set_title(f"L1 effective weights ({L1} outputs × {d['l1_in']} hidden)", fontsize=10)
    ax.set_xlabel("hidden input")
    ax.set_ylabel("L1 neuron")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    ax = fig.add_subplot(gs[2, 0])
    if L2 > 0 and l2_eff is not None:
        lim = sym_lim(l2_eff)
        im = ax.imshow(l2_eff[0], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                       interpolation="nearest")
        ax.set_title(f"L2 bucket 0 effective ({L1} × {L2})", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    else:
        ax.axis("off")

    ax = fig.add_subplot(gs[2, 1])
    lim = sym_lim(d["w_out_q"])
    im = ax.imshow(d["w_out_q"], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                   interpolation="nearest")
    ax.set_title(f"Output layer ({B} buckets × {d['l_out']})", fontsize=10)
    ax.set_xlabel("L2 neuron")
    ax.set_ylabel("output bucket")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    fig.suptitle(
        f"QF01 full NNUE — {d['path'].name}  |  H={H} K={K} T={T} L1={L1} L2={L2} B={B} "
        f"PW={int(d['pw'])} ext_div={d['ext_div']}  |  {d['raw_len']:,} bytes",
        fontsize=12, y=0.995,
    )
    save(fig, "00_overview.png")

    # 01: FT base full-size heatmaps (effective + raw quantized storage)
    for eff, fname, label in [
        (base_eff, "01_ft_base_effective.png", "effective weight"),
        (d["ft_base"], "01_ft_base_quantized.png", "stored int4 weight"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 14))
        lim = sym_lim(eff)
        im = ax.imshow(eff, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                       interpolation="nearest")
        annotate_ft_rows(ax, H)
        if d["pw"]:
            ax.axvline(H / 2 - 0.5, color="black", lw=0.7, ls="--", alpha=0.7)
            ax.text(H * 0.25, -12, "pairwise half 0", ha="center", fontsize=8)
            ax.text(H * 0.75, -12, "pairwise half 1", ha="center", fontsize=8)
        ax.set_title(f"Feature transformer base {label} (768 × {H}), "
                     f"max|W|={np.abs(eff).max():.4g}")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        save(fig, fname)

    # 02: per-bucket effective deltas
    if deltas_eff is not None:
        for kb in range(K):
            dd = deltas_eff[kb]
            fig, ax = plt.subplots(figsize=(10, 14))
            lim = sym_lim(dd)
            im = ax.imshow(dd, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                           interpolation="nearest")
            annotate_ft_rows(ax, H)
            ax.set_title(f"Feature transformer delta kb{kb} (768 × {H}), "
                         f"max|Δ|={np.abs(dd).max():.4g}")
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
            save(fig, f"02_ft_delta_kb{kb}.png")

    # 03: threat weights
    if ext_eff is not None:
        fig, ax = plt.subplots(figsize=(11, 4.8))
        lim = sym_lim(ext_eff)
        im = ax.imshow(ext_eff, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                       interpolation="nearest")
        ax.set_yticks(range(0, T, 8))
        ax.set_yticklabels([f"ctx {i}" for i in range(0, T, 8)], fontsize=7)
        for i in range(8, T, 8):
            ax.axhline(i - 0.5, color="black", lw=0.4, alpha=0.5)
        ax.set_title(f"Threat effective weights ({T} = 4 contexts × 8 flags × {H} hidden)")
        ax.set_xlabel("hidden neuron")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        save(fig, "03_threats.png")

    # 04: L1 weights
    fig, ax = plt.subplots(figsize=(11, 4.8))
    lim = sym_lim(l1_eff)
    im = ax.imshow(l1_eff.T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                   interpolation="nearest")
    ax.set_title(f"L1 effective weights ({L1} outputs × {d['l1_in']} hidden), "
                 f"l1_s_q={d['l1_s_q']}")
    ax.set_xlabel("hidden input")
    ax.set_ylabel("L1 output neuron")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    save(fig, "04_l1.png")

    # 05: L2 weights (all buckets)
    if L2 > 0 and l2_eff is not None:
        lim = sym_lim(l2_eff)
        cols = 4
        rows = (B + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(10, 2.3 * rows), squeeze=False)
        for i, ax in enumerate(axes.flat):
            if i < B:
                im = ax.imshow(l2_eff[i], aspect="auto", cmap="RdBu_r",
                               vmin=-lim, vmax=lim, interpolation="nearest")
                ax.set_title(f"bucket {i}", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.axis("off")
        fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02,
                     label=f"effective weight (±{lim:.3g})")
        fig.suptitle(f"L2 effective weights: {B} buckets × {L1} × {L2}", y=0.995)
        save(fig, "05_l2.png")

    # 06: output layer with values
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7),
                                   gridspec_kw={"height_ratios": [2.2, 1.0]}, constrained_layout=True)
    lim = sym_lim(d["w_out_q"], 100.0)
    im = ax1.imshow(d["w_out_q"], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax1.set_title(f"Output weights ({B} buckets × {d['l_out']}), int16; out_mul={d['out_mul']} "
                  f"(scale {w_out_scale:.4g})")
    ax1.set_xlabel("L_OUT neuron")
    ax1.set_ylabel("output bucket")
    if B * d["l_out"] <= 1024:
        for i in range(B):
            for j in range(d["l_out"]):
                ax1.text(j, i, str(int(d["w_out_q"][i, j])), ha="center", va="center",
                         fontsize=5, color="black")
    fig.colorbar(im, ax=ax1, fraction=0.025, pad=0.02)

    ax2.bar(np.arange(B), d["out_b_q"], color="#4477aa")
    ax2.axhline(0, color="black", lw=0.5)
    ax2.set_xticks(range(B))
    ax2.set_title("Output bias per bucket (int32)")
    ax2.set_xlabel("output bucket")
    save(fig, "06_output.png")

    # 07: quantization scales / biases
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(d["s_q"], lw=0.8, color="#aa3377")
    ax.set_title(f"FT column scale s_q ({H}) — int16-ish step / 2^{d['S_SHIFT']}")
    ax.set_xlabel("hidden neuron")
    ax.grid(alpha=ALPHA)

    ax = axes[0, 1]
    ax.plot(d["b_ft_q"], lw=0.8, color="#117755")
    ax.set_title(f"FT bias b_ft_q ({H})")
    ax.set_xlabel("hidden neuron")
    ax.grid(alpha=ALPHA)

    ax = axes[1, 0]
    ax.bar(np.arange(L1), d["l1_b_q"], color="#4477aa")
    ax.set_title(f"L1 bias ({L1}) — l1_s_q={d['l1_s_q']}")
    ax.set_xlabel("L1 neuron")
    ax.grid(alpha=ALPHA)

    ax = axes[1, 1]
    if d["l2_b_q"] is not None:
        lim = sym_lim(d["l2_b_q"], 100.0)
        im = ax.imshow(d["l2_b_q"], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(f"L2 bias ({B} × {L2})")
        ax.set_xlabel("L2 neuron")
        ax.set_ylabel("bucket")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    else:
        ax.axis("off")
    save(fig, "07_scales_biases.png")

    # 08: stats text
    lines = [
        f"file: {d['path']} ({d['raw_len']:,} bytes)",
        f"header: H={H} K={K} T={T} L1={L1} L2={L2} B={B} flags=0x{d['flags']:02x} "
        f"pw={d['pw']} delta_2d={d['dlt_2d']} delta_trit={d['dlt_trit']} ft_i8={d['ft_i8']} "
        f"ext_div={d['ext_div']} QA={d['QA']} S_SHIFT={d['S_SHIFT']} "
        f"OUT_SHIFT={d['OUT_SHIFT']} out_mul={d['out_mul']} l1_s_q={d['l1_s_q']}",
        "",
        f"{'tensor':<16} {'shape':<18} {'min':>10} {'max':>10} {'mean':>10} {'std':>10} {'%≠0':>8}",
    ]

    def stat(name, arr):
        a = np.asarray(arr).astype(np.float64)
        nz = 100.0 * np.count_nonzero(a) / a.size if a.size else 0.0
        lines.append(
            f"{name:<16} {str(tuple(np.asarray(arr).shape)):<18} "
            f"{a.min():10.3f} {a.max():10.3f} {a.mean():10.3f} {a.std():10.3f} {nz:7.1f}%"
        )

    stat("ft_base_q", d["ft_base"])
    stat("ft_base_eff", base_eff)
    if d["deltas"] is not None:
        for kb in range(K):
            stat(f"ft_delta{kb}_q", d["deltas"][kb])
            stat(f"ft_delta{kb}_eff", deltas_eff[kb])
    if d["ext_q"] is not None:
        stat("threats_q", d["ext_q"])
        stat("threats_eff", ext_eff)
    stat("l1_w_q", d["l1_w_q"])
    stat("l1_w_eff", l1_eff)
    if d["l2_w_q"] is not None:
        stat("l2_w_q", d["l2_w_q"])
        stat("l2_w_eff", l2_eff)
        stat("l2_b", d["l2_b_q"])
    stat("out_w_q", d["w_out_q"])
    stat("out_w_eff", out_eff)
    stat("out_b", d["out_b_q"])
    stat("s_q", d["s_q"])
    stat("b_ft_q", d["b_ft_q"])
    stat("l1_b", d["l1_b_q"])
    (out_dir / "stats.txt").write_text("\n".join(lines) + "\n")
    written.append(out_dir / "stats.txt")

    notes = out_dir / "README.txt"
    notes.write_text(
        "QF01 weight visualization\n"
        "=========================\n\n"
        "Generated by Quark/nnue/visualize_full.py from the raw QF01 payload.\n"
        "The heatmaps show effective weights (stored integer * recorded scale);\n"
        "quantized storage is in 01_ft_base_quantized.png and stats.txt.\n\n"
        "Files:\n"
        "  00_overview.png          all layers on one contact sheet\n"
        "  01_ft_base_effective.png feature transformer base, actual weights\n"
        "  01_ft_base_quantized.png stored int4 values (-7..7)\n"
        "  02_ft_delta_kb*.png      king-bucket delta weights\n"
        "  03_threats.png           threat feature weights (4 contexts x 8 flags)\n"
        "  04_l1.png                L1 weights (32 outputs x 384 hidden)\n"
        "  05_l2.png                L2 weights for all 16 output buckets\n"
        "  06_output.png            output weights + biases per bucket\n"
        "  07_scales_biases.png     quantization scales and feature/L1 biases\n"
        "  stats.txt                header fields + per-tensor stats\n\n"
        "Open in Vea:  vea " + str(out_dir) + "\n"
    )
    written.append(notes)
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", nargs="?", type=Path,
                    default=Path("/mnt/games/quark-full/export_test/full_net.raw"))
    ap.add_argument("-o", "--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or (args.raw.parent / "weights_viz")
    d = load_qf01(args.raw)
    files = render(d, out)
    print(f"Parsed {args.raw}: {d['raw_len']:,} bytes, "
          f"H={d['H']} K={d['K']} T={d['T']} L1={d['L1']} L2={d['L2']} B={d['B']}")
    print("Wrote:")
    for p in files:
        print(f"  {p}")
    print(f"\nOpen the folder in Vea:\n  vea {out}")


if __name__ == "__main__":
    main()
