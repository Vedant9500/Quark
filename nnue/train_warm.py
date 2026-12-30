#!/usr/bin/env python3
"""Warm-start GPU QAT trainer starting from exact nnue/mini/mini_net.bin.

Preserves the 610M-row backbone, freezes per-neuron step sizes s_q / l1_s_q
(eliminating STE absmax jitter), and supports:
  - Exact Net2Net widening (--hidden 96 -> 128 or 160, loss identical at step 0)
  - Optional threat scale expansion (--ext-div 2, exact loss identical at step 0)
  - Clean raw TV/L1 regularization to stay inside Quark Mini's 32 KiB limit
  - Fast direct export to mini_net.bin + mini_meta.h
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import export_gpu as eg
import train_gpu as tg


def load_mininet(path: Path) -> dict:
    raw = eg.subprocess.check_output(["xz", "-dc", str(path)])
    h, inputs, enc, flags, qa, shift, out_shift, res = struct.unpack_from("<HHBBHBBH", raw)
    l1 = res & 255
    bkts = res >> 8
    om = struct.unpack_from("<i", raw, 12)[0]
    off = 24
    s_q = np.frombuffer(raw, "<u2", h, off).copy(); off += 2 * h
    b_ft = np.frombuffer(raw, "<i2", h, off).copy(); off += 2 * h
    w_out = np.frombuffer(raw, "<i2", bkts * l1, off).reshape(bkts, l1).copy(); off += 2 * bkts * l1
    out_b = np.frombuffer(raw, "<i4", bkts, off).copy(); off += 4 * bkts
    l1_s = struct.unpack_from("<H", raw, off)[0]; off += 2
    l1_b = np.frombuffer(raw, "<i4", l1, off).copy(); off += 4 * l1
    l1_raw = np.frombuffer(raw, np.uint8, h * l1, off); off += h * l1
    l1_w = np.empty(2 * h * l1, np.int8)
    l1_w[0::2] = (l1_raw & 15).astype(np.int8) - 8
    l1_w[1::2] = (l1_raw >> 4).astype(np.int8) - 8
    l1_w = l1_w.reshape(2 * h, l1)
    t_rows = 48 if (flags & 64) else 32
    t_bytes = (t_rows * h) // 2
    ft = np.zeros((768, h), np.int8)
    src = np.frombuffer(raw[off : len(raw) - t_bytes], np.uint8)
    k = 0
    for j in range(h):
        for c in range(2):
            for p in range(6):
                r0, r1 = (1, 7) if p == 0 else (0, 8)
                for r in range(r0, r1):
                    for f in range(8):
                        idx = (c * 6 + p) * 64 + r * 8 + f
                        if r == r0 and f == 0:
                            pr = 0
                        elif r == r0:
                            pr = int(ft[idx - 1, j])
                        elif f == 0:
                            pr = int(ft[idx - 8, j])
                        else:
                            pr = (int(ft[idx - 8, j]) + int(ft[idx - 1, j])) >> 1
                        nib = (int(src[k >> 1]) >> (4 * (k & 1))) & 15
                        k += 1
                        ft[idx, j] = ((pr + nib + 8) & 15) - 8
    t_raw = np.frombuffer(raw[len(raw) - t_bytes :], np.uint8)
    ext = np.empty(t_rows * h, np.int8)
    ext[0::2] = (t_raw & 15).astype(np.int8) - 8
    ext[1::2] = (t_raw >> 4).astype(np.int8) - 8
    ext = ext.reshape(t_rows, h)
    return dict(h=h, l1=l1, bkts=bkts, om=om, s_q=s_q, b_ft=b_ft, w_out=w_out,
                out_b=out_b, l1_s=l1_s, l1_b=l1_b, l1_w=l1_w, ft=ft, ext=ext,
                ext_div=1 if (flags & 16) else (2 if (flags & 32) else 4), t_rows=t_rows)


def ste_rc(x: torch.Tensor, qmax: int = 7) -> torch.Tensor:
    xc = x.clamp(-qmax, qmax)
    return xc + (xc.round() - xc).detach()


def load_part_ext16(part_path: Path, ext16_dir: Path | None):
    raw = np.fromfile(part_path, dtype="<u2").reshape(-1, 35)
    ext_p = Path(str(part_path) + ".ext")
    if ext_p.exists():
        ext2 = np.fromfile(ext_p, dtype="<u2").astype(np.uint64)
    else:
        ext2 = (np.fromfile(str(part_path) + ".ext4", dtype="<u4") & 0xFFFF).astype(np.uint64)
    assert len(raw) == len(ext2), f"ext mismatch: {part_path}"
    cp = raw[:, 0].view("<i2").copy()
    n = raw[:, 1].astype(np.uint8)
    feat16 = raw[:, 2].astype(np.uint64)
    sq = raw[:, 3:].copy()
    f48 = feat16 | (ext2 << np.uint64(16))
    if ext16_dir is not None:
        e16_path = ext16_dir / (part_path.stem + ".e16")
        e16 = np.fromfile(e16_path, dtype="<u2")
        assert len(e16) == len(raw), f"e16 mismatch: {e16_path}"
        f48 |= e16.astype(np.uint64) << np.uint64(32)
    return cp, n, sq, f48


class WarmNNUE(nn.Module):
    def __init__(self, base: dict, new_h: int, ext_div: int = 4, num_threats: int = 32, new_bkts: int = 0, scale_cp: float = 400.0):
        super().__init__()
        h0 = base["h"]
        t0 = base.get("t_rows", 32)
        b0 = base["bkts"]
        bkts = new_bkts if new_bkts else b0
        assert new_h >= h0 and new_h % 32 == 0
        assert num_threats >= t0 and num_threats in (32, 48)
        assert bkts in (b0, b0 * 2) and bkts <= 16
        self.h = new_h
        self.h0 = h0
        self.l1 = base["l1"]
        self.bkts = bkts
        self.ext_div = ext_div
        self.num_threats = num_threats
        self.scale_cp = scale_cp

        s_unit = 256.0 * 1024.0
        s0 = base["s_q"].astype(np.float32) / s_unit
        l1_s = float(base["l1_s"]) / 65536.0
        w_out_scale = float(base["om"]) / (scale_cp * (1 << 32) / (256.0 * 256.0))

        # Build float arrays matching base EXACTLY in [0:h0]
        ft_f = np.zeros((768, new_h), np.float32)
        ft_f[:, :h0] = base["ft"].astype(np.float32) * s0[None, :]
        base_ed = float(base.get("ext_div", 4))
        ext_f = np.zeros((num_threats, new_h), np.float32)
        ext_f[:t0, :h0] = base["ext"].astype(np.float32) * (s0[None, :] / base_ed)
        bf_f = np.zeros(new_h, np.float32)
        bf_f[:h0] = base["b_ft"].astype(np.float32) / 256.0
        s_vec = np.empty(new_h, np.float32)
        s_vec[:h0] = s0
        if new_h > h0:
            # Initialize new neurons cleanly to zero (not noise) so they stay
            # highly compressible and only allocate capacity where loss drops.
            med_s = float(np.median(s0))
            s_vec[h0:] = med_s
            ft_f[:, h0:] = 0.0
            ext_f[:, h0:] = 0.0
            bf_f[h0:] = 0.0

        l1w_f = np.zeros((2 * new_h, self.l1), np.float32)
        old_l1 = base["l1_w"].astype(np.float32) * l1_s
        l1w_f[:h0, :] = old_l1[:h0, :]
        l1w_f[new_h : new_h + h0, :] = old_l1[h0 : 2 * h0, :]
        if new_h > h0:
            rng2 = np.random.default_rng(123)
            l1w_f[h0:new_h, :] = rng2.normal(0.0, l1_s * 0.60, size=(new_h - h0, self.l1)).astype(np.float32)
            l1w_f[new_h + h0 :, :] = rng2.normal(0.0, l1_s * 0.60, size=(new_h - h0, self.l1)).astype(np.float32)

        l1b_f = base["l1_b"].astype(np.float32) * l1_s / 256.0
        wo_f = base["w_out"].astype(np.float32) * w_out_scale
        ob_f = base["out_b"].astype(np.float32) * w_out_scale / (256.0 * 256.0)
        if bkts == b0 * 2:
            wo_f = np.repeat(wo_f, 2, axis=0)
            ob_f = np.repeat(ob_f, 2, axis=0)

        self.ft_weight = nn.Parameter(torch.from_numpy(ft_f))
        self.ft_bias = nn.Parameter(torch.from_numpy(bf_f))
        self.ext_weight = nn.Parameter(torch.from_numpy(ext_f))
        self.l1_weight = nn.Parameter(torch.from_numpy(l1w_f))
        self.l1_bias = nn.Parameter(torch.from_numpy(l1b_f))
        self.out_weight = nn.Parameter(torch.from_numpy(wo_f))
        self.out_bias = nn.Parameter(torch.from_numpy(ob_f))
        # FROZEN per-neuron scales — zero STE absmax jitter!
        self.register_buffer("s_ft", torch.from_numpy(s_vec))
        self.register_buffer("s_ext", torch.from_numpy(s_vec / float(ext_div)))
        self.register_buffer("s_l1", torch.tensor(l1_s, dtype=torch.float32))

    def quant_all(self):
        sf = self.s_ft[None, :]
        se = self.s_ext[None, :]
        ft_eff = ste_rc(self.ft_weight / sf, 7) * sf
        ext_eff = ste_rc(self.ext_weight / se, 7) * se
        l1_eff = ste_rc(self.l1_weight / self.s_l1, 7) * self.s_l1
        return ft_eff, ext_eff, l1_eff

    def forward(self, w_idx, b_idx, ob, tw, tb):
        ft_eff, ext_eff, l1_eff = self.quant_all()
        B = w_idx.shape[0]
        w_pad = torch.cat([ft_eff, ft_eff.new_zeros((1, self.h))], dim=0)
        acc = F.embedding_bag(
            torch.cat((w_idx, b_idx), dim=0), w_pad, mode="sum", padding_idx=768
        ) + self.ft_bias
        aw = (acc[:B] + tw @ ext_eff).clamp(0.0, 1.0).square()
        ab = (acc[B:] + tb @ ext_eff).clamp(0.0, 1.0).square()
        feats = torch.cat([aw, ab], dim=1)
        h1 = (feats @ l1_eff + self.l1_bias).clamp(0.0, 1.0).square()
        return (h1 * self.out_weight[ob]).sum(dim=1) + self.out_bias[ob]

    def reg_loss(self, tv_reg: float, l1_reg: float, l1w_reg: float = 0.0, ext_reg: float = 0.0):
        loss = self.ft_weight.new_zeros(())
        if l1_reg > 0:
            loss = loss + l1_reg * self.ft_weight.abs().mean()
        if tv_reg > 0:
            w = self.ft_weight.view(2, 6, 8, 8, self.h)
            loss = loss + tv_reg * (
                (w[:, :, 1:, :, :] - w[:, :, :-1, :, :]).abs().mean()
                + (w[:, :, :, 1:, :] - w[:, :, :, :-1, :]).abs().mean()
            )
        if l1w_reg > 0:
            loss = loss + l1w_reg * self.l1_weight.abs().mean()
        if ext_reg > 0:
            loss = loss + ext_reg * self.ext_weight.abs().mean()
        return loss


@torch.no_grad()
def eval_val(model: WarmNNUE, data, flip_t, kb_t, device, bs=16384):
    model.eval()
    cp, n, sq, f48 = data
    M = len(cp)
    mse = mae = cnt = 0.0
    for i in range(0, M, bs):
        j = min(M, i + bs)
        cp_t = torch.from_numpy(cp[i:j]).to(device).float()
        n_t = torch.from_numpy(n[i:j]).to(device)
        sq_t = torch.from_numpy(sq[i:j]).to(device)
        f48_t = torch.from_numpy(f48[i:j].view(np.int64)).to(device)
        wi, bi, _, _, ob, tw, tb = tg.build_features_gpu(n_t, sq_t, f48_t, flip_t, kb_t, model.num_threats, device)
        if model.bkts != 8:
            ob = ((n_t.long() - 2) // (32 // model.bkts)).clamp(0, model.bkts - 1)
        pred = model(wi, bi, ob, tw, tb)
        z = torch.sigmoid(pred)
        g = torch.sigmoid(cp_t / model.scale_cp)
        mse += float(((z - g) ** 2).sum())
        m = cp_t.abs() < 450
        if m.any():
            mae += float((pred[m] * model.scale_cp - cp_t[m]).abs().sum())
            cnt += float(m.sum())
    model.train()
    return mse / M, mae / max(1.0, cnt)


def export_warm(model: WarmNNUE, out_dir: Path, verify_data=None):
    h = model.h; l1 = model.l1; bkts = model.bkts; ed = model.ext_div; scale_cp = model.scale_cp
    s_unit = 256 * 1024
    s_q = np.clip(np.rint(model.s_ft.cpu().numpy() * s_unit), 1, 65535).astype(np.uint16)
    s_eff = s_q.astype(np.float64) / s_unit
    ft_q = np.clip(np.rint(model.ft_weight.detach().cpu().numpy() / s_eff[None, :]), -7, 7).astype(np.int8)
    ext_q = np.clip(np.rint(model.ext_weight.detach().cpu().numpy() / (s_eff[None, :] / ed)), -7, 7).astype(np.int8)
    b_ft_q = np.clip(np.rint(model.ft_bias.detach().cpu().numpy() * 256.0), -32767, 32767).astype(np.int16)

    l1_s_q = max(1, min(65535, int(round(float(model.s_l1.cpu().item()) * 65536.0))))
    l1_s_eff = l1_s_q / 65536.0
    l1_w_q = np.clip(np.rint(model.l1_weight.detach().cpu().numpy() / l1_s_eff), -7, 7).astype(np.int8)
    l1_b_q = np.clip(np.rint(model.l1_bias.detach().cpu().numpy() * 256.0 / l1_s_eff), -1_000_000_000, 1_000_000_000).astype(np.int32)

    out_w = model.out_weight.detach().cpu().numpy()
    out_b = model.out_bias.detach().cpu().numpy()
    units = scale_cp * (1 << 32) / (256 * 256)
    out_mul = max(1, math.ceil(float(np.abs(out_w).max()) * units / 4096))
    w_out_scale = out_mul / units
    w_out_q = np.rint(out_w / w_out_scale).astype(np.int16)
    out_b_q = np.rint(out_b / w_out_scale * (256 * 256)).astype(np.int32)

    # Lossless permutation: sort hidden neurons by s_q, L1 outputs by |l1_w| sum
    ho = np.argsort(s_q, kind="stable")
    lo = np.argsort(np.abs(l1_w_q).sum(0), kind="stable")
    s_q = s_q[ho]; b_ft_q = b_ft_q[ho]; ft_q = ft_q[:, ho]; ext_q = ext_q[:, ho]
    l1_w_q = np.concatenate([l1_w_q[:h][ho], l1_w_q[h:][ho]], 0)[:, lo]
    l1_b_q = l1_b_q[lo]; w_out_q = w_out_q[:, lo]

    flags = 12 | (16 if ed == 1 else (32 if ed == 2 else 0)) | (64 if model.num_threats == 48 else 0)
    hdr = struct.pack("<HHBBHBBHiq", h, 768, 8, flags, 256, 10, 32, l1 | (bkts << 8), out_mul, 0)
    raw = bytearray(hdr)
    raw += s_q.astype("<u2").tobytes()
    raw += b_ft_q.astype("<i2").tobytes()
    raw += w_out_q.astype("<i2").tobytes()
    raw += out_b_q.astype("<i4").tobytes()
    raw += struct.pack("<H", l1_s_q)
    raw += l1_b_q.astype("<i4").tobytes()
    raw += tg.pack_i4_flat(l1_w_q)
    raw += tg.pack_i4_2d_col(ft_q)
    raw += tg.pack_i4_flat(ext_q)
    net_xz, best_p = eg.xz_compress(bytes(raw))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mini_net.bin").write_bytes(net_xz)
    meta = [
        "// Auto-generated by nnue/train_warm.py — do not edit by hand.",
        "#pragma once",
        f"#define NNUE_HIDDEN {h}",
        "#define NNUE_INPUTS 768",
        "#define NNUE_HALF_INPUT 0",
        "#define NNUE_HYBRID 0",
        f"#define NNUE_L1 {l1}",
        f"#define NNUE_BUCKETS {bkts}",
        "#define NNUE_ENC 8",
        "#define NNUE_QA 256",
        "#define NNUE_S_SHIFT 10",
        "#define NNUE_OUT_SHIFT 32",
        f"#define NNUE_NET_RAW_BYTES {len(raw)}",
        f"#define NNUE_NET_XZ_BYTES {len(net_xz)}",
        "#define NNUE_THREATS 1",
    ]
    if ed != 4:
        meta.append(f"#define NNUE_EXT_DIV {ed}")
    if model.num_threats != 32:
        meta.append(f"#define NNUE_THREAT_ROWS {model.num_threats}")
    (out_dir / "mini_meta.h").write_text("\n".join(meta) + "\n")
    print(f"EXPORTED {out_dir}/mini_net.bin: raw={len(raw)} B xz={len(net_xz)} B ({best_p}) H={h} T={model.num_threats} ed={ed} ft_z={(ft_q==0).mean():.2f} ext_z={(ext_q==0).mean():.2f}", flush=True)
    return len(net_xz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("nnue/mini/mini_net.bin"))
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--ext-div", type=int, default=4, choices=(1, 2, 4))
    ap.add_argument("--num-threats", type=int, default=32, choices=(32, 48))
    ap.add_argument("--buckets", type=int, default=0)
    ap.add_argument("--ext16-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--tv-reg", type=float, default=8e-4)
    ap.add_argument("--l1-reg", type=float, default=2e-4)
    ap.add_argument("--l1w-reg", type=float, default=0.0)
    ap.add_argument("--ext-reg", type=float, default=0.0)
    ap.add_argument("--av-mult", type=int, default=1)
    ap.add_argument("--av-only", action="store_true")
    ap.add_argument("--extra-av-dir", type=Path, default=None)
    ap.add_argument("--extra-ltb-dir", type=Path, default=None)
    ap.add_argument("--ltb-mult", type=int, default=1)
    ap.add_argument("--no-old-av", action="store_true")
    ap.add_argument("--val-fresh", type=Path, default=None)
    ap.add_argument("--val-ltb", type=Path, default=None)
    ap.add_argument("--loss-pow", type=float, default=2.0)
    ap.add_argument("--cp-max", type=int, default=0, help="optional |cp| <= cp_max training filter")
    ap.add_argument("--scale-cp", type=float, default=400.0)
    ap.add_argument("--eval-every", type=int, default=19)
    ap.add_argument("--select-on", choices=("auto", "all", "fresh", "blend"), default="auto")
    ap.add_argument("--hf-sample", type=int, default=0, help="optional max number of HF shards to mix in")
    ap.add_argument("--wake-bias", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    if args.num_threats == 48 and args.ext16_dir is None:
        ap.error("--ext16-dir is required when --num-threats 48")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(42); np.random.seed(42)

    base = load_mininet(args.base)
    model = WarmNNUE(base, args.hidden, args.ext_div, args.num_threats, args.buckets, scale_cp=args.scale_cp).to(device)
    if args.hidden > base["h"] and args.wake_bias > 0:
        with torch.no_grad():
            model.ft_bias[base["h"]:].fill_(args.wake_bias)
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    flip_t = torch.from_numpy(tg.FLIP_TABLE).to(device)
    kb_t = torch.from_numpy(tg.make_king_bucket_map(1)).to(device)

    e16d = args.ext16_dir if args.num_threats == 48 else None
    vhf = load_part_ext16(tg.VAL_DIR / "val_hf.part", e16d)
    vav = load_part_ext16(tg.VAL_DIR / "val_av.part", e16d)
    vfresh = load_part_ext16(args.val_fresh, None) if args.val_fresh else None
    vltb = load_part_ext16(args.val_ltb, None) if args.val_ltb else None
    vall = tuple(np.concatenate([vhf[i], vav[i]], 0) for i in range(4))

    m0_hf, a0_hf = eval_val(model, vhf, flip_t, kb_t, device)
    m0_av, a0_av = eval_val(model, vav, flip_t, kb_t, device)
    m0_all, a0_all = eval_val(model, vall, flip_t, kb_t, device)
    fmsg = ""
    if vfresh is not None:
        m0_fr, a0_fr = eval_val(model, vfresh, flip_t, kb_t, device)
        fmsg += f" | FRESH={m0_fr:.6f} ({a0_fr:.3f})"
    if vltb is not None:
        m0_lt, a0_lt = eval_val(model, vltb, flip_t, kb_t, device)
        fmsg += f" | LTBC={m0_lt:.6f} ({a0_lt:.3f})"
    print(f"STEP0: ALL={m0_all:.6f} ({a0_all:.3f}) | HF={m0_hf:.6f} ({a0_hf:.3f}) | AV={m0_av:.6f} ({a0_av:.3f}){fmsg}", flush=True)

    hf_parts = [] if args.av_only else sorted(tg.DATA_DIR.glob("hf_*.part"))
    if args.hf_sample > 0 and hf_parts:
        hf_parts = hf_parts[: args.hf_sample]
    av_parts = [] if args.no_old_av else (sorted(tg.DATA_DIR.glob("av_*.part")) * args.av_mult)
    if args.extra_av_dir is not None:
        av_parts = av_parts + [p for p in sorted(args.extra_av_dir.glob("*.part")) if not p.name.startswith("val_")]
    ltb_parts = []
    if args.extra_ltb_dir is not None:
        ltb_parts = [p for p in sorted(args.extra_ltb_dir.glob("*.part")) if not p.name.startswith("val_")] * args.ltb_mult
    parts = hf_parts + av_parts + ltb_parts
    print(f"SHARDS: hf={len(hf_parts)} av={len(av_parts)} ltb={len(ltb_parts)} total={len(parts)} loss_pow={args.loss_pow} cp_max={args.cp_max}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    total_steps = args.epochs * len(parts) * (1_140_000 // args.batch)
    step = 0
    best_mse = 1e9
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()

    for ep in range(args.epochs):
        perm = np.random.default_rng(ep + 7).permutation(len(parts))
        for pi_i, pi in enumerate(perm):
            cp, n, sq, f48 = load_part_ext16(parts[pi], e16d)
            if args.cp_max > 0:
                keep = np.abs(cp) <= args.cp_max
                cp = cp[keep]; n = n[keep]; sq = sq[keep]; f48 = f48[keep]
            order = np.random.default_rng(ep * 1000 + pi).permutation(len(cp))
            M = len(cp)
            for off in range(0, M - args.batch + 1, args.batch):
                idx = order[off : off + args.batch]
                cp_t = torch.from_numpy(cp[idx]).to(device, non_blocking=True).float()
                n_t = torch.from_numpy(n[idx]).to(device, non_blocking=True)
                sq_t = torch.from_numpy(sq[idx]).to(device, non_blocking=True)
                f48_t = torch.from_numpy(f48[idx].view(np.int64)).to(device, non_blocking=True)
                wi, bi, _, _, ob, tw, tb = tg.build_features_gpu(n_t, sq_t, f48_t, flip_t, kb_t, args.num_threats, device)
                if model.bkts != 8:
                    ob = ((n_t.long() - 2) // (32 // model.bkts)).clamp(0, model.bkts - 1)
                prog = min(1.0, step / max(1, total_steps))
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
                pred = model(wi, bi, ob, tw, tb)
                diff = (torch.sigmoid(pred) - torch.sigmoid(cp_t / model.scale_cp)).abs()
                if args.loss_pow == 2.0:
                    data_loss = diff.square().mean()
                else:
                    # Match gradient scale to MSE at |err|=0.05 so reg weights transfer cleanly.
                    c_norm = (2.0 / args.loss_pow) * (0.05 ** (2.0 - args.loss_pow))
                    data_loss = c_norm * diff.clamp_min(1e-12).pow(args.loss_pow).mean()
                loss = data_loss + model.reg_loss(args.tv_reg, args.l1_reg, args.l1w_reg, args.ext_reg)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if k.startswith("s_"):
                            continue
                        ema_sd[k].mul_(args.ema).add_(v, alpha=1.0 - args.ema)
                step += 1
            if (pi_i + 1) % args.eval_every == 0 or (pi_i + 1) == len(parts):
                bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_sd)
                vm_all, va_all = eval_val(model, vall, flip_t, kb_t, device)
                vm_hf, va_hf = eval_val(model, vhf, flip_t, kb_t, device)
                vm_av, va_av = eval_val(model, vav, flip_t, kb_t, device)
                rec = {
                    "ep": ep, "sh": pi_i + 1, "lr": round(lr, 6),
                    "all": round(vm_all, 6), "mae": round(va_all, 3),
                    "hf": round(vm_hf, 6), "av": round(vm_av, 6),
                    "s": round(time.time() - t0, 1),
                }
                vm_fr = vm_lt = None
                if vfresh is not None:
                    vm_fr, va_fr = eval_val(model, vfresh, flip_t, kb_t, device)
                    rec["fresh"] = round(vm_fr, 6)
                    rec["fmae"] = round(va_fr, 3)
                if vltb is not None:
                    vm_lt, va_lt = eval_val(model, vltb, flip_t, kb_t, device)
                    rec["ltbc"] = round(vm_lt, 6)
                    rec["lmae"] = round(va_lt, 3)
                sel = args.select_on
                if sel == "auto":
                    sel = "fresh" if vm_fr is not None else "all"
                if sel == "fresh" and vm_fr is not None:
                    score_key = vm_fr
                elif sel == "blend" and vm_fr is not None and vm_lt is not None:
                    score_key = 0.7 * vm_fr + 0.3 * vm_lt
                else:
                    score_key = vm_all
                if score_key < best_mse:
                    best_mse = score_key
                    best_sd = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
                    rec["best"] = True
                print(json.dumps(rec), flush=True)
                model.load_state_dict(bak)
        bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_sd)
        export_warm(model, args.out_dir / f"ep{ep}")
        model.load_state_dict(bak)

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    export_warm(model, args.out_dir)
    vm_hf, va_hf = eval_val(model, vhf, flip_t, kb_t, device)
    vm_av, va_av = eval_val(model, vav, flip_t, kb_t, device)
    vm_all, va_all = eval_val(model, vall, flip_t, kb_t, device)
    bmsg = ""
    if vfresh is not None:
        bf, bfa = eval_val(model, vfresh, flip_t, kb_t, device)
        bmsg += f" | FRESH={bf:.6f} ({bfa:.3f})"
    if vltb is not None:
        bl, bla = eval_val(model, vltb, flip_t, kb_t, device)
        bmsg += f" | LTBC={bl:.6f} ({bla:.3f})"
    print(f"BEST: ALL={vm_all:.6f} ({va_all:.3f}) | HF={vm_hf:.6f} ({va_hf:.3f}) | AV={vm_av:.6f} ({va_av:.3f}){bmsg}", flush=True)


if __name__ == "__main__":
    main()
