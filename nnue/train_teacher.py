#!/usr/bin/env python3
"""Fast GPU trainer for a strong threat-aware fp32 teacher (H=512, T=48, L1=32, bkts=16)
on /mnt/games/quark-train + nnue/build/ext16.
Used to test whether soft-logit distillation pushes Quark Mini past the hard-label ceiling.
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import train_gpu as tg
import train_warm as tw


class TeacherNNUE(nn.Module):
    def __init__(self, h: int = 512, l1: int = 32, bkts: int = 16, num_threats: int = 48, scale_cp: float = 400.0):
        super().__init__()
        self.h = h; self.l1 = l1; self.bkts = bkts; self.num_threats = num_threats; self.scale_cp = scale_cp
        self.ft_weight = nn.Parameter(torch.empty(768, h))
        nn.init.normal_(self.ft_weight, 0.0, 1.0 / math.sqrt(64))
        self.ft_bias = nn.Parameter(torch.zeros(h))
        self.ext_weight = nn.Parameter(torch.zeros(num_threats, h))
        self.l1_weight = nn.Parameter(torch.empty(2 * h, l1))
        nn.init.normal_(self.l1_weight, 0.0, 1.0 / math.sqrt(2 * h))
        self.l1_bias = nn.Parameter(torch.zeros(l1))
        self.l2_weight = nn.Parameter(torch.empty(bkts, l1, l1))
        nn.init.normal_(self.l2_weight, 0.0, 1.0 / math.sqrt(l1))
        self.l2_bias = nn.Parameter(torch.zeros(bkts, l1))
        self.out_weight = nn.Parameter(torch.empty(bkts, l1))
        nn.init.normal_(self.out_weight, 0.0, 1.0 / math.sqrt(l1))
        self.out_bias = nn.Parameter(torch.zeros(bkts))

    def forward(self, w_idx, b_idx, ob, tw_f, tb_f):
        B = w_idx.shape[0]
        w_pad = torch.cat([self.ft_weight, self.ft_weight.new_zeros((1, self.h))], dim=0)
        acc = F.embedding_bag(torch.cat((w_idx, b_idx), 0), w_pad, mode="sum", padding_idx=768) + self.ft_bias
        aw = (acc[:B] + tw_f @ self.ext_weight).clamp(0.0, 1.0).square()
        ab = (acc[B:] + tb_f @ self.ext_weight).clamp(0.0, 1.0).square()
        x = torch.cat([aw, ab], 1)
        h1 = (x @ self.l1_weight + self.l1_bias).clamp(0.0, 1.0).square()
        h2 = (torch.einsum("bl,blk->bk", h1, self.l2_weight[ob]) + self.l2_bias[ob]).clamp(0.0, 1.0).square()
        return (h2 * self.out_weight[ob]).sum(1) + self.out_bias[ob]


@torch.no_grad()
def eval_val(model, data, flip_t, kb_t, device, bs=16384):
    model.eval()
    cp, n, sq, f48 = data
    M = len(cp); mse = mae = cnt = 0.0
    for i in range(0, M, bs):
        j = min(M, i + bs)
        cp_t = torch.from_numpy(cp[i:j]).to(device).float()
        n_t = torch.from_numpy(n[i:j]).to(device)
        sq_t = torch.from_numpy(sq[i:j]).to(device)
        f48_t = torch.from_numpy(f48[i:j].view(np.int64)).to(device)
        wi, bi, _, _, _, tw_f, tb_f = tg.build_features_gpu(n_t, sq_t, f48_t, flip_t, kb_t, model.num_threats, device)
        ob = ((n_t.long() - 2) // (32 // model.bkts)).clamp(0, model.bkts - 1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(wi, bi, ob, tw_f, tb_f).float()
        mse += float(((torch.sigmoid(pred) - torch.sigmoid(cp_t / model.scale_cp)) ** 2).sum())
        m = cp_t.abs() < 450
        if m.any():
            mae += float((pred[m] * model.scale_cp - cp_t[m]).abs().sum())
            cnt += float(m.sum())
    model.train()
    return mse / M, mae / max(1.0, cnt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--l1", type=int, default=32)
    ap.add_argument("--buckets", type=int, default=16)
    ap.add_argument("--num-threats", type=int, default=48, choices=(32, 48))
    ap.add_argument("--av-only", action="store_true")
    ap.add_argument("--extra-av-dir", type=Path, default=None)
    ap.add_argument("--extra-ltb-dir", type=Path, default=None)
    ap.add_argument("--ltb-mult", type=int, default=1)
    ap.add_argument("--val-fresh", type=Path, default=None)
    ap.add_argument("--val-ltb", type=Path, default=None)
    ap.add_argument("--select-on", choices=("all", "fresh", "blend"), default="all")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--eval-every", type=int, default=30)
    ap.add_argument("--ext16-dir", type=Path, default=Path("nnue/build/ext16"))
    ap.add_argument("--out", type=Path, default=Path("nnue/build/teacher_h512_t48_b16.pt"))
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(42); np.random.seed(42)

    model = TeacherNNUE(args.hidden, args.l1, args.buckets, args.num_threats).to(device)
    flip_t = torch.from_numpy(tg.FLIP_TABLE).to(device)
    kb_t = torch.from_numpy(tg.make_king_bucket_map(1)).to(device)
    e16d = args.ext16_dir if args.num_threats == 48 else None
    vhf = tw.load_part_ext16(tg.VAL_DIR / "val_hf.part", e16d)
    vav = tw.load_part_ext16(tg.VAL_DIR / "val_av.part", e16d)
    vfresh = tw.load_part_ext16(args.val_fresh, None) if args.val_fresh else None
    vltb = tw.load_part_ext16(args.val_ltb, None) if args.val_ltb else None
    vall = tuple(np.concatenate([vhf[i], vav[i]], 0) for i in range(4))

    hf_parts = [] if args.av_only else sorted(tg.DATA_DIR.glob("hf_*.part"))
    av_parts = sorted(tg.DATA_DIR.glob("av_*.part"))
    if args.extra_av_dir is not None:
        av_parts = av_parts + [p for p in sorted(args.extra_av_dir.glob("*.part")) if not p.name.startswith("val_")]
    ltb_parts = []
    if args.extra_ltb_dir is not None:
        ltb_parts = [p for p in sorted(args.extra_ltb_dir.glob("*.part")) if not p.name.startswith("val_")] * args.ltb_mult
    parts = hf_parts + av_parts + ltb_parts
    print(f"TEACHER H={args.hidden} T={args.num_threats} L1={args.l1} b={args.buckets} | shards hf={len(hf_parts)} av={len(av_parts)} ltb={len(ltb_parts)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(parts) * (1_140_000 // args.batch)
    step = 0; best = 1e9; t0 = time.time()
    for ep in range(args.epochs):
        perm = np.random.default_rng(ep + 99).permutation(len(parts))
        for pi_i, pi in enumerate(perm):
            cp, n, sq, f48 = tw.load_part_ext16(parts[pi], e16d)
            order = np.random.default_rng(ep * 1000 + pi).permutation(len(cp))
            M = len(cp)
            for off in range(0, M - args.batch + 1, args.batch):
                idx = order[off : off + args.batch]
                cp_t = torch.from_numpy(cp[idx]).to(device, non_blocking=True).float()
                n_t = torch.from_numpy(n[idx]).to(device, non_blocking=True)
                sq_t = torch.from_numpy(sq[idx]).to(device, non_blocking=True)
                f48_t = torch.from_numpy(f48[idx].view(np.int64)).to(device, non_blocking=True)
                wi, bi, _, _, _, tw_f, tb_f = tg.build_features_gpu(n_t, sq_t, f48_t, flip_t, kb_t, args.num_threats, device)
                ob = ((n_t.long() - 2) // (32 // model.bkts)).clamp(0, model.bkts - 1)
                prog = min(1.0, step / max(1, total_steps))
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups: pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(wi, bi, ob, tw_f, tb_f)
                    loss = ((torch.sigmoid(pred.float()) - torch.sigmoid(cp_t / model.scale_cp)) ** 2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                step += 1
            if (pi_i + 1) % args.eval_every == 0 or (pi_i + 1) == len(parts):
                vm_all, va_all = eval_val(model, vall, flip_t, kb_t, device)
                vm_hf, va_hf = eval_val(model, vhf, flip_t, kb_t, device)
                vm_av, va_av = eval_val(model, vav, flip_t, kb_t, device)
                rec = {"ep": ep, "sh": pi_i + 1, "lr": round(lr, 6), "all": round(vm_all, 6), "mae": round(va_all, 3), "hf": round(vm_hf, 6), "av": round(vm_av, 6), "s": round(time.time() - t0, 1)}
                vm_fr = vm_lt = None
                if vfresh is not None:
                    vm_fr, va_fr = eval_val(model, vfresh, flip_t, kb_t, device)
                    rec["fresh"] = round(vm_fr, 6); rec["fmae"] = round(va_fr, 3)
                if vltb is not None:
                    vm_lt, va_lt = eval_val(model, vltb, flip_t, kb_t, device)
                    rec["ltbc"] = round(vm_lt, 6); rec["lmae"] = round(va_lt, 3)
                if args.select_on == "fresh" and vm_fr is not None:
                    key = vm_fr
                elif args.select_on == "blend" and vm_fr is not None and vm_lt is not None:
                    key = 0.7 * vm_fr + 0.3 * vm_lt
                else:
                    key = vm_all
                if key < best:
                    best = key
                    torch.save({"cfg": vars(args), "sd": {k: v.cpu() for k, v in model.state_dict().items()}}, args.out)
                    rec["best"] = True
                print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
