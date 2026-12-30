#!/usr/bin/env python3
"""Online privileged-information distillation trainer for Quark Mini.

Loads a frozen bf16 TeacherNNUE (H=512, T=48, L1=32, bkts=16) onto GPU and
distills its soft WDL targets into a compact WarmNNUE student (T=32 or T=48,
bkts=8 or 16, H=128 or 160, ext_div=2) with exact frozen scales s_ft/s_ext/s_l1,
compression-aware TV/L1 regularization, and lossless s_q + L1 neuron sorting.
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch

import train_gpu as tg
import train_warm as tw
from train_teacher import TeacherNNUE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--ext-div", type=int, default=2, choices=(2, 4))
    ap.add_argument("--num-threats", type=int, default=32, choices=(32, 48))
    ap.add_argument("--buckets", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.7, help="weight on teacher soft WDL vs hard cp")
    ap.add_argument("--temp", type=float, default=1.0, help="logit temperature for teacher/student")
    ap.add_argument("--unfreeze-scales", action="store_true", help="learn smooth log-scale deltas for s_ft/s_l1")
    ap.add_argument("--from-scratch", action="store_true", help="re-init student weights from scratch (no base_h96 lock-in)")
    ap.add_argument("--av-only", action="store_true")
    ap.add_argument("--extra-av-dir", type=Path, default=None)
    ap.add_argument("--extra-ltb-dir", type=Path, default=None)
    ap.add_argument("--ltb-mult", type=int, default=1)
    ap.add_argument("--val-fresh", type=Path, default=None)
    ap.add_argument("--val-ltb", type=Path, default=None)
    ap.add_argument("--select-on", choices=("auto", "all", "fresh", "blend"), default="auto")
    ap.add_argument("--eval-every", type=int, default=27)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--tv-reg", type=float, default=3.8e-3)
    ap.add_argument("--l1-reg", type=float, default=9.5e-4)
    ap.add_argument("--l1w-reg", type=float, default=2.5e-4)
    ap.add_argument("--ext-reg", type=float, default=1.5e-4)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--av-mult", type=int, default=1)
    ap.add_argument("--wake-bias", type=float, default=0.0, help="tiny initial bias for newly added neurons")
    ap.add_argument("--ext16-dir", type=Path, default=Path("nnue/build/ext16"))
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(42); np.random.seed(42)

    ckpt = torch.load(args.teacher, map_location=device, weights_only=False)
    tc = ckpt["cfg"]
    t_nt = tc.get("num_threats", 48)
    teacher = TeacherNNUE(tc["hidden"], tc["l1"], tc["buckets"], t_nt).to(device)
    teacher.load_state_dict({k: v.to(device) for k, v in ckpt["sd"].items()})
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    base = tw.load_mininet(args.base)
    model = tw.WarmNNUE(base, args.hidden, args.ext_div, args.num_threats, args.buckets).to(device)
    if args.from_scratch:
        with torch.no_grad():
            torch.nn.init.normal_(model.ft_weight, 0.0, 1.0 / math.sqrt(64))
            model.ft_bias.zero_()
            model.ext_weight.zero_()
            torch.nn.init.normal_(model.l1_weight, 0.0, 1.0 / math.sqrt(2 * model.h))
            model.l1_bias.zero_()
            torch.nn.init.normal_(model.out_weight, 0.0, 1.0 / math.sqrt(model.l1))
            model.out_bias.zero_()
            # Start with 1.25x wider s_ft / s_l1 headroom to avoid ±7 clipping
            model.s_ft.mul_(1.25)
            model.s_ext.mul_(1.25)
            model.s_l1.mul_(1.25)
    elif args.hidden > base["h"] and args.wake_bias > 0:
        with torch.no_grad():
            model.ft_bias[base["h"]:].fill_(args.wake_bias)
    if args.unfreeze_scales:
        base_s_ft = model.s_ft.detach().clone()
        base_s_l1 = model.s_l1.detach().clone()
        log_ds_ft = torch.nn.Parameter(torch.zeros_like(base_s_ft))
        log_ds_l1 = torch.nn.Parameter(torch.zeros_like(base_s_l1))
        def sync_scales():
            with torch.no_grad():
                sf = (base_s_ft * log_ds_ft.clamp(-0.6, 0.8).exp()).clamp(1.0 / (256*1024), 65535.0 / (256*1024))
                sl = (base_s_l1 * log_ds_l1.clamp(-0.6, 0.8).exp()).clamp(1.0 / 65536.0, 65535.0 / 65536.0)
                model.s_ft.copy_(sf)
                model.s_ext.copy_(sf / float(model.ext_div))
                model.s_l1.copy_(sl)
        extra_params = [{"params": [log_ds_ft, log_ds_l1], "lr": args.lr * 0.25}]
    else:
        sync_scales = None
        extra_params = []
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    e16d = args.ext16_dir if (t_nt == 48 or args.num_threats == 48) else None
    flip_t = torch.from_numpy(tg.FLIP_TABLE).to(device)
    kb_t = torch.from_numpy(tg.make_king_bucket_map(1)).to(device)
    vhf = tw.load_part_ext16(tg.VAL_DIR / "val_hf.part", e16d)
    vav = tw.load_part_ext16(tg.VAL_DIR / "val_av.part", e16d)
    vfresh = tw.load_part_ext16(args.val_fresh, None) if args.val_fresh else None
    vltb = tw.load_part_ext16(args.val_ltb, None) if args.val_ltb else None
    vall = tuple(np.concatenate([vhf[i], vav[i]], 0) for i in range(4))

    m0_hf, a0_hf = tw.eval_val(model, vhf, flip_t, kb_t, device)
    m0_av, a0_av = tw.eval_val(model, vav, flip_t, kb_t, device)
    m0_all, a0_all = tw.eval_val(model, vall, flip_t, kb_t, device)
    print(f"STUDENT0: ALL={m0_all:.6f} ({a0_all:.3f}) | HF={m0_hf:.6f} ({a0_hf:.3f}) | AV={m0_av:.6f} ({a0_av:.3f})", flush=True)

    hf_parts = [] if args.av_only else sorted(tg.DATA_DIR.glob("hf_*.part"))
    av_parts = sorted(tg.DATA_DIR.glob("av_*.part")) * args.av_mult
    if args.extra_av_dir is not None:
        av_parts = av_parts + [p for p in sorted(args.extra_av_dir.glob("*.part")) if not p.name.startswith("val_")]
    ltb_parts = []
    if args.extra_ltb_dir is not None:
        ltb_parts = [p for p in sorted(args.extra_ltb_dir.glob("*.part")) if not p.name.startswith("val_")] * args.ltb_mult
    parts = hf_parts + av_parts + ltb_parts
    print(f"DISTILL: teacher(H={tc['hidden']},T={t_nt},b={tc['buckets']}) -> student(H={args.hidden},T={args.num_threats},b={model.bkts}) alpha={args.alpha} temp={args.temp} shards={len(parts)}", flush=True)
    param_groups = [{"params": list(model.parameters()), "lr": args.lr}] + extra_params
    opt = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=0.0)
    total_steps = args.epochs * len(parts) * (1_140_000 // args.batch)
    step = 0; best_mse = 1e9
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()

    for ep in range(args.epochs):
        perm = np.random.default_rng(ep + 2026).permutation(len(parts))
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
                wi, bi, _, _, ob8, tw_all, tb_all = tg.build_features_gpu(n_t, sq_t, f48_t, flip_t, kb_t, max(t_nt, model.num_threats), device)
                ob_t = ((n_t.long() - 2) // (32 // teacher.bkts)).clamp(0, teacher.bkts - 1)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    t_logit = teacher(wi, bi, ob_t, tw_all[:, :t_nt], tb_all[:, :t_nt]).float()
                ob_s = ob8 if model.bkts == 8 else ((n_t.long() - 2) // (32 // model.bkts)).clamp(0, model.bkts - 1)
                tw_s = tw_all[:, :model.num_threats]
                tb_s = tb_all[:, :model.num_threats]

                prog = min(1.0, step / max(1, total_steps))
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                for pg_i, pg in enumerate(opt.param_groups):
                    pg["lr"] = lr * (0.25 if pg_i > 0 else 1.0)
                opt.zero_grad(set_to_none=True)
                if sync_scales is not None:
                    sf_live = (base_s_ft * log_ds_ft.clamp(-0.6, 0.8).exp())
                    sl_live = (base_s_l1 * log_ds_l1.clamp(-0.6, 0.8).exp())
                    ft_eff = tw.ste_rc(model.ft_weight / sf_live[None, :], 7) * sf_live[None, :]
                    se_live = sf_live / float(model.ext_div)
                    ext_eff = tw.ste_rc(model.ext_weight / se_live[None, :], 7) * se_live[None, :]
                    l1_eff = tw.ste_rc(model.l1_weight / sl_live, 7) * sl_live
                    B = wi.shape[0]
                    w_pad = torch.cat([ft_eff, ft_eff.new_zeros((1, model.h))], dim=0)
                    acc = torch.nn.functional.embedding_bag(torch.cat((wi, bi), 0), w_pad, mode="sum", padding_idx=768) + model.ft_bias
                    aw = (acc[:B] + tw_s @ ext_eff).clamp(0.0, 1.0).square()
                    ab = (acc[B:] + tb_s @ ext_eff).clamp(0.0, 1.0).square()
                    h1 = (torch.cat([aw, ab], 1) @ l1_eff + model.l1_bias).clamp(0.0, 1.0).square()
                    pred = (h1 * model.out_weight[ob_s]).sum(1) + model.out_bias[ob_s]
                else:
                    pred = model(wi, bi, ob_s, tw_s, tb_s)
                z_s = torch.sigmoid(pred / args.temp)
                z_t = torch.sigmoid(t_logit / args.temp)
                z_h = torch.sigmoid(cp_t / model.scale_cp)
                loss_t = ((z_s - z_t) ** 2).mean()
                loss_h = ((torch.sigmoid(pred) - z_h) ** 2).mean()
                loss = args.alpha * loss_t + (1.0 - args.alpha) * loss_h + model.reg_loss(
                    args.tv_reg, args.l1_reg, args.l1w_reg, args.ext_reg
                )
                loss.backward()
                all_p = list(model.parameters()) + ([log_ds_ft, log_ds_l1] if sync_scales is not None else [])
                torch.nn.utils.clip_grad_norm_(all_p, 2.0)
                opt.step()
                if sync_scales is not None:
                    sync_scales()
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if k.startswith("s_"):
                            if sync_scales is not None:
                                ema_sd[k].mul_(args.ema).add_(v, alpha=1.0 - args.ema)
                            continue
                        ema_sd[k].mul_(args.ema).add_(v, alpha=1.0 - args.ema)
                step += 1
            if (pi_i + 1) % args.eval_every == 0 or (pi_i + 1) == len(parts):
                bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_sd)
                vm_all, va_all = tw.eval_val(model, vall, flip_t, kb_t, device)
                vm_hf, va_hf = tw.eval_val(model, vhf, flip_t, kb_t, device)
                vm_av, va_av = tw.eval_val(model, vav, flip_t, kb_t, device)
                rec = {"ep": ep, "sh": pi_i + 1, "lr": round(lr, 6), "all": round(vm_all, 6),
                       "mae": round(va_all, 3), "hf": round(vm_hf, 6), "av": round(vm_av, 6), "s": round(time.time() - t0, 1)}
                vm_fr = vm_lt = None
                if vfresh is not None:
                    vm_fr, va_fr = tw.eval_val(model, vfresh, flip_t, kb_t, device)
                    rec["fresh"] = round(vm_fr, 6); rec["fmae"] = round(va_fr, 3)
                if vltb is not None:
                    vm_lt, va_lt = tw.eval_val(model, vltb, flip_t, kb_t, device)
                    rec["ltbc"] = round(vm_lt, 6); rec["lmae"] = round(va_lt, 3)
                sel = args.select_on
                if sel == "auto": sel = "fresh" if vm_fr is not None else "all"
                if sel == "fresh" and vm_fr is not None: key = vm_fr
                elif sel == "blend" and vm_fr is not None and vm_lt is not None: key = 0.7 * vm_fr + 0.3 * vm_lt
                else: key = vm_all
                if key < best_mse:
                    best_mse = key
                    best_sd = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
                    rec["best"] = True
                print(json.dumps(rec), flush=True)
                model.load_state_dict(bak)
        bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_sd)
        tw.export_warm(model, args.out_dir / f"ep{ep}")
        model.load_state_dict(bak)

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    tw.export_warm(model, args.out_dir)
    vm_hf, va_hf = tw.eval_val(model, vhf, flip_t, kb_t, device)
    vm_av, va_av = tw.eval_val(model, vav, flip_t, kb_t, device)
    vm_all, va_all = tw.eval_val(model, vall, flip_t, kb_t, device)
    print(f"BEST: ALL={vm_all:.6f} ({va_all:.3f}) | HF={vm_hf:.6f} ({va_hf:.3f}) | AV={vm_av:.6f} ({va_av:.3f})", flush=True)


if __name__ == "__main__":
    main()
