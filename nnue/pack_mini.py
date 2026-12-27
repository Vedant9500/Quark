#!/usr/bin/env python3
"""Pack the mini engine and an exported LZMA network into a 32 KiB launcher."""
from __future__ import annotations

import argparse
import lzma
import re
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT_BYTES = 32_768


def engine_source(mode: str = "native") -> bytes:
    subprocess.run(["make", "minifier"], cwd=ROOT, check=True)
    return subprocess.check_output(["./mini", "nnue", mode], cwd=ROOT)


def check_meta(net: bytes, meta: str) -> tuple[int, int, int, int, int]:
    raw = lzma.decompress(net, format=lzma.FORMAT_ALONE)
    h, inputs, enc, flags, qa, shift, out_shift, reserved = struct.unpack_from("<HHBBHBBH", raw)
    has_l1 = bool(flags & 4)
    l1 = (reserved & 255) if has_l1 else 0
    buckets = (reserved >> 8) if has_l1 else 1
    expected = {
        "HIDDEN": h, "INPUTS": inputs, "HALF_INPUT": (flags >> 1) & 1, "HYBRID": flags & 1,
        "L1": l1, "BUCKETS": buckets,
        "ENC": enc, "QA": qa, "S_SHIFT": shift, "OUT_SHIFT": out_shift,
        "NET_RAW_BYTES": len(raw), "NET_XZ_BYTES": len(net),
    }
    actual = dict(re.findall(r"^#define NNUE_(\w+) (\d+)$", meta, re.MULTILINE))
    if not h or any(k in actual and actual[k] != str(v) for k, v in expected.items()):
        raise ValueError("mini_meta.h does not match mini_net.bin")
    if any(k not in actual for k in ("HIDDEN", "INPUTS", "HALF_INPUT", "HYBRID", "ENC", "QA", "S_SHIFT", "OUT_SHIFT", "NET_RAW_BYTES", "NET_XZ_BYTES")):
        raise ValueError("mini_meta.h is missing required macros")
    return h, shift, enc, l1, buckets


def strip_inactive_blocks(runtime: str, enc: int, l1: int) -> str:
    """Drop inactive `#if !defined(NNUE_ENC|NNUE_L1) ...` and `#ifdef/#ifndef` blocks."""
    defined = {"NNUE_HIDDEN", "NNUE_S_SHIFT", "NNUE_ENC", "NNUE_L1", "NNUE_BUCKETS"}
    lines = runtime.splitlines()
    out: list[str] = []
    # Stack entries: (active_branch, parent_active, passthrough)
    stack: list[tuple[bool, bool, bool]] = []
    def cur_active() -> bool:
        return stack[-1][0] if stack else True
    for line in lines:
        s = line.strip()
        if s.startswith("#if !defined(NNUE_ENC)") or s.startswith("#if !defined(NNUE_L1)"):
            parent = cur_active()
            if "||" in s:
                expr = s.split("||", 1)[1].strip()
                expr = expr.replace("NNUE_ENC", str(enc)).replace("NNUE_L1", str(l1))
                expr = expr.replace("||", " or ").replace("&&", " and ")
                keep = bool(eval(expr, {"__builtins__": {}}, {}))
            else:
                keep = False
            stack.append((parent and keep, parent, False))
            continue
        if s.startswith("#ifdef ") and s.split()[1] in defined:
            parent = cur_active()
            stack.append((parent, parent, False))
            continue
        if s.startswith("#ifndef ") and s.split()[1] in defined:
            parent = cur_active()
            stack.append((False, parent, False))
            continue
        if s.startswith("#if"):
            parent = cur_active()
            stack.append((parent, parent, True))
            if parent:
                out.append(line)
            continue
        if s == "#else" and stack:
            active, parent, passthrough = stack.pop()
            if passthrough:
                stack.append((parent, parent, True))
                if parent:
                    out.append(line)
            else:
                stack.append((parent and not active, parent, False))
            continue
        if s == "#endif" and stack:
            _, parent, passthrough = stack.pop()
            if passthrough and parent:
                out.append(line)
            continue
        if cur_active():
            out.append(line)
    return "\n".join(out)


def pack(net: bytes, meta: str, source: bytes, *, custom: bool = False) -> tuple[bytes, int, int]:
    hidden, shift, enc, l1, buckets = check_meta(net, meta)
    if not custom:
        if b"nnue::evaluate(" not in source or b"nnue::load_file(" not in source:
            raise ValueError("Expected the NNUE minifier target")
        runtime = (ROOT / "nnue/mini_eval.h").read_text()
        runtime = strip_inactive_blocks(runtime, enc, l1)
        runtime = re.sub(r"//.*|#pragma once", "", runtime)
        runtime = "\n".join(line.strip() for line in runtime.splitlines() if line.strip())
        defs = (
            f"#define NNUE_HIDDEN {hidden}\n#define NNUE_S_SHIFT {shift}\n"
            f"#define NNUE_ENC {enc}\n#define NNUE_L1 {l1}\n#define NNUE_BUCKETS {buckets}\n"
        )
        source = defs.encode() + runtime.encode() + b"\n" + source
    src = min(
        (subprocess.run(
            ["xz", "--format=lzma", f"--lzma1=preset=9e,lc={lc},lp=0,pb={pb}"],
            input=source, capture_output=True, check=True,
        ).stdout for lc in (2, 3) for pb in (0, 1)),
        key=len,
    )
    # Count both streams from EOF so launcher edits cannot invalidate offsets.
    header = (
        '#!/bin/sh\n'
        'set -e\n'
        'D=$(mktemp -d)\n'
        'trap \'rm -f "$D/e" "$D/n";rmdir "$D"\' EXIT\n'
        f'tail -c {len(src)+len(net)} "$0"|head -c {len(src)}|xz -dc|'
        'g++ -O3 -std=c++23 -pthread -march=native -xc++ -o"$D/e" -\n'
        f'tail -c {len(net)} "$0"|xz -dc >"$D/n"\n'
        'QUARK_NET="$D/n" "$D/e" "$@";exit\n'
    ).encode()
    return header + src + net, len(header), len(src)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--mode", choices=("native", "portable"), default="native")
    ap.add_argument("--src", type=Path, help="Self-contained custom C++ source using QUARK_NET")
    ap.add_argument("--out", type=Path, default=Path("quark-mini"))
    ap.add_argument("--limit", type=int, default=LIMIT_BYTES)
    args = ap.parse_args()

    net = args.net.read_bytes()
    source = args.src.read_bytes() if args.src else engine_source(args.mode)
    blob, launcher, code = pack(net, args.meta.read_text(), source, custom=bool(args.src))
    total = len(blob)
    print(f"launcher={launcher} B + src_xz={code} B + net_xz={len(net)} B = {total:,} B (limit {args.limit:,} B)")
    if total > args.limit:
        ap.error(f"Exceeds limit by {total - args.limit:,} bytes, leaving {args.out} untouched")
    args.out.write_bytes(blob)
    args.out.chmod(args.out.stat().st_mode | 0o111)
    print(f"Packed {args.out}")


if __name__ == "__main__":
    main()
