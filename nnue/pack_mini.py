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


def engine_source(mode: str = "native", *, threats: bool = False, search: str = "", t48: bool = False) -> bytes:
    subprocess.run(["make", "minifier"], cwd=ROOT, check=True)
    args = ["./mini", "nnue", mode]
    if threats:
        args.append("threats")
    if search:
        args.append(search)
    if t48:
        args.append("t48")
    return subprocess.check_output(args, cwd=ROOT)


def uses_threats(meta: str) -> bool:
    return bool(re.search(r"^#define NNUE_THREATS 1[ \t]*$", meta, re.MULTILINE))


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
    if bool(flags & 8) != uses_threats(meta):
        raise ValueError("Threat feature metadata does not match the network")
    if flags & 8:
        t_rows = 48 if (flags & 64) else 32
        if actual.get("PAIRWISE", "0") != "0":
            raise ValueError("Mini does not support pairwise threat networks")
        divisor = {0: 4, 16: 1, 32: 2}.get(flags & 48)
        if (divisor is None or actual.get("EXT_DIV", "4") != str(divisor)
                or actual.get("THREAT_ROWS", "32") != str(t_rows)):
            raise ValueError("Threat scale or row count does not match the network")
        if ((flags & ~112) != 12 or enc != 8 or shift != 10 or l1 != 16 or inputs != 768
                or qa != 256 or out_shift != 32 or h > 256 or not 1 <= buckets <= 16):
            raise ValueError("Unsupported threat network layout")
        # Header, scales and biases, bucketed output, hidden layer, piece
        # weights (32 unreachable pawn squares omitted) and 32 or 48 threat rows.
        expected_size = (24 + 4 * h + buckets * (2 * l1 + 4) + 2 + 4 * l1
                         + h * l1 + h * (inputs - 32 + t_rows) // 2)
        if len(raw) != expected_size:
            raise ValueError("Incorrect threat network payload size")
    if not h or any(k in actual and actual[k] != str(v) for k, v in expected.items()):
        raise ValueError("mini_meta.h does not match mini_net.bin")
    if any(k not in actual for k in ("HIDDEN", "INPUTS", "HALF_INPUT", "HYBRID", "ENC", "QA", "S_SHIFT", "OUT_SHIFT", "NET_RAW_BYTES", "NET_XZ_BYTES")):
        raise ValueError("mini_meta.h is missing required macros")
    return h, shift, enc, l1, buckets


def strip_inactive_blocks(runtime: str, enc: int, l1: int, threats: bool = False) -> str:
    """Drop inactive `#if !defined(NNUE_ENC|NNUE_L1) ...` and `#ifdef/#ifndef` blocks."""
    defined = {"NNUE_HIDDEN", "NNUE_S_SHIFT", "NNUE_ENC", "NNUE_L1", "NNUE_BUCKETS"}
    if threats:
        defined.add("NNUE_THREATS")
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
        if s == "#ifdef NNUE_THREATS" and not threats:
            stack.append((False, parent, False))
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
        threats = uses_threats(meta)
        use_rt = threats and enc == 8 and l1 == 16 and shift == 10 and hidden % 32 == 0
        m_ed = re.search(r"^#define NNUE_EXT_DIV (\d+)$", meta, re.MULTILINE)
        ed_def = f"#define NNUE_EXT_DIV {m_ed.group(1)}\n" if threats and m_ed else ""
        m_tr = re.search(r"^#define NNUE_THREAT_ROWS (\d+)$", meta, re.MULTILINE)
        if use_rt:
            raw_len = len(lzma.decompress(net, format=lzma.FORMAT_ALONE))
            runtime = (ROOT / "nnue/mini_rt.h").read_text()
            runtime = "\n".join(line.strip() for line in runtime.splitlines() if line.strip())
            tr_def = f"#define NNUE_THREAT_ROWS {m_tr.group(1)}\n" if m_tr else ""
            defs = (
                f"#include<bits/stdc++.h>\n"
                f"#define NNUE_HIDDEN {hidden}\n#define NNUE_S_SHIFT {shift}\n"
                f"#define NNUE_L1 {l1}\n#define NNUE_BUCKETS {buckets}\n"
                f"#define NNUE_NET_RAW_BYTES {raw_len}\n{ed_def}{tr_def}"
            )
            source = source.replace(b"#include<bits/stdc++.h>\n", b"", 1)
        else:
            if threats and m_tr and m_tr.group(1) == "48":
                raise ValueError("48 threat rows require the compact Mini runtime")
            runtime = (ROOT / "nnue/mini_eval.h").read_text()
            runtime = strip_inactive_blocks(runtime, enc, l1, threats)
            runtime = re.sub(r"//.*|#pragma once", "", runtime)
            runtime = "\n".join(line.strip() for line in runtime.splitlines() if line.strip())
            defs = (
                f"#define NNUE_HIDDEN {hidden}\n#define NNUE_S_SHIFT {shift}\n"
                f"#define NNUE_ENC {enc}\n#define NNUE_L1 {l1}\n#define NNUE_BUCKETS {buckets}\n{ed_def}"
            )
        source = defs.encode() + runtime.encode() + b"\n" + source
    src = min(
        (subprocess.run(
            ["xz", "--format=lzma", f"--lzma1=preset=9e,lc={lc},lp=0,pb={pb}"],
            input=source, capture_output=True, check=True,
        ).stdout for lc in (2, 3) for pb in (0, 1)),
        key=len,
    )
    # Count from EOF so launcher edits cannot invalidate offsets. Exclude
    # the network first so the source pipeline never closes on a writer.
    header = (
        '#!/bin/sh\n'
        'set -e\n'
        'D=$(mktemp -d)\n'
        'trap \'rm -f "$D/e" "$D/n";rmdir "$D"\' EXIT\n'
        f'head -c-{len(net)} "$0"|tail -c {len(src)}|xz -dc|'
        'g++ -O3 -std=c++23 -march=native -xc++ -o"$D/e" -\n'
        f'tail -c {len(net)} "$0"|xz -dc >"$D/n"\n'
        'QUARK_NET="$D/n" "$D/e" "$@";exit\n'
    ).encode()
    return header + src + net, len(header), len(src)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--mode", choices=("native", "portable"), default="native")
    searches = ap.add_mutually_exclusive_group()
    searches.add_argument("--teacher", dest="search", action="store_const", const="teacher",
                          help="Experimental search fitted to Stockfish traces")
    searches.add_argument("--search", choices=("teacher", "effort", "lmr", "checks", "prune", "reduced", "adaptive"), default="",
                          help="Select an experimental Mini search")
    ap.add_argument("--src", type=Path, help="Self-contained custom C++ source using QUARK_NET")
    ap.add_argument("--out", type=Path, default=Path("quark-mini"))
    ap.add_argument("--limit", type=int, default=LIMIT_BYTES)
    args = ap.parse_args()

    net = args.net.read_bytes()
    meta = args.meta.read_text()
    if args.search and (args.src or not uses_threats(meta)):
        ap.error("Experimental searches require the standard Mini source and a threat network")
    is_t48 = bool(re.search(r"^#define NNUE_THREAT_ROWS 48[ \t]*$", meta, re.MULTILINE))
    source = args.src.read_bytes() if args.src else engine_source(
        args.mode, threats=uses_threats(meta), search=args.search, t48=is_t48)
    blob, launcher, code = pack(net, meta, source, custom=bool(args.src))
    total = len(blob)
    print(f"launcher={launcher} B + src_xz={code} B + net_xz={len(net)} B = {total:,} B (limit {args.limit:,} B)")
    if total > args.limit:
        ap.error(f"Exceeds limit by {total - args.limit:,} bytes, leaving {args.out} untouched")
    args.out.write_bytes(blob)
    args.out.chmod(args.out.stat().st_mode | 0o111)
    print(f"Packed {args.out}")


if __name__ == "__main__":
    main()
