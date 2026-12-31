#!/usr/bin/env python3
"""Pack the full unminified Quark engine + full_rt.h + LZMA NNUE into a 256 KiB launcher.

Leaves quark-nano and quark-mini completely untouched. Compiles with
-DOB_FULL_NNUE -DOB_NNUE -DNNUE_ONLY -DNDEBUG -pthread.
"""
from __future__ import annotations

import argparse
import lzma
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT_BYTES = 262_144  # 256 KiB


def strip_cpp(code: str) -> str:
    """Strip C/C++ comments (string-safe) and extraneous whitespace/blank lines."""
    out = []
    i = 0
    n = len(code)
    in_str = False
    in_chr = False
    while i < n:
        c = code[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(code[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(code[i + 1])
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        elif c == '"':
            in_str = True
            out.append(c)
            i += 1
        elif c == "'":
            in_chr = True
            out.append(c)
            i += 1
        elif c == "/" and i + 1 < n and code[i + 1] == "/":
            while i < n and code[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and code[i + 1] == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1
    lines = []
    for line in "".join(out).splitlines():
        s = line.strip()
        if not s or s == "#pragma once":
            continue
        lines.append(s)
    return "\n".join(lines)


def inline_includes(path: Path, seen: set[Path], runtime_path: Path) -> str:
    """Recursively inline local #include "..." directives, keeping system headers."""
    real = path.resolve()
    if real in seen:
        return ""
    seen.add(real)
    text = real.read_text()
    out_lines = []
    for line in text.splitlines():
        m = re.match(r'^\s*#\s*include\s*"([^"]+)"\s*$', line)
        if m:
            inc = m.group(1)
            if inc.endswith("full_rt.h"):
                out_lines.append(inline_includes(runtime_path, seen, runtime_path))
                continue
            if inc.endswith("full_eval.h") or inc.endswith("regression.cpp"):
                continue
            target = (real.parent / inc).resolve()
            if not target.exists():
                raise FileNotFoundError(f"Included file not found: {inc} (from {real})")
            out_lines.append(inline_includes(target, seen, runtime_path))
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def build_source(meta: str, runtime_path: Path) -> bytes:
    """Build single self-contained C++ source with OB_FULL_NNUE enabled."""
    raw = inline_includes(ROOT / "src" / "main.cpp", set(), runtime_path)
    # Strip #include of full_eval.h/embedded.h if present in inactive branch
    header = (
        "#define OB_FULL_NNUE 1\n"
        "#define OB_NNUE 1\n"
        "#define NNUE_ONLY 1\n"
        "#define NDEBUG 1\n"
        + meta.strip() + "\n"
    )
    return (header + strip_cpp(raw) + "\n").encode()


def xz_compress_best(data: bytes) -> tuple[bytes, str]:
    best = None
    best_p = ""
    for lc in (2, 3):
        for pb in (0, 1):
            p = f"preset=9e,lc={lc},lp=0,pb={pb}"
            out = subprocess.run(
                ["xz", "--format=lzma", f"--lzma1={p}"],
                input=data, capture_output=True, check=True,
            ).stdout
            if best is None or len(out) < len(best):
                best, best_p = out, p
    return best, best_p


def pack(net_xz: bytes, meta: str, runtime_path: Path, mode: str) -> tuple[bytes, int, int, str]:
    src_raw = build_source(meta, runtime_path)
    src_xz, src_p = xz_compress_best(src_raw)
    arch = "-march=native" if mode == "native" else "-march=x86-64-v3"
    # Verify net_xz decompresses cleanly
    raw_net = lzma.decompress(net_xz, format=lzma.FORMAT_ALONE)
    if f"#define NNUE_NET_RAW_BYTES {len(raw_net)}" not in meta:
        raise ValueError(f"full_meta.h NNUE_NET_RAW_BYTES does not match decompressed size {len(raw_net)}")
    header = (
        '#!/bin/sh\n'
        'set -e\n'
        'D=$(mktemp -d)\n'
        'trap \'rm -f "$D/e" "$D/n";rmdir "$D"\' EXIT\n'
        f'head -c-{len(net_xz)} "$0"|tail -c {len(src_xz)}|xz -dc|'
        f'g++ -O3 -std=c++23 {arch} -pthread -xc++ -o"$D/e" -\n'
        f'tail -c {len(net_xz)} "$0"|xz -dc >"$D/n"\n'
        'QUARK_NET="$D/n" "$D/e" "$@";exit\n'
    ).encode()
    return header + src_xz + net_xz, len(header), len(src_xz), src_p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--runtime", type=Path, default=ROOT / "nnue" / "full_rt.h")
    ap.add_argument("--mode", choices=("native", "portable"), default="native")
    ap.add_argument("--out", type=Path, default=ROOT / "quark-full")
    ap.add_argument("--limit", type=int, default=LIMIT_BYTES)
    args = ap.parse_args()

    net_xz = args.net.read_bytes()
    meta = args.meta.read_text()
    blob, hlen, slen, sp = pack(net_xz, meta, args.runtime, args.mode)
    total = len(blob)
    print(f"launcher={hlen} B + src_xz={slen:,} B ({sp}) + net_xz={len(net_xz):,} B = {total:,} B (limit {args.limit:,} B, free {args.limit - total:,} B)")
    if total > args.limit:
        ap.error(f"Exceeds 256 KiB limit by {total - args.limit:,} B; leaving {args.out} untouched")
    args.out.write_bytes(blob)
    args.out.chmod(args.out.stat().st_mode | 0o111)
    print(f"Packed {args.out}")


if __name__ == "__main__":
    main()
