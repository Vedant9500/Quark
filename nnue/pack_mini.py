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


def engine_source() -> bytes:
    subprocess.run(["make", "minifier"], cwd=ROOT, check=True)
    return subprocess.check_output(["./mini", "nnue"], cwd=ROOT)


def check_meta(net: bytes, meta: str) -> tuple[int, int]:
    raw = lzma.decompress(net, format=lzma.FORMAT_ALONE)
    h, inputs, enc, flags, qa, shift, out_shift = struct.unpack_from("<HHBBHBB", raw)
    expected = {
        "HIDDEN": h, "INPUTS": inputs, "HALF_INPUT": flags >> 1, "HYBRID": flags & 1,
        "ENC": enc, "QA": qa, "S_SHIFT": shift, "OUT_SHIFT": out_shift,
        "NET_RAW_BYTES": len(raw), "NET_XZ_BYTES": len(net),
    }
    actual = dict(re.findall(r"^#define NNUE_(\w+) (\d+)$", meta, re.MULTILINE))
    if not h or any(actual.get(k) != str(v) for k, v in expected.items()):
        raise ValueError("mini_meta.h does not match mini_net.bin")
    return h, shift


def pack(net: bytes, meta: str, source: bytes, *, custom: bool = False) -> tuple[bytes, int, int]:
    hidden, shift = check_meta(net, meta)
    if not custom:
        if b"nnue::evaluate(" not in source or b"nnue::load_file(" not in source:
            raise ValueError("Expected the NNUE minifier target")
        runtime = (ROOT / "nnue/mini_eval.h").read_text()
        runtime = re.sub(r"//.*|#pragma once", "", runtime)
        runtime = "\n".join(line.strip() for line in runtime.splitlines() if line.strip())
        source = f"#define NNUE_HIDDEN {hidden}\n#define NNUE_S_SHIFT {shift}\n{runtime}\n".encode() + source
    src = subprocess.run(
        ["xz", "--format=lzma", "--lzma1=preset=9e,lc=2,lp=0,pb=0"],
        input=source, capture_output=True, check=True,
    ).stdout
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
    ap.add_argument("--src", type=Path, help="Self-contained custom C++ source using QUARK_NET")
    ap.add_argument("--out", type=Path, default=Path("quark-mini"))
    ap.add_argument("--limit", type=int, default=LIMIT_BYTES)
    args = ap.parse_args()

    net = args.net.read_bytes()
    source = args.src.read_bytes() if args.src else engine_source()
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
