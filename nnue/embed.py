#!/usr/bin/env python3
"""Generate the full engine's standalone, compile-time-sized network."""
import argparse
import lzma
import struct
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("net", type=Path, help="Exported mini_net.bin or --full-out payload")
    args = parser.parse_args()
    data = args.net.read_bytes()
    try:
        data = lzma.decompress(data, format=lzma.FORMAT_ALONE)
    except lzma.LZMAError:
        pass  # Uncompressed --full-out payload
    h, inputs, enc, flags, qa, shift, out_shift, reserved = struct.unpack_from("<HHBBHBBH", data)
    if not (h and inputs in (384, 768) and enc <= 8 and flags <= 7 and qa == 256
            and shift <= 16 and out_shift == 32):
        parser.error("Invalid NNUE header")
    l1 = (reserved & 255) if (flags & 4) else 0
    buckets = (reserved >> 8) if (flags & 4) else 1
    print(f"#define NNUE_HIDDEN {h}")
    print(f"#define NNUE_S_SHIFT {shift}")
    print(f"#define NNUE_L1 {l1}")
    print(f"#define NNUE_BUCKETS {buckets}")
    print("inline constexpr unsigned char NETWORK[] = {")
    for start in range(0, len(data), 32):
        print(",".join(map(str, data[start:start + 32])) + ",")
    print("};")


if __name__ == "__main__":
    main()
