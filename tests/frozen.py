"""Verify the December 31 Nano and tuned Mini launchers in a temporary tree."""

import argparse
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
# Hash the complete launcher including the compiler command and embedded data.
EXPECTED = {
    "native": {
        "quark-nano": "7ce124c247caa93db760b7c3a2c9f4620ddf7db7b7a0faf92161f26d81653ffe",
        "quark-mini": "9a8340ed456eadb55396f160f8d80ceb1a3ee59dd6aadecc0ba14211b53119ba",
    },
    "portable": {
        "quark-nano": "6ad6414366d8effaca72ebdbb3298ce59cf8e8d0e541583016805bea55a2c8fd",
        "quark-mini": "28b1bcb8f8c69f7688581b1327d229985dd0cdc0156b660f436b5b4de5536b5e",
    },
}


def verify(work, mode):
    subprocess.run(["make", "nano", "mini-tuned", f"NANO_MODE={mode}", f"MINI_MODE={mode}"],
                   cwd=work, check=True)
    dest = work / "verified" / mode
    dest.mkdir(parents=True)
    for name, path, limit in [
        ("quark-nano", work / "quark-nano", 4096),
        ("quark-mini", work / "nnue/build/quark-mini-tuned", 32768),
    ]:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        print(mode, name, len(data), digest, flush=True)
        if len(data) > limit or digest != EXPECTED[mode][name]:
            raise SystemExit(f"{mode} {name} differs from the frozen launcher")
        shutil.copy2(path, dest / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Copy verified launchers into a new directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        # Avoid changing the active build or copying training runs.
        for folder in ("src", "minifier", "nnue/mini"):
            shutil.copytree(ROOT / folder, work / folder)
        for path in ("makefile", "compress.sh", "launcher.sh", "nnue/pack_mini.py",
                     "nnue/mini_eval.h", "nnue/mini_rt.h"):
            shutil.copy2(ROOT / path, work / path)
        verify(work, "portable")
        cpu = Path("/proc/cpuinfo")
        if platform.machine() == "x86_64" and cpu.exists() and "bmi2" in cpu.read_text().split():
            verify(work, "native")
        else:
            print("Skipping native PEXT fingerprints on this host")
        if args.out:
            shutil.copytree(work / "verified", args.out)


if __name__ == "__main__":
    main()
