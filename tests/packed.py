"""Check the minified UCI paths that the full-engine tests cannot exercise."""

import lzma
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile


def search(executable, tmp, *, reset=False):
    # Two handshakes catch a launcher printing uciok unconditionally at startup.
    game = "ucinewgame\nposition startpos\ngo wtime 500 btime 500\n"
    reply = subprocess.run(
        [executable], input="uci\nisready\nuci\n" + game * 2 + "quit\n",
        env=dict(os.environ, TMPDIR=str(tmp)), text=True, stdout=subprocess.PIPE,
        timeout=60, check=True,
    ).stdout.splitlines()
    assert reply[:3] == ["uciok", "readyok", "uciok"], reply
    legal = {f"{f}2{f}{r}" for f in "abcdefgh" for r in "34"}
    legal.update(("b1a3", "b1c3", "g1f3", "g1h3"))
    moves = [line.split()[1] for line in reply if line.startswith("bestmove ")]
    assert len(moves) == 2 and all(move in legal for move in moves), reply
    if executable == "./quark-mini":
        # On a timeout the reported move must agree with the last completed PV.
        pv = None
        for line in reply:
            if line.startswith("info depth "):
                pv = line.split()[-1]
            if line.startswith("bestmove "):
                assert pv == line.split()[1], reply
                pv = None
    if reset:
        # After ucinewgame the first iteration must see the same empty histories.
        first = [line for line in reply if line.startswith("info depth 1 score cp ")]
        assert len(first) == 2 and first[0] == first[1], reply
    assert not list(tmp.iterdir()), list(tmp.iterdir())
    print(f"{executable} returned legal moves in both games")


def check_mini(work):
    # Compile the bench variant directly so perft and fixed-depth search use
    # the same move generator, history and network as the launcher.
    net = work / "weights"
    net.write_bytes(lzma.decompress(Path("nnue/mini/mini_net.bin").read_bytes()))
    evaluator = work / "mini-eval"
    subprocess.run(["g++", "-O3", "-std=c++23", "-march=native", "tests/mini_eval.cpp",
                    "-o", evaluator], check=True)
    subprocess.run([evaluator, net], check=True)
    nodes = []
    for mode in ("native", "portable"):
        exe = work / ("mini-" + mode)
        flags = ["-march=native"] if mode == "native" else []
        if mode == "portable" and platform.machine() == "x86_64":
            flags = ["-march=x86-64"]
        source = subprocess.check_output(["./mini", "nnue-bench", mode, "threats"])
        subprocess.run(["g++", "-O3", "-std=c++23", *flags,
                        "-include", "nnue/mini/mini_meta.h", "-include", "nnue/mini_eval.h",
                        "-xc++", "-o", exe, "-"], input=source, check=True)

        def count(*args):
            out = subprocess.check_output([exe, *args], env=dict(os.environ, QUARK_NET=str(net)),
                                          text=True, timeout=90)
            return int(out.split()[0])

        assert count("perft", "5") == 4865609
        # EP evasion, double check and a double push blocking a ray.
        assert count("perft", "3", "k7/8/8/3pP3/4K3/8/8/8 w - d6 0 1") == 217
        assert count("perft", "3", "k3r3/8/8/8/1b6/8/8/4K3 w - - 0 1") == 263
        assert count("perft", "3", "8/3p4/8/k6R/8/8/8/K7 b - - 0 1") == 506
        nodes.append(count("bench"))
    assert nodes[0] == nodes[1] > 0, nodes
    print(f"Native and portable Mini passed perft and both searched {nodes[0]} nodes")


with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    tmp = work / "temp files"
    tmp.mkdir()
    search("./quark-nano", tmp, reset=True)
    for name, args in [("portable", ["portable"]), ("tcec", ["tcec", "small"])]:
        source = subprocess.check_output(["./mini", *args])
        flags = ["-mno-bmi2"] if platform.machine() == "x86_64" else []
        subprocess.run(["g++", "-O2", "-std=c++23", *flags, "-xc++", "-o", work / name, "-"],
                       input=source, check=True)
        search(work / name, tmp, reset=name == "portable")
    if "--mini" in sys.argv:
        search("./quark-mini", tmp, reset=True)
        check_mini(work)
