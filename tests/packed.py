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
    if executable == "./quark-mini" or str(executable).startswith("nnue/build/quark-mini-"):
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


def check_mini(work, variant=None):
    # Compile the bench variant directly so perft and fixed-depth search use
    # the same move generator, history and network as the launcher.
    folder = Path("nnue/mini")
    tuned = variant == "tuned"
    if tuned:
        folder /= "avonly"
        variant = "adaptive"
    meta = folder / "mini_meta.h"
    net = work / "weights"
    net.write_bytes(lzma.decompress((folder / "mini_net.bin").read_bytes()))
    evaluator = work / "mini-eval"
    subprocess.run(["g++", "-O3", "-std=c++23", "-march=native", "-include", meta, "tests/mini_eval.cpp",
                    "-o", evaluator], check=True)
    subprocess.run([evaluator, net], check=True)
    nodes = []
    profiles = []
    for mode in ("native", "portable"):
        exe = work / ("mini-" + mode)
        flags = ["-march=native"] if mode == "native" else []
        if mode == "portable" and platform.machine() == "x86_64":
            flags = ["-march=x86-64"]
        args = ["./mini", "nnue-bench", mode, "threats"]
        if variant:
            args.append(variant)
        source = subprocess.check_output(args)
        subprocess.run(["g++", "-O3", "-std=c++23", *flags,
                        "-include", meta, "-include", "nnue/mini_eval.h",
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
        # Quiet candidate scoring must reject illegal moves and preserve check flags.
        if variant in (None, "adaptive"):
            rook = "7k/8/8/8/8/8/8/K2R4 w - - 0 1"
            pinned = "k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1"
            quiet = subprocess.check_output(
                [exe, "quiet"], input=f"{rook}\n\n{pinned}\n{rook}\n",
                env=dict(os.environ, QUARK_NET=str(net)), text=True, timeout=10,
            )
            choices = [{}, {}, {}]
            for line in quiet.splitlines():
                pos, move, delta, safe, check = line.split()
                choices[int(pos)][move] = (int(delta), int(safe), int(check))
            assert choices[0] == choices[2] and choices[0]["d1h1"][1:] == (1, 1)
            assert "e2d2" not in choices[1] and "e2e8" not in choices[1] and "e2e3" in choices[1]
        # Repeat the first position to catch history or hash leaking across FENs.
        opening = Path("tests/openings.fen").read_text().splitlines()[0]
        promotion = "7k/P7/8/8/8/8/1K6/8 w - - 0 1"
        if tuned:
            # With a bare enemy king, the tuned net also likes winning
            # king moves. Give Black a promotion threat to force a check.
            promotion = "7k/P7/8/8/8/8/1K5p/8 w - - 0 1"
        rows = subprocess.check_output(
            [exe, "profile", "5000"], input=f"{opening}\n{promotion}\n{opening}\n",
            env=dict(os.environ, QUARK_NET=str(net)), text=True, timeout=10,
        ).splitlines()
        lines = [[], [], []]
        for row in rows:
            position, depth, total, score, move = row.split()
            line = lines[int(position)]
            assert int(depth) == len(line) + 1 and 0 < int(total) <= 5000, row
            assert not line or int(total) > line[-1][0], row
            line.append((int(total), int(score), move))
        assert lines[0] and lines[0] == lines[2] and lines[1][0][2] == "a7a8q", lines
        profiles.append(lines)
        if tuned:
            # The packed launcher uses the compact runtime. Check it against
            # the benchmark evaluator on both the SIMD and scalar paths.
            compact = work / ("compact-" + mode)
            subprocess.run(["g++", "-O3", "-std=c++23", *flags, "-include", "bits/stdc++.h",
                            "-include", meta, "-include", "nnue/mini_rt.h",
                            "-xc++", "-o", compact, "-"], input=source, check=True)
            compact_nodes = subprocess.check_output(
                [compact, "bench"], env=dict(os.environ, QUARK_NET=str(net)), text=True, timeout=90,
            )
            assert int(compact_nodes.split()[0]) == nodes[-1]
        reductions = subprocess.check_output(
            [exe, "profile", "5000", "reductions"], input=f"{opening}\n{promotion}\n{opening}\n",
            env=dict(os.environ, QUARK_NET=str(net)), text=True, timeout=10,
        ).splitlines()
        assert [row for row in reductions if not row.startswith("lmr ")] == rows
        probes = [row.split() for row in reductions if row.startswith("lmr ")]
        assert probes
        for _, index, depth, move, safe, check, escape, prior, total, reduction, gap in probes:
            assert int(depth) >= 6 and int(reduction) >= 2 and int(gap) >= 0
            assert 0 <= int(prior) <= int(total) <= 5000
            assert {safe, check, escape} <= {"0", "1"}
        branches = subprocess.check_output(
            [exe, "profile", "5000", "branches"], input=f"{opening}\n{promotion}\n{opening}\n",
            env=dict(os.environ, QUARK_NET=str(net)), text=True, timeout=10,
        ).splitlines()
        assert [line.split()[:5] for line in branches] == [row.split() for row in rows]
        for row in branches:
            position, depth, total, score, move, *pairs = row.split()
            visits = dict(zip(pairs[::2], map(int, pairs[1::2]), strict=True))
            assert len(visits) * 2 == len(pairs) and visits[move] > 0, row
            assert sum(visits.values()) < int(total), row
            if position == "1":
                assert {"a7a8q", "a7a8n", "a7a8r", "a7a8b"} <= visits.keys(), row
    assert nodes[0] == nodes[1] > 0, nodes
    assert profiles[0] == profiles[1], profiles
    print(f"Native and portable Mini passed perft and both searched {nodes[0]} nodes")


def check_nano(work, tmp):
    search("./quark-nano", tmp, reset=True)
    for name, args in [("portable", ["portable"]), ("tcec", ["tcec", "small"])]:
        source = subprocess.check_output(["./mini", *args])
        flags = ["-mno-bmi2"] if platform.machine() == "x86_64" else []
        subprocess.run(["g++", "-O2", "-std=c++23", *flags, "-xc++", "-o", work / name, "-"],
                       input=source, check=True)
        search(work / name, tmp, reset=name == "portable")


with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    tmp = work / "temp files"
    tmp.mkdir()
    # The tuned target builds independently of the Nano launcher.
    if sys.argv[1:] != ["--tuned"]:
        check_nano(work, tmp)
    if "--mini" in sys.argv:
        search("./quark-mini", tmp, reset=True)
        check_mini(work)
    for variant in ("teacher", "effort", "lmr", "checks", "prune", "reduced", "adaptive", "tuned"):
        if "--" + variant in sys.argv:
            search("nnue/build/quark-mini-" + variant, tmp, reset=True)
            check_mini(work, variant)
