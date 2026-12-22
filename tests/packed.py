"""Check the minified UCI paths that the full-engine tests cannot exercise."""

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
    if reset:
        # After ucinewgame the first iteration must see the same empty histories.
        first = [line for line in reply if line.startswith("info depth 1 score cp ")]
        assert len(first) == 2 and first[0] == first[1], reply
    assert not list(tmp.iterdir()), list(tmp.iterdir())
    print(f"{executable} returned legal moves in both games")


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
