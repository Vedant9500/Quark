"""Exercise the full engine over a live UCI connection, including early stops."""

import argparse
import queue
import subprocess
import threading


def check(engine, startup_timeout):
    lines = queue.Queue()

    def read():
        for line in engine.stdout:
            lines.put(line.strip())

    def send(command):
        print(command, file=engine.stdin, flush=True)

    def until(prefix, timeout=5):
        result = []
        while True:
            line = lines.get(timeout=timeout)
            result.append(line)
            if line.startswith(prefix):
                return result

    threading.Thread(target=read, daemon=True).start()
    send("uci")
    until("uciok", startup_timeout)
    send("setoption name Hash value 0")
    send("position startpos moves e2e4")
    send("go nodes 1")
    # An immediate timeout must still return a legal black move.
    legal = {f"{f}7{f}{r}" for f in "abcdefgh" for r in "56"}
    legal.update(("b8a6", "b8c6", "g8f6", "g8h6"))
    assert until("bestmove")[-1].split()[1] in legal

    send("go depth 4")
    reply = until("bestmove")
    assert reply[-2].startswith("info depth 4 "), reply
    assert reply[-1].split()[1] == reply[-2].split()[-1]
    send("go movetime 25")
    until("bestmove")

    def search(position, depth=3):
        send("ucinewgame")
        send("position fen " + position)
        send(f"go depth {depth}")
        return until("bestmove")

    # Returning to h8 once is still losing. Returning twice secures the draw.
    rook = "7k/8/8/8/8/8/8/K2R4 w - - 0 1 moves a1b1 h8g8 b1a1"
    reply = search(rook, 7)
    assert "score cp -" in reply[-2], reply
    repeat = rook + " g8h8 a1b1 h8g8 b1a1"
    reply = search(repeat, 7)
    assert "score cp 0 " in reply[-2] and reply[-1] == "bestmove g8h8", reply
    assert "score cp 0 " in search(repeat + " g8h8")[-2]

    reply = search("bn6/kpP5/p7/2K5/8/8/8/8 w - - 0 1")
    assert "score mate 1 " in reply[-2] and reply[-1] == "bestmove c7c8n", reply
    reply = search("7k/8/8/8/2B5/8/8/K7 w - - 0 1")
    assert "score cp 0 " in reply[-2] and reply[-1] != "bestmove 0000", reply

    send("position startpos")
    send("setoption name Hash value 3")
    send("setoption name Threads value 2")
    for count in (50000, 12000):
        send(f"go nodes {count}")
        reply = until("bestmove")
        reports = [line.split() for line in reply if line.startswith("info depth ")]
        nodes = [int(row[row.index("nodes") + 1]) for row in reports]
        assert nodes == sorted(nodes) and nodes[-1] == count, reply
        assert reply[-1].split()[1] == reports[-1][-1], reply

    send("go depth 6")
    reply = until("bestmove")
    assert reply[-2].startswith("info depth 6 "), reply
    assert reply[-1].split()[1] == reply[-2].split()[-1], reply

    for limit in ("infinite", "wtime 60000 btime 60000"):
        send("go " + limit)
        until("info depth 2 ")
        send("isready")
        until("readyok")
        send("stop")
        until("bestmove")

    send("go ponder depth 2")
    until("info depth 2 ")
    send("isready")
    assert until("readyok") == ["readyok"]
    send("ponderhit")
    until("bestmove")

    send("position fen 7k/8/5KQ1/8/8/8/8/8 w - - 99 50")
    send("go depth 2")
    reply = until("bestmove")
    assert "score mate 1 " in reply[-2] and reply[-1] == "bestmove g6g7", reply
    send("position fen 7k/6Q1/5K2/8/8/8/8/8 b - - 100 50")
    send("go depth 1")
    assert until("bestmove")[-1] == "bestmove 0000"
    send("quit")
    assert engine.wait(timeout=5) == 0


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("engine")
parser.add_argument("--startup-timeout", type=float, default=5,
                    help="Seconds to wait for uciok when the launcher compiles on startup")
args = parser.parse_args()
with subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
    try:
        check(process, args.startup_timeout)
    finally:
        if process.poll() is None:
            process.kill()
