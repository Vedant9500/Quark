"""Exercise the full engine over a live UCI connection, including early stops."""

import queue
import subprocess
import sys
import threading


def check(engine):
    lines = queue.Queue()

    def read():
        for line in engine.stdout:
            lines.put(line.strip())

    def send(command):
        print(command, file=engine.stdin, flush=True)

    def until(prefix):
        result = []
        while True:
            line = lines.get(timeout=5)
            result.append(line)
            if line.startswith(prefix):
                return result

    threading.Thread(target=read, daemon=True).start()
    send("uci")
    until("uciok")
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

    send("setoption name Hash value 3")
    send("setoption name Threads value 2")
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


with subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
    try:
        check(process)
    finally:
        if process.poll() is None:
            process.kill()
