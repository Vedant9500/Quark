#!/usr/bin/env python3
"""Measure completed iterations on the same FENs with a fresh hash per search."""

import argparse
import os
from pathlib import Path
import statistics
import subprocess


def mini(engine, fens, budget):
    env = dict(os.environ)
    env.setdefault("QUARK_NET", "nnue/build/mini-bench.raw")
    output = subprocess.check_output(
        [engine, "profile", str(budget)], env=env, text=True, input="\n".join(fens) + "\n",
    )
    results = [{} for _ in fens]
    for line in output.splitlines():
        index, depth, nodes, _, _ = line.split()
        results[int(index)][int(depth)] = int(nodes)
    return results


def stockfish(engine, fens, budget):
    with subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as sf:
        def send(command):
            print(command, file=sf.stdin, flush=True)

        def read_until(token):
            for line in sf.stdout:
                if line.startswith(token):
                    return
                if line.startswith("info depth "):
                    yield line.split()
            raise RuntimeError(f"Stockfish exited before {token}")

        send("uci")
        list(read_until("uciok"))
        send("setoption name Threads value 1")
        send("setoption name Hash value 8")
        results = []
        for fen in fens:
            send("ucinewgame")
            send("isready")
            list(read_until("readyok"))
            send(f"position fen {fen}")
            # The last UCI report can be an interrupted iteration. Search
            # beyond the measurement point and discard reports past it.
            send(f"go nodes {budget + 1000}")
            costs = {}
            for words in read_until("bestmove"):
                nodes = int(words[words.index("nodes") + 1])
                if nodes <= budget and "lowerbound" not in words and "upperbound" not in words:
                    costs[int(words[2])] = nodes
            results.append(costs)
        send("quit")
        return results


def report(name, results):
    depth = statistics.mean(max(row, default=0) for row in results)
    print(f"{name}   mean completed depth {depth:.2f}")
    for d in (8, 10, 12, 14):
        # Dropping slow positions would bias the median towards cheap searches.
        costs = [row.get(d, float("inf")) for row in results]
        reached = sum(d in row for row in results)
        median = statistics.median(costs)
        cost = f"{median:,}".removesuffix(".0") if median != float("inf") else "unavailable"
        print(f"  depth {d:2}   reached {reached}/{len(results)}   median nodes {cost}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mini", default="./quark-mini-bench", help="build with make mini-bench")
    parser.add_argument("--stockfish", help="optional Stockfish executable")
    parser.add_argument("--nodes", type=int, default=120000)
    parser.add_argument("--fens", type=Path, default=Path("tests/openings.fen"))
    args = parser.parse_args()
    fens = [line.strip() for line in args.fens.read_text().splitlines() if line.strip()]
    if not fens or not 0 < args.nodes <= 2147483647:
        parser.error("provide at least one FEN and a positive 32-bit node budget")
    print(f"{len(fens)} positions at {args.nodes:,} nodes per position")
    report(args.mini, mini(args.mini, fens, args.nodes))
    if args.stockfish:
        report(args.stockfish, stockfish(args.stockfish, fens, args.nodes))


if __name__ == "__main__":
    main()
