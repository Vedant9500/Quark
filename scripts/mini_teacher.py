#!/usr/bin/env python3
"""Record Stockfish branch effort and fit a quiet move ordering prior for Mini."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess


def instrument(src, dest):
    """Prepare a separate Stockfish tree. Leave the original sources untouched."""
    code = (src / "search.cpp").read_text()

    def replace(marker, change):
        nonlocal code
        if code.count(marker) != 1:
            raise ValueError("Expected Stockfish 19 search.cpp. Source layout differs.")
        code = code.replace(marker, change)

    # Stockfish already accumulates effort across root searches, including
    # aspiration retries. Read it before advancing to the next iteration.
    marker = "        const bool forgottenMate ="
    replace(marker, """        if (mainThread && !threads.stop) {
            std::cout << "info string tree " << rootDepth << " " << u64(nodes);
            for (const auto& r : rootMoves)
                std::cout << " " << UCIEngine::move(r.pv[0],rootPos.is_chess960()) << " " << r.effort;
            std::cout << std::endl;
        }
""" + marker)
    replace("u64 nodeCount = rootNode ? u64(nodes) : 0;",
            "u64 nodeCount = ss->ply <= 2 ? u64(nodes) : 0;")
    marker = "        if (rootNode)\n        {\n            RootMove& rm"
    replace(marker, """        if (ss->ply && ss->ply <= 2 && nodes - nodeCount >= 64 && std::getenv("REPLIES")) {
            std::cout << "info string reply " << rootDepth << " " << u64(nodes) - nodeCount;
            for (int i=ss->ply; i; i--) std::cout << " " << UCIEngine::move((ss-i)->currentMove, false);
            std::cout << " " << UCIEngine::move(move, false) << std::endl;
        }
""" + marker)
    if dest.resolve().is_relative_to(src.resolve()):
        raise ValueError("Use a new directory outside the Stockfish source tree")
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns(
        "*.o", "stockfish", ".depend", "*.nnue", "*.gc*", "profdir"))
    for net in src.glob("*.nnue"):
        (dest / net.name).symlink_to(net.resolve())
    (dest / "search.cpp").write_text(code)


def trace_batch(engine, fens, nodes, replies):
    env = os.environ.copy()
    env.pop("REPLIES", None)
    if replies:
        env["REPLIES"] = "1"
    with subprocess.Popen([engine], cwd=engine.parent, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as sf:
        def send(line):
            print(line, file=sf.stdin, flush=True)

        def read_until(token):
            for line in sf.stdout:
                if line.startswith(token):
                    return
                if line.startswith(("info string tree ", "info string reply ")):
                    yield line.split()
            raise RuntimeError(f"Stockfish exited before {token}")

        try:
            send("uci")
            list(read_until("uciok"))
            send("setoption name Threads value 1")
            send("setoption name Hash value 8")
            for fen in fens:
                send("ucinewgame")
                send("isready")
                list(read_until("readyok"))
                send("position fen " + fen)
                send(f"go nodes {nodes + 1000}")
                levels, branches = [], []
                for row in read_until("bestmove"):
                    depth, cost = map(int, row[3:5])
                    if row[2] == "tree" and cost <= nodes:
                        effort = dict(zip(row[5::2], map(int, row[6::2]), strict=True))
                        levels.append([depth, cost, effort])
                    elif row[2] == "reply":
                        branches.append([depth, cost, *row[5:]])
                if not levels:
                    raise ValueError("No completed trace. Check the instrumented engine and node budget.")
                yield dict(fen=fen, budget=nodes, iterations=levels,
                           branches=[r for r in branches if r[0] <= levels[-1][0]])
        finally:
            if sf.poll() is None:
                send("quit")


def trace(args):
    import chess

    fens = []
    for line in args.fens.read_text().splitlines():
        if line.strip():
            board = chess.Board(line)
            if not board.is_valid() or board.is_game_over():
                raise ValueError(f"Expected a legal nonterminal position, got {line}")
            fens.append(board.fen(en_passant="fen"))
    if not fens or args.jobs < 1 or args.nodes < 1:
        raise ValueError("Provide FENs and positive node and worker counts")
    # Each worker owns its process. Restore the original position order on output.
    def worker(batch):
        return list(trace_batch(args.engine.resolve(), batch, args.nodes, args.replies))

    size = (len(fens) + args.jobs - 1) // args.jobs
    with ThreadPoolExecutor(args.jobs) as pool:
        for batch in pool.map(worker, [fens[i:i+size] for i in range(0, len(fens), size)]):
            for record in batch:
                print(json.dumps(record, separators=(",", ":")))


FEATURES = ("escape", "enter", "castle", "center", "pawn_push")


def features(board, move):
    import chess

    src, dst = move.from_square, move.to_square
    pawn = board.piece_type_at(src) == chess.PAWN
    enemy = not board.turn
    rank = chess.square_rank(dst) if board.turn else 7 - chess.square_rank(dst)
    return (not pawn and board.is_attacked_by(enemy, src),
            not pawn and board.is_attacked_by(enemy, dst),
            board.is_castling(move), bool(0x3C3C3C3C0000 & (1 << dst)), pawn and rank >= 5)


def dataset(path):
    import chess
    import numpy as np

    samples, targets, sizes = [], [], []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            board = chess.Board(row["fen"])
            _, nodes, effort = row["iterations"][-1]
            quiet = [m for m in board.legal_moves if not m.promotion and not board.is_capture(m)]
            weights = np.array([effort[m.uci()] for m in quiet], dtype=float)
            if len(quiet) < 2 or weights.sum() < 0.1 * nodes:
                continue
            samples.extend(features(board, move) for move in quiet)
            targets.extend(weights / weights.sum())
            sizes.append(len(quiet))
    if not sizes:
        raise ValueError("No positions with enough quiet move effort")
    starts = np.cumsum([0] + sizes[:-1])
    groups = np.repeat(np.arange(len(sizes)), sizes)
    return np.array(samples, dtype=float), np.array(targets), starts, groups


def fit(args):
    import numpy as np
    from scipy.optimize import minimize

    def objective(w, data):
        # One softmax per position. Each position has equal weight irrespective
        # of depth, number of legal moves and share of capture search.
        x, y, starts, group = data
        z = x @ w
        z -= np.maximum.reduceat(z, starts)[group]
        logp = z - np.log(np.add.reduceat(np.exp(z), starts))[group]
        return -y @ logp + 0.5 * w @ w, x.T @ (np.exp(logp) - y) + w

    train = dataset(args.train)
    zero = np.zeros(len(FEATURES))
    result = minimize(objective, zero, args=(train,), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x
    print("Weights scaled by 1000", dict(zip(FEATURES, np.rint(1000*w).astype(int).tolist())))
    for label, data in (("train", train), ("test", dataset(args.test))):
        x, y, starts, group = data
        n = len(starts)
        for name, params in (("uniform", zero), ("fitted", w)):
            scores = x @ params
            top = scores == np.maximum.reduceat(scores, starts)[group]
            mass = np.add.reduceat(y * top, starts) / np.add.reduceat(top.astype(int), starts)
            loss = (objective(params, data)[0] - 0.5 * params @ params) / n
            print(f"{label} {name}  positions {n}  moves {len(y)}  "
                  f"mean share at rank one {mass.mean():.4f}  cross-entropy {loss:.4f}")


def compare(args):
    """Compare the last completed iteration of each engine at the same node cap."""
    with args.traces.open() as stream:
        data = [json.loads(line) for line in stream]
    budgets = {r["budget"] for r in data}
    if len(budgets) != 1:
        raise ValueError("Expected traces from one node budget")
    env = os.environ.copy()
    env.setdefault("QUARK_NET", "nnue/build/mini-bench.raw")
    output = subprocess.check_output(
        [args.mini, "profile", str(budgets.pop()), "branches"], env=env,
        input="".join(r["fen"] + "\n" for r in data), text=True,
    )
    latest = {}
    for line in output.splitlines():
        idx, depth, total, _, best, *pairs = line.split()
        counts = dict(zip(pairs[::2], map(int, pairs[1::2]), strict=True))
        latest[int(idx)] = int(depth), int(total), best, counts
    if len(latest) != len(data):
        raise ValueError("Mini did not complete an iteration on every position")

    metrics = []
    for idx, row in enumerate(data):
        sf_depth, sf_nodes, effort = row["iterations"][-1]
        sf_best = next(iter(effort))  # Root moves are written in PV order.
        depth, nodes, best, counts = latest[idx]
        share = counts.get(sf_best, 0) / nodes
        overlap = sum(min(n / nodes, effort.get(m, 0) / sf_nodes) for m, n in counts.items())
        metrics.append((depth, sf_depth, best == sf_best, share, overlap))
        if args.details:
            print(idx, best, sf_best, f"{share:.2%}", f"{overlap:.2%}")
    depth, sf_depth, agree, share, overlap = map(statistics.mean, zip(*metrics))
    print(f"{len(data)} positions  mean depths Mini {depth:.2f}, Stockfish {sf_depth:.2f}")
    print(f"Same move {agree:.2%}  Mini effort on Stockfish move {share:.2%}  "
          f"root effort overlap {overlap:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("instrument", help="prepare a new tree for a local Stockfish build")
    setup.add_argument("src", type=Path)
    setup.add_argument("dest", type=Path)
    run = commands.add_parser("trace", help="emit one JSON record per input FEN")
    run.add_argument("engine", type=Path)
    run.add_argument("fens", type=Path)
    run.add_argument("--nodes", type=int, default=40000)
    run.add_argument("--jobs", type=int, default=1)
    run.add_argument("--replies", action="store_true", help="include branches at plies two and three")
    train = commands.add_parser("fit", help="fit on training traces and evaluate on separate traces")
    train.add_argument("train", type=Path)
    train.add_argument("test", type=Path)
    check = commands.add_parser("compare", help="compare Mini's search with recorded traces")
    check.add_argument("traces", type=Path)
    check.add_argument("--mini", default="./quark-mini-bench")
    check.add_argument("--details", action="store_true", help="print per-position move and effort")
    args = parser.parse_args()
    if args.command == "instrument":
        instrument(args.src, args.dest)
    elif args.command == "trace":
        trace(args)
    elif args.command == "compare":
        compare(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
