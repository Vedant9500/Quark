#!/usr/bin/env python3
"""Fit a quiet-move ranking from Mini features and Stockfish root choices."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import minimize


def groups(lines, targets):
    """Condition on a quiet teacher move with at least two alternatives."""
    by_position = [{} for _ in targets]
    for line in lines:
        index, move, delta, safe, check = line.split()
        i = int(index)
        if not 0 <= i < len(targets) or safe not in ('0', '1') or check not in ('0', '1'):
            raise ValueError(f"Invalid feature row {line}")
        if move in by_position[i]:
            raise ValueError(f"Duplicate move {line}")
        by_position[i][move] = (int(delta), int(safe), int(check), move == targets[i])
    for target, moves in zip(targets, by_position):
        if target in moves and len(moves) >= 3:
            yield list(moves.values())


def collect(args, split):
    parts = []
    paths = sorted(args.data.glob(f"{split}-*.jsonl"))
    if not paths:
        raise ValueError(f"No {split} traces in {args.data}")
    for path in paths:
        with path.open() as stream:
            rows = [json.loads(line) for line in stream]
        targets = [next(iter(r["iterations"][-1][2])) for r in rows]
        output = subprocess.check_output(
            [args.mini.resolve(), "quiet"], input="".join(r["fen"] + "\n" for r in rows),
            env=dict(os.environ, QUARK_NET=str(args.net)), text=True)
        parts.extend(groups(output.splitlines(), targets))
    if not parts:
        raise ValueError(f"No qualifying quiet positions in {split}")
    sizes = np.array([len(part) for part in parts])
    return np.concatenate(parts), sizes


def objective(w, x, y, starts, index):
    # Each position contributes one softmax loss regardless of its branching factor.
    scores = x @ w
    scores -= np.maximum.reduceat(scores, starts)[index]
    exp = np.exp(scores)
    total = np.add.reduceat(exp, starts)
    loss = np.log(total).sum() - scores @ y + .5 * (w @ w)
    return loss, x.T @ (exp / total[index] - y) + w


def fit(data, sizes):
    x = data[:, :3].astype(float)
    x[:, 0] = np.clip(x[:, 0], -200, 200) / 64
    starts = np.cumsum(sizes) - sizes
    index = np.repeat(np.arange(len(sizes)), sizes)
    result = minimize(objective, np.zeros(3), args=(x, data[:, 3], starts, index),
                      jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def coverage(scores, y, sizes):
    # Equal scores share a rank. Count strictly better alternatives.
    targets = scores[y == 1]
    ranks = np.add.reduceat(scores > np.repeat(targets, sizes), np.cumsum(sizes) - sizes)
    return [(ranks < k).mean() for k in (1, 3, 5)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--mini", type=Path, default=Path("quark-mini-bench"))
    ap.add_argument("--net", type=Path, default=Path("nnue/build/mini-bench.raw"))
    args = ap.parse_args()
    train, sizes = collect(args, "train")
    w = fit(train, sizes)
    if w[0] <= 0:
        raise ValueError("Cannot normalize by a nonpositive evaluation weight")
    weights = np.rint(64 * w / w[0]).astype(int)
    weights[0] = 1
    print("Training positions", len(sizes), "coefficients", w, "integer weights", weights)
    for split in ("validation", "test"):
        data, sizes = collect(args, split)
        for name, scores in (("static", data[:, 0]), ("integer", data[:, :3] @ weights)):
            hits = coverage(scores, data[:, 3], sizes)
            print(split, len(sizes), name, "top 1/3/5", *(f"{x:.2%}" for x in hits))


if __name__ == "__main__":
    main()
