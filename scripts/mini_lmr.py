#!/usr/bin/env python3
"""Estimate how often a reduced quiet move that failed low is Stockfish's choice."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import minimize

FEATURES = ("bias", "safe", "check", "escape", "log2_effort", "depth")


def parse(output, targets):
    rows = []
    completed = set()
    for line in output.splitlines():
        if not line.startswith("lmr "):
            index, depth, nodes, score, best = line.split()
            completed.add(int(index))
            continue
        _, index, depth, move, safe, check, escape, effort, nodes, reduction, gap = line.split()
        effort, nodes = int(effort), int(nodes)
        if not (0 <= effort <= nodes and int(reduction) >= 2 and int(gap) >= 0):
            raise ValueError(f"Invalid reduction trace {line}")
        rows.append((move == targets[int(index)], int(safe), int(check), int(escape),
                     effort, nodes, int(depth)))
    if completed != set(range(len(targets))):
        raise ValueError("Missing Mini search results")
    return np.asarray(rows, dtype=np.int64).reshape(-1, 7)


def collect(args, split, count):
    env = os.environ.copy()
    env.setdefault("QUARK_NET", "nnue/build/mini-bench.raw")

    def batch(start):
        with (args.data / f"{split}-{start:05d}.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream][:count-start]
        if len(rows) != min(count-start, 250):
            raise ValueError("Incomplete trace shard")
        targets = [next(iter(row["iterations"][-1][2])) for row in rows]
        output = subprocess.check_output(
            [args.mini, "profile", str(args.nodes), "reductions"], text=True, env=env,
            input="".join(row["fen"] + "\n" for row in rows),
        )
        return parse(output, targets)

    with ThreadPoolExecutor(args.jobs) as pool:
        return np.concatenate(list(pool.map(batch, range(0, count, 250))))


def design(data):
    target, safe, check, escape, effort, nodes, depth = data.T
    return np.column_stack((np.ones(len(data)), safe, check, escape, np.log2(1 + effort), depth))


def fit(data):
    x = design(data)
    y = data[:, 0].astype(float)

    def objective(w):
        z = x @ w
        p = np.exp(-np.logaddexp(0, -z))
        return np.logaddexp(0, z).sum() - y @ z + .5 * w @ w, x.T @ (p - y) + w

    result = minimize(objective, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def packed_rule(data):
    # Mirror QUARK_LMR, including the integer approximation of the logarithm.
    _, safe, check, escape, effort, _, depth = data.T
    width = np.frexp(effort)[1]
    return 21 * safe + 10 * check + 6 * escape + 5 * width - 2 * depth >= 31


def report(data, weights):
    target, safe, check, escape, effort, nodes, depth = data.T
    for name, mask in (
        ("all", np.ones(len(data), dtype=bool)),
        ("unsafe", safe == 0),
        ("safe", safe == 1),
        ("over 1% effort", 100 * effort > nodes),
        ("model log odds >= -4", design(data) @ weights >= -4),
        ("packed model", packed_rule(data)),
    ):
        hits = target[mask].sum()
        print(f"{name:24s} {mask.sum():8d} probes  {hits:6d} hits  "
              f"precision {hits / max(mask.sum(), 1):.2%}  recall {hits / max(target.sum(), 1):.2%}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="directory of mini_generate.py shards")
    p.add_argument("--mini", default="./quark-mini-bench")
    p.add_argument("--train", type=int, default=8000)
    p.add_argument("--validation", type=int, default=2000)
    p.add_argument("--nodes", type=int, default=16000)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if min(args.train, args.validation, args.nodes, args.jobs) < 1:
        p.error("Counts, nodes and jobs must be positive")
    train = collect(args, "train", args.train)
    if not len(train) or not train[:, 0].any():
        p.error("No labeled reductions. Rebuild mini-bench and check the node limit.")
    weights = fit(train)
    print(len(train), "training probes", dict(zip(FEATURES, weights.round(4).tolist())))
    validation = collect(args, "validation", args.validation)
    if not len(validation):
        p.error("No validation probes")
    report(validation, weights)


if __name__ == "__main__":
    main()
