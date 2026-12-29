#!/usr/bin/env python3
"""Fit Mini's quiet move prior from root, reply and continuation effort."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path

import chess
import numpy as np
from scipy.optimize import minimize

from mini_teacher import FEATURES, features


def labels(row):
    board = chess.Board(row["fen"])
    _, total, root = row["iterations"][-1]
    yield board, root, total
    # Follow the final root choice, then the reply with most recorded effort.
    # At internal plies only visits of at least 64 nodes are recorded.
    prefix = [next(iter(root))]
    for ply in (2, 3):
        move = chess.Move.from_uci(prefix[-1])
        if not board.is_legal(move):
            return
        board.push(move)
        effort = Counter()
        for visit in row["branches"]:
            if len(visit) == ply + 2 and visit[2:-1] == prefix and visit[-1] != "0000":
                effort[visit[-1]] += visit[1]
        if not effort:
            return
        yield board, effort, sum(effort.values())
        prefix.append(max(effort, key=effort.get))


def extract(task):
    path, cache, replacements = task
    digest = hashlib.sha256(path.read_bytes())
    for i, row in sorted(replacements.items()):
        digest.update(str(i).encode() + row.encode())
    dest = cache / (digest.hexdigest() + ".npz")
    if dest.exists():
        return dest
    codes, targets, sizes, layers = [], [], [], []
    with path.open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if i in replacements:
                deep = json.loads(replacements[i])
                if row["fen"] != deep["fen"] or deep["budget"] <= row["budget"]:
                    raise ValueError("Invalid training override")
                row = deep
            for layer, (board, effort, total) in enumerate(labels(row)):
                quiet = [m for m in board.legal_moves if not m.promotion and not board.is_capture(m)]
                weights = [effort.get(m.uci(), 0) for m in quiet]
                mass = sum(weights)
                if mass < 0.1 * total or sum(w > 0 for w in weights) < 2:
                    continue
                for move, weight in zip(quiet, weights):
                    codes.append(sum(int(bit) << k for k, bit in enumerate(features(board, move))))
                    targets.append(weight / mass)
                sizes.append(len(weights))
                layers.append(layer)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, codes=np.array(codes, np.uint8), targets=np.array(targets, np.float32),
             sizes=np.array(sizes, np.uint16), layers=np.array(layers, np.uint8))
    tmp.replace(dest)
    return dest


class Dataset:
    def __init__(self, files):
        batches = []
        for path in files:
            with np.load(path) as src:
                batches.append(tuple(src[k] for k in ("codes", "targets", "sizes", "layers")))
        self.codes, self.y, sizes, self.layers = map(np.concatenate, zip(*batches))
        self.starts = np.cumsum(sizes, dtype=np.intp) - sizes
        self.group = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        self.features = ((np.arange(2**len(FEATURES))[:, None] >> np.arange(len(FEATURES))) & 1).astype(float)
        # Half weight for each of the two censored internal distributions.
        self.weight = np.where(self.layers == 0, 1., .5)[self.group]

    def logp(self, w):
        z = (self.features @ w)[self.codes]
        return z - np.log(np.add.reduceat(np.exp(z), self.starts))[self.group]

    def loss(self, w):
        logp = self.logp(w)
        grad = np.bincount(self.codes, weights=self.weight * (np.exp(logp) - self.y),
                           minlength=len(self.features))
        return -(self.weight * self.y) @ logp + .5 * w @ w, self.features.T @ grad + w

    def report(self, split, w):
        old = np.array([1.104, -1.284, 1.770, .516, .613])
        for name, params in (("uniform", w * 0), ("sf19", old), ("dev", w)):
            logp = self.logp(params)
            top = logp == np.maximum.reduceat(logp, self.starts)[self.group]
            share = np.add.reduceat(self.y * top, self.starts) / np.add.reduceat(top.astype(int), self.starts)
            ce = -np.add.reduceat(self.y * logp, self.starts)
            for layer in range(3):
                selected = self.layers == layer
                if selected.any():
                    print(split, name, "ply", layer + 1, "samples", selected.sum(),
                          f"share {share[selected].mean():.5f} cross-entropy {ce[selected].mean():.6f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--extra", type=Path, nargs="*", default=[])
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--prepare", action="store_true", help="cache completed shards during generation")
    args = p.parse_args()
    if args.jobs < 1:
        p.error("Expected positive jobs")
    if not args.prepare:
        counts = json.loads((args.data / "counts.json").read_text())
    args.cache.mkdir(parents=True, exist_ok=True)
    overrides = {}
    for path in args.extra:
        with path.open() as src:
            for line in src:
                idx = json.loads(line)["idx"]
                if idx in overrides:
                    raise ValueError(f"Duplicate override {idx}")
                overrides[idx] = line
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("fork")) as pool:
        for name in ("train", "validation", "test"):
            tasks = []
            for path in sorted(args.data.glob(name + "-*.jsonl")):
                start = int(path.stem.split("-")[1])
                sub = {i-start: overrides.pop(i) for i in range(start, start+250)
                       if name == "train" and i in overrides}
                tasks.append((path, args.cache, sub))
            if not args.prepare:
                expected = [f"{name}-{i:05d}.jsonl" for i in range(0, counts[name], 250)]
                if [path.name for path, _, _ in tasks] != expected or not tasks:
                    p.error("Incomplete " + name + " data")
                for path, _, _ in tasks:
                    n = counts[name] - int(path.stem.split("-")[1])
                    if path.read_bytes().count(b"\n") != min(250, n):
                        p.error("Truncated shard " + path.name)
            files = list(pool.map(extract, tasks))
            if args.prepare:
                continue
            ds = Dataset(files)
            if name == "train":
                result = minimize(ds.loss, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B",
                                  bounds=[(-8, 8)] * len(FEATURES))
                if not result.success:
                    raise RuntimeError(result.message)
                w = np.rint(1000 * result.x)
                print(dict(zip(FEATURES, w.astype(int).tolist())))
                w /= 1000
            ds.report(name, w)
    if overrides:
        raise ValueError("Overrides outside training set")


if __name__ == "__main__":
    main()
