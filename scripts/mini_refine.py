#!/usr/bin/env python3
"""Spend a second, larger Stockfish budget on uncertain training positions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from mini_teacher import trace_batch


def stable(row):
    last = row["iterations"][-3:]
    _, nodes, effort = last[-1]
    best = next(iter(effort))
    return (len(last) == 3 and effort[best] >= 0.6 * nodes
            and all(next(iter(moves)) == best for _, _, moves in last))


def candidates(data, skip, count):
    index = 0
    for shard in sorted(data.glob("train-*.jsonl")):
        if shard.stem != f"train-{index:05d}":
            raise ValueError("Missing training shard")
        with shard.open() as src:
            for line in src:
                row = json.loads(line)
                if index >= skip and not stable(row):
                    yield index, row
                    count -= 1
                    if not count:
                        return
                index += 1
    raise ValueError("Insufficient unstable training positions")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--skip", type=int, default=1000, help="leave calibration rows alone")
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--nodes", type=int, default=160000)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    if min(args.jobs, args.count) < 1 or args.skip < 0 or args.nodes <= manifest["nodes"]:
        p.error("Expected positive jobs, count, a nonnegative skip and a larger budget")
    if manifest["sha256"][args.engine.name] != hashlib.sha256(args.engine.read_bytes()).hexdigest():
        p.error("Teacher binary differs from the original")
    rows = list(candidates(args.data, args.skip, args.count))
    args.out.mkdir(parents=True, exist_ok=False)

    def worker(j):
        batch = rows[j::args.jobs]
        trace = trace_batch(args.engine.resolve(), (r["fen"] for _, r in batch), args.nodes, True)
        path = args.out / f"train-{j}.jsonl"
        with path.with_suffix(".tmp").open("w") as out:
            for (idx, row), deep in zip(batch, trace, strict=True):
                if [it for it in deep["iterations"] if it[1] <= row["budget"]] != row["iterations"]:
                    raise ValueError(f"Search changed before the original limit at {idx}")
                print(json.dumps({**row, **deep, "idx": idx}, separators=(",", ":")), file=out)
        path.with_suffix(".tmp").replace(path)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(worker, range(args.jobs)))


if __name__ == "__main__":
    main()
