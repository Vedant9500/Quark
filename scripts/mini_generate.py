#!/usr/bin/env python3
"""Generate resumable Stockfish branch traces from mini_positions.py splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

from mini_teacher import trace_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("positions", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--nodes", type=int, default=40000)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    if args.nodes < 1 or args.jobs < 1:
        parser.error("Expected positive nodes and jobs")
    args.out.mkdir(parents=True, exist_ok=True)
    splits = ["train", "validation", "test"]
    inputs = [args.positions / (name + ".jsonl") for name in splits]
    config = {"nodes": args.nodes, "replies": True, "sha256": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.engine, *inputs]}}
    manifest = args.out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        parser.error("Resume needs identical inputs, node limit and engine")
    manifest.write_text(json.dumps(config, indent=2) + "\n")
    pending = []
    total = 0
    for name, path in zip(splits, inputs):
        rows = list(map(json.loads, path.read_text().splitlines()))
        total += len(rows)
        for i in range(0, len(rows), 250):
            shard = args.out / f"{name}-{i:05d}.jsonl"
            if not shard.exists():
                pending.append((shard, rows[i:i+250]))
    start = time.monotonic()
    def worker(tasks):
        if not tasks:
            return 0
        fens = (meta["fen"] for _, rows in tasks for meta in rows)
        traces = trace_batch(args.engine.resolve(), fens, args.nodes, True)
        count = 0
        try:
            for path, rows in tasks:
                tmp = path.with_suffix(".tmp")
                with tmp.open("w") as out:
                    for meta in rows:
                        trace = next(traces)
                        assert trace["fen"] == meta["fen"]
                        print(json.dumps({**meta, **trace}, separators=(",", ":")), file=out)
                        count += 1
                tmp.replace(path)
                print(path.name, round(time.monotonic()-start, 1), flush=True)
        finally:
            traces.close()
        return count
    with ThreadPoolExecutor(args.jobs) as pool:
        generated = sum(pool.map(worker, [pending[i::args.jobs] for i in range(args.jobs)]))
    counts = {p.stem: len(p.read_text().splitlines()) for p in inputs}
    (args.out / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print("Generated", generated, "total", total, "elapsed", round(time.monotonic()-start, 1))


if __name__ == "__main__":
    main()
