#!/usr/bin/env python3
"""Alternate engine runs and report median single-thread bench throughput."""

import argparse
import statistics
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engines", nargs="+", help="paths to binaries supporting the Quark bench command")
    parser.add_argument("--runs", type=int, default=6, help="runs per engine")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    samples = {engine: [] for engine in args.engines}
    nodes = {}
    for run in range(args.runs):
        order = args.engines if run % 2 == 0 else reversed(args.engines)
        for engine in order:
            output = subprocess.check_output([engine, "bench"], text=True)
            result = output.strip().splitlines()[-1]
            count, _, nps, _ = result.split()
            print(engine, result, flush=True)
            if nodes.setdefault(engine, int(count)) != int(count):
                raise SystemExit(f"{engine} changed node counts across runs")
            samples[engine].append(int(nps))

    reference = statistics.median(samples[args.engines[0]])
    for engine, speeds in samples.items():
        median = statistics.median(speeds)
        print(f"{engine}  {nodes[engine]:,} nodes  {median:,.0f} median nps  "
              f"{median / reference - 1:+.1%}")
    if len(set(nodes.values())) > 1:
        print("Node counts differ across builds. These runs cover different search trees.")


if __name__ == "__main__":
    main()
