#!/usr/bin/env python3
"""Compare UCI depth and reported NPS at equal time, alternating search order."""

import argparse
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
import statistics


async def request(engine, commands, end):
    engine.stdin.write((commands + "\n").encode())
    info = None
    while line := await engine.stdout.readline():
        fields = line.decode().split()
        if fields[:2] == ["info", "depth"] and "lowerbound" not in fields and "upperbound" not in fields:
            info = fields
        if fields and fields[0] == end:
            return info
    raise RuntimeError(f"Engine closed before {end}")


@asynccontextmanager
async def start(path, threads):
    engine = await asyncio.create_subprocess_exec(
        path, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        await asyncio.wait_for(request(engine, "uci", "uciok"), 10)
        options = f"setoption name Threads value {threads}\nsetoption name Hash value 16"
        await asyncio.wait_for(request(engine, options + "\nisready", "readyok"), 10)
        await asyncio.wait_for(request(engine, "position startpos\ngo depth 5", "bestmove"), 10)
        yield engine
    finally:
        if engine.returncode is None:
            engine.stdin.write(b"quit\n")
            try:
                await asyncio.wait_for(engine.communicate(), 5)
            except asyncio.TimeoutError:
                engine.kill()
                await engine.wait()


async def compare(args, positions):
    results = {(path, t): [] for t in args.threads for path in [args.engine, *args.compare]}
    async with AsyncExitStack() as stack:
        engines = {key: await stack.enter_async_context(start(*key)) for key in results}
        for i, fen in enumerate(positions):
            for key in (reversed(engines) if i % 2 else engines):
                engine = engines[key]
                setup = f"ucinewgame\nposition fen {fen}\nisready"
                await asyncio.wait_for(request(engine, setup, "readyok"), 10)
                search = request(engine, f"go movetime {args.ms}", "bestmove")
                info = await asyncio.wait_for(search, args.ms / 1000 + 10)
                if not info or "nps" not in info:
                    raise RuntimeError(f"No usable iteration from {key} for {fen}")
                results[key].append((int(info[2]), int(info[info.index("nps") + 1])))

    print(f"{len(positions)} positions, {args.ms} ms per move, 16 MiB hash")
    for (path, t), rows in results.items():
        depth, nps = zip(*rows)
        print(f"{path}  Threads {t:3}  {statistics.mean(depth):5.2f} mean depth  "
              f"{statistics.mean(nps):12,.0f} mean NPS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("positions", type=Path, help="one FEN per line")
    parser.add_argument("--compare", nargs="+", default=[], help="additional UCI engine paths")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--ms", type=int, default=100)
    args = parser.parse_args()
    positions = [s.strip() for s in args.positions.read_text().splitlines() if s.strip()]
    if not positions or args.ms < 1 or any(t < 1 or t > 128 for t in args.threads):
        parser.error("provide positions, positive move time and thread counts from 1 to 128")
    asyncio.run(compare(args, positions))
