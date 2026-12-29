#!/usr/bin/env python3
"""Split Quark self-play by opening and sample separated positions per game."""

import argparse
import hashlib
import json
import multiprocessing
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess.pgn


def sample(path):
    result = []
    with path.open() as games:
        while game := chess.pgn.read_game(games):
            if game.errors:
                raise ValueError(f"Invalid game in {path}")
            moves = list(game.mainline_moves())
            if len(moves) < 26:
                continue
            line = " ".join(m.uci() for m in moves)
            game_id = hashlib.sha256(line.encode()).hexdigest()[:24]
            opening = hashlib.sha256(" ".join(line.split()[:16]).encode()).hexdigest()[:24]
            rng = random.Random(game_id)
            # Sample across the whole game, including checks and endgames.
            candidates = list(range(20, min(len(moves) - 3, 150)))
            rng.shuffle(candidates)
            plies = []
            for ply in candidates:
                if all(abs(ply - p) >= 9 for p in plies):
                    plies.append(ply)
                if len(plies) == 5:
                    break
            if not plies:
                continue
            board = game.board()
            for ply, move in enumerate(moves[:max(plies) + 1]):
                if ply in plies and board.halfmove_clock < 90 and board.legal_moves.count() >= 3:
                    result.append((opening, game_id, ply, board.fen()))
                board.push(move)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pgn", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--counts", nargs=3, type=int, default=(50000, 5000, 5000))
    args = p.parse_args()
    seen = set()
    splits = {k: [] for k in ("train", "validation", "test")}
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("fork")) as pool:
        for path, rows in zip(args.pgn, pool.map(sample, args.pgn)):
            for opening, game_id, ply, fen in rows:
                key = " ".join(fen.split()[:4])
                if key in seen:
                    continue
                seen.add(key)
                bucket = int(opening, 16) % 12
                split = "test" if bucket == 0 else "validation" if bucket == 1 else "train"
                splits[split].append(dict(opening=opening, game=game_id, source=str(path), ply=ply, fen=fen))
            print(path, *map(len, splits.values()), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for (name, rows), count in zip(splits.items(), args.counts):
        if not 0 < count <= len(rows):
            raise ValueError(f"{name} has {len(rows)} positions, requested {count}")
        selected = random.Random(20261229).sample(rows, count)
        with (args.out / (name + ".jsonl")).open("w") as out:
            for record in selected:
                print(json.dumps(record, separators=(",", ":")), file=out)
        print(name, count, "games", len(Counter(r['game'] for r in selected)))


if __name__ == "__main__":
    main()
