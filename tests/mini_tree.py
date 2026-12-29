"""Offline checks for Stockfish branch supervision. No engine binary required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mini_fit_tree import Dataset, extract
from mini_refine import stable


def trace():
    moves = {"e2e4": 600, "d2d4": 400}
    return dict(fen=chess.STARTING_FEN, budget=1000,
                iterations=[[d, 1000, moves] for d in range(1, 4)],
                branches=[[2, 64, "e2e4", "e7e5"], [3, 120, "e2e4", "e7e5"],
                          [3, 128, "e2e4", "c7c5"], [3, 300, "d2d4", "d7d5"],
                          [3, 80, "e2e4", "e7e5", "g1f3"],
                          [3, 160, "e2e4", "e7e5", "f1c4"]])


class MiniTreeTest(unittest.TestCase):
    def test_stability_uses_pv_and_effort(self):
        row = trace()
        self.assertTrue(stable(row))
        row["iterations"][0][2] = {"d2d4": 501, "e2e4": 499}
        self.assertFalse(stable(row))
        self.assertFalse(stable(dict(row, iterations=row["iterations"][1:])))
        row = trace()
        row["iterations"][-1][2] = {"e2e4": 599, "d2d4": 401}
        self.assertFalse(stable(row))

    def test_fit_uses_distinct_distributions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(json.dumps(trace()) + "\n")
            ds = Dataset([extract((path, Path(tmp), {}))])
            self.assertEqual(ds.layers.tolist(), [0, 1, 2])
            np.testing.assert_allclose(np.add.reduceat(ds.y, ds.starts), 1)
            np.testing.assert_allclose(np.maximum.reduceat(ds.y, ds.starts), [.6, 184/312, 2/3])
            w = np.arange(5) * .1
            _, grad = ds.loss(w)
            for delta, g in zip(np.eye(5)*1e-5, grad):
                estimate = (ds.loss(w+delta)[0] - ds.loss(w-delta)[0]) / 2e-5
                self.assertAlmostEqual(estimate, g, places=6)
            with self.assertRaises(ValueError):
                extract((path, Path(tmp), {0: json.dumps(trace())}))


if __name__ == "__main__":
    unittest.main()
