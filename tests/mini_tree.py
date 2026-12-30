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
from mini_lmr import packed_rule, parse
import mini_pruning
import mini_root


def trace():
    moves = {"e2e4": 600, "d2d4": 400}
    return dict(fen=chess.STARTING_FEN, budget=1000,
                iterations=[[d, 1000, moves] for d in range(1, 4)],
                branches=[[2, 64, "e2e4", "e7e5"], [3, 120, "e2e4", "e7e5"],
                          [3, 128, "e2e4", "c7c5"], [3, 300, "d2d4", "d7d5"],
                          [3, 80, "e2e4", "e7e5", "g1f3"],
                          [3, 160, "e2e4", "e7e5", "f1c4"]])


class MiniTreeTest(unittest.TestCase):
    def test_root_ranking_groups_and_gradient(self):
        rows = ["0 e2e4 5 1 0", "0 g1f3 5 1 0", "0 d2d4 -8 0 0",
                "1 b1c3 9 1 0", "1 g1f3 4 0 1", "1 e2e3 6 0 0"]
        self.assertEqual(list(mini_root.groups(rows, ["e4d5", "e4d5"])), [])
        with self.assertRaises(ValueError):
            list(mini_root.groups(rows + rows[:1], ["e2e4", "g1f3"]))
        data = np.concatenate(list(mini_root.groups(rows, ["e2e4", "g1f3"])))
        x, y = data[:, :3], data[:, 3]
        self.assertEqual(mini_root.coverage(x[:, 0], y, np.array([3, 3])), [.5, 1, 1])
        w = np.array([.02, .2, .1])
        args = x, y, np.array([0, 3]), np.repeat([0, 1], 3)
        _, grad = mini_root.objective(w, *args)
        for delta, g in zip(np.eye(3) * 1e-5, grad):
            estimate = (mini_root.objective(w + delta, *args)[0] -
                        mini_root.objective(w - delta, *args)[0]) / 2e-5
            self.assertAlmostEqual(g, estimate, places=6)

    def test_reduced_probe_and_integer_boundary(self):
        # A safe escape at depth eight needs four bits of prior effort.
        output = """0 1 25 4 e2e4
lmr 0 8 g1f3 1 0 1 7 2200 2 30
lmr 0 8 b1c3 1 0 1 8 2300 3 0
"""
        rows = parse(output, ["g1f3"])
        self.assertEqual(rows[:, 0].tolist(), [1, 0])
        self.assertEqual(packed_rule(rows).tolist(), [False, True])
        with self.assertRaises(ValueError):
            parse(output, ["g1f3", "d2d4"])
        with self.assertRaises(ValueError):
            parse(output.replace("7 2200", "2201 2200"), ["g1f3"])

    def test_pruning_features_exclude_results(self):
        data = {key: np.zeros(2, dtype=np.int32) for key in mini_pruning.COLUMNS}
        data["safe"][:] = 1
        data["quiet"][:] = 2
        data["depth"][:] = 3
        data["history"][:] = -155
        data["check"][1] = 1
        data["eval_gap"][:] = -100
        x = mini_pruning.design(data)
        for name in ("deep_margin", "spent", "probe_margin", "cutoff", "normal_margin"):
            data[name][:] = [100, -200]
        np.testing.assert_array_equal(x, mini_pruning.design(data))
        self.assertEqual(mini_pruning.margin_score(data).tolist(), [-164, -73])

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
