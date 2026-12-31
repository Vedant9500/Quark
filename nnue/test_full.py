"""CPU regression tests for Full training and export, independent of the training corpus."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from export_full import rebase_i4
from train_full import FullNNUE, byte_product, clip_qa, epoch_plan, load_window, warm_start


class FullTests(unittest.TestCase):
    def test_mixed_epoch(self):
        with TemporaryDirectory() as tmp:
            files = []
            expected = []
            for i, count in enumerate((11, 19, 23)):
                directory = Path(tmp) / ("av" if i < 2 else "ltb")
                directory.mkdir(exist_ok=True)
                path = directory / f"{i}.part"
                raw = np.zeros((count, 35), dtype="<u2")
                raw[:, 0] = 100 * i + np.arange(count)
                raw.tofile(path)
                ext = raw[:, 0].astype("<u4" if i == 2 else "<u2")
                ext.tofile(str(path) + (".ext4" if i == 2 else ".ext"))
                for _ in range(2 if i == 2 else 1):
                    files.append(path)
                    expected.extend(raw[:, 0].tolist())
            seen = []
            for window in epoch_plan(files, np.random.default_rng(0), True):
                cp, _, _, flags = load_window(window)
                np.testing.assert_array_equal(flags >> 16, cp)
                self.assertIn(int((cp >= 200).sum()), (11, 12))
                seen.extend(cp.tolist())
            self.assertCountEqual(seen, expected)

    def test_rebase(self):
        rng = np.random.default_rng(11)
        base = rng.integers(-8, 8, (768, 64), dtype=np.int8)
        delta = rng.integers(-8, 8, (4, 768, 64), dtype=np.int8)
        for anchor in range(4):
            w, d = rebase_i4(base, delta, anchor)
            for table in (w, d):
                self.assertGreaterEqual(table.min(), -8)
                self.assertLessEqual(table.max(), 7)
            np.testing.assert_array_equal(w.astype(np.int16) + d, base.astype(np.int16) + delta)

    def test_activation_edges(self):
        x = torch.arange(257)
        expected = ((x[:, None] * x) >> 8).clamp(max=255)
        self.assertTrue(torch.equal(byte_product(x[:, None].float(), x.float()), expected))
        self.assertEqual(clip_qa(torch.tensor([-0.5, 0.5, 2.5, 255.5, 260.0])).tolist(),
                         [0, 1, 3, 256, 256])

    def test_widen(self):
        torch.manual_seed(7)
        opts = dict(king_buckets=2, threats=32, ext_div=2, l1=32, l2=32,
                    ft_qmax=7, delta_qmax=3, l1_qmax=7, l2_qmax=7, pairwise=True,
                    learn_scale=True, runtime_qat=True)
        src = FullNNUE(hidden=128, **opts)
        with torch.no_grad():
            src.ft_delta.uniform_(-0.1, 0.1)
            src.ext_weight.uniform_(-0.1, 0.1)
            src.enable_qat_smooth()
        n = 64
        indices = torch.stack([torch.randperm(768)[:32] for _ in range(n)])
        indices[:, 21:] = 768
        bits = torch.randint(2, (n, 32)).float()
        x = (indices, indices.flip(0), torch.arange(n) % 2, torch.arange(n) // 32,
             torch.arange(n) % 16, bits, bits.flip(0))
        checkpoint = dict(config=dict(hidden=128, **opts), state_dict=src.state_dict())
        expected = src(*x).detach()
        self.assertGreater(expected.std().item(), 0)
        for h in (128, 192, 256):
            dst = FullNNUE(hidden=h, **opts)
            warm_start(dst, checkpoint)
            actual = dst(*x)
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            actual.square().mean().backward()
            for p in dst.parameters():
                self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())


if __name__ == "__main__":
    unittest.main()
