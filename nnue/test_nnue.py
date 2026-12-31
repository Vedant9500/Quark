"""Run with python3 nnue/test_nnue.py. No external datasets or GPU needed."""
import itertools
import json
import lzma
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
import train
from dataset import (
    REC_SIZE,
    ShardStreamer,
    ValidationBoards,
    build_feature_luts,
    decode_batch_gpu,
    epoch_paths,
    fen_to_rec_boards,
    load_val_tensor,
)
from export import (
    build_raw_payload,
    candidate_encodings,
    write_meta_header,
    xz_compress,
)
from model import QMAX_MAP, NNUEConfig, TinyNNUE, forward_quantized_np
from pack_mini import LIMIT_BYTES, ROOT, check_meta, engine_source, pack


def records(n):
    raw = np.zeros((n, REC_SIZE), dtype=np.uint8)
    raw[:, 154] = 255
    raw[:, 4], raw[:, 60] = 6, 12
    raw[np.arange(n), np.arange(n) + 8] = 1
    return raw


def decode(raw, half=False, mirror=False):
    stm, ntm, _ = build_feature_luts(half)
    return decode_batch_gpu(torch.from_numpy(raw), torch.from_numpy(stm),
                            torch.from_numpy(ntm), 384 if half else 768, mirror)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        torch.manual_seed(1)

    def test_shard_tails_and_holdout(self):
        rows = records(17)
        rows[7, :64] = rows[0, :64].reshape(8, 8)[:, ::-1].ravel()
        paths = [self.folder / f"train_{i}.bin" for i in range(2)]
        rows[:7].tofile(paths[0])
        rows[7:].tofile(paths[1])
        holdout = ValidationBoards(rows[:1], mirror=True)
        stream = ShardStreamer(paths, 6, chunk_rows=2, holdout=holdout)
        batches = list(stream)
        self.assertEqual([len(x) for x in batches], [6, 6, 3])
        self.assertCountEqual(map(bytes, np.vstack(batches)), map(bytes, np.delete(rows, [0, 7], 0)))
        capped = ShardStreamer(paths, 4, chunk_rows=5, max_rows=19, epochs=2)
        self.assertEqual([len(x) for x in capped], [4, 4, 4, 4, 3])

    def test_mixed_sources_and_folded_holdout(self):
        paths = [f"hf/{i}" for i in range(55)] + [f"av/{i}" for i in range(21)]
        order = epoch_paths(paths, random.Random(42))
        self.assertCountEqual(order, paths)
        self.assertEqual(sum(p.startswith("av/") for p in order[:10]), 3)
        rows = records(8)
        folded = ValidationBoards(rows[:1], mirror=False, half_input=True)
        self.assertEqual(len(folded.exclude(rows)), 6)

    def test_corrupt_inputs(self):
        path = self.folder / "train_0.bin"
        for data in (b"x", bytes([13]) * REC_SIZE, bytes([1]) * REC_SIZE):
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                list(ShardStreamer([path], 2))
            with self.assertRaises(ValueError):
                load_val_tensor(path)

    def test_fen_orientation(self):
        boards, stm = fen_to_rec_boards("4k3/8/8/8/8/8/P7/4K3 b - - 0 1")
        self.assertEqual(stm, 1)
        self.assertEqual(boards[[4, 48, 60]].tolist(), [6, 7, 12])
        with self.assertRaises(ValueError):
            fen_to_rec_boards("4k3/8/8/8/8/8/8/4K4 w")

    def test_filter_and_mirror(self):
        raw = records(7)
        raw[:, 144:146] = np.array([-32768, -10000, 10000, 0, -9999, 9999, 42], "<i2").view("u1").reshape(-1, 2)
        raw[3, 155] = 1
        raw[5, 150] = 1
        raw[6, 151] = 4
        self.assertIsNone(decode(raw[:4]))
        with patch("torch.rand", return_value=torch.zeros(3)):
            stm, ntm, cp, _ = decode(raw, mirror=True)
        self.assertEqual(cp.tolist(), [-9999, 9999, 42])
        for i, square in enumerate((12 ^ 7, 13, 14)):
            self.assertIn(square, stm[i])
            self.assertIn(384 + (square ^ 56), ntm[i])
            self.assertEqual((stm[i] == 768).sum(), 29)

    def test_fused_embedding_gradients(self):
        for half in (True, False):
            m = TinyNNUE(NNUEConfig(hidden=9, half_input=half))
            s, t, _, _ = decode(records(11), half)
            pred = m(s, t)
            w = F.pad(m.quant_ft_weight()[0], (0, 0, 0, 1))
            acc = torch.cat([F.embedding(idx, w).sum(1) + m.ft_bias for idx in (s, t)], 1)
            ref = (acc.clamp(0, 1).square() @ m.out_weight + m.out_bias) * m.cfg.out_scale_cp
            torch.testing.assert_close(pred, ref)
            grads = [torch.autograd.grad(y.sum(), tuple(m.parameters())) for y in (pred, ref)]
            for a, b in zip(*grads):
                torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-5)

    def test_last_checkpoint(self):
        rows = records(12)
        rows[:10].tofile(self.folder / "train_0.bin")
        val = self.folder / "val.bin"
        rows[10:].tofile(val)
        out = self.folder / "net.pt"
        argv = ["train.py", "--data-dirs", str(self.folder), "--val", str(val), "--out", str(out),
                "--positions", "20", "--batch", "4", "--hidden", "8", "--no-mirror"]
        with patch.object(sys, "argv", argv), patch("torch.cuda.is_available", return_value=False):
            train.main()
        saved = torch.load(out, weights_only=True)
        self.assertEqual((saved["step"], saved["seen"], saved["kept"]), (3, 10, 10))
        self.assertEqual(json.loads(out.with_suffix(".log.jsonl").read_text())["step"], 3)
        rows[10:, 155] = 1
        rows[10:].tofile(val)
        with (
            patch.object(sys, "argv", argv),
            patch("torch.cuda.is_available", return_value=False),
            self.assertRaisesRegex(ValueError, "No validation"),
        ):
            train.main()

    def test_bias_only(self):
        m = TinyNNUE(NNUEConfig(hidden=3))
        with torch.no_grad():
            m.out_weight.zero_()
            m.out_bias.fill_(0.25)
        s, t, _, _ = decode(records(2))
        np.testing.assert_array_equal(forward_quantized_np(m.export_quantized(), s.numpy(), t.numpy()), [100, 100])

    def test_cpp_parity(self):
        exe = self.folder / "parity"
        subprocess.run(["g++", "-std=c++23", "-O2", ROOT / "nnue/test_eval.cpp", "-o", exe], check=True)
        raw = records(4)
        placement = "r3k2r/pp3ppp/2n5/2P1p3/1B1Q4/5N2/PP4PP/4K2R"
        for i, side in enumerate("wb"):
            raw[i, :64], _ = fen_to_rec_boards(f"{placement} {side} - - 0 1")
        raw[2, :64], _ = fen_to_rec_boards("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        net = self.folder / "net.raw"
        for quant in QMAX_MAP:
            for half in (False, True):
                for hybrid in (False, True):
                    cfg = NNUEConfig(hidden=13, quant=quant, half_input=half,
                                     hybrid=hybrid, per_neuron_scale=not half)
                    model = TinyNNUE(cfg)
                    with torch.no_grad():
                        model.ft_bias.normal_(0.2, 0.1)
                        model.out_bias.fill_(-0.15)
                        if hybrid:
                            model.base_half.add_(torch.randn_like(model.base_half) * 0.05)
                    blob = model.export_quantized()
                    s, t, _, _ = decode(raw, half)
                    expected = forward_quantized_np(blob, s.numpy(), t.numpy())
                    for enc in candidate_encodings(blob):
                        with self.subTest(cfg=cfg, encoding=enc):
                            net.write_bytes(build_raw_payload(blob, enc))
                            out = subprocess.check_output([exe, net], input=raw[:, :64].tobytes())
                            np.testing.assert_array_equal(np.frombuffer(out, "<i4"), expected)
        for buckets in (1, 8):
            cfg = NNUEConfig(hidden=17, quant="int4", l1=12, out_buckets=buckets)
            model = TinyNNUE(cfg)
            with torch.no_grad():
                model.ft_bias.normal_(0.1, 0.1)
                model.l1_bias.normal_(0.05, 0.1)
                model.out_bias.normal_(0.0, 0.15)
            blob = model.export_quantized()
            s, t, _, _ = decode(raw, False)
            expected = forward_quantized_np(blob, s.numpy(), t.numpy())
            for enc in candidate_encodings(blob):
                with self.subTest(cfg=cfg, encoding=enc):
                    net.write_bytes(build_raw_payload(blob, enc))
                    out = subprocess.check_output([exe, net], input=raw[:, :64].tobytes())
                    np.testing.assert_array_equal(np.frombuffer(out, "<i4"), expected)

    def test_bundled_mini_metadata(self):
        folder = ROOT / "nnue/mini"
        net = (folder / "mini_net.bin").read_bytes()
        meta = (folder / "mini_meta.h").read_text()
        self.assertEqual(check_meta(net, meta), (96, 10, 8, 16, 8))
        with self.assertRaisesRegex(ValueError, "Threat feature metadata"):
            check_meta(net, meta.replace("NNUE_THREATS 1", "NNUE_THREATS 0"))
        with self.assertRaisesRegex(ValueError, "payload size"):
            check_meta(xz_compress(lzma.decompress(net)[:-1]), meta)

    def test_tuned_mini_metadata(self):
        folder = ROOT / "nnue/mini/avonly"
        net = (folder / "mini_net.bin").read_bytes()
        meta = (folder / "mini_meta.h").read_text()
        self.assertEqual(check_meta(net, meta), (128, 10, 8, 16, 8))
        for mismatch in (meta.replace("#define NNUE_EXT_DIV 2", ""),
                         meta.replace("NNUE_EXT_DIV 2", "NNUE_EXT_DIV 1"),
                         meta + "\n#define NNUE_THREAT_ROWS 48\n"):
            with self.assertRaisesRegex(ValueError, "Threat scale"):
                check_meta(net, mismatch)
        with self.assertRaisesRegex(ValueError, "pairwise"):
            check_meta(net, meta + "\n#define NNUE_PAIRWISE 1\n")
        raw = bytearray(lzma.decompress(net))
        raw[5] |= 16  # A network cannot specify both divisor flags.
        with self.assertRaisesRegex(ValueError, "Threat scale"):
            check_meta(xz_compress(raw), meta)

    def test_native_mini_parity(self):
        # Exercise the fixed-width path with unsigned scales on both sides
        # of 32768 and activations that saturate at either end.
        cfg = NNUEConfig(hidden=96, quant="int4", l1=16, out_buckets=8)
        model = TinyNNUE(cfg)
        with torch.no_grad():
            model.ft_bias.uniform_(-0.3, 1.3)
            model.l1_bias.uniform_(0.0, 0.5)
        blob = model.export_quantized()
        blob["s_q"][:] = np.linspace(1, 65535, 96, dtype=np.uint16)
        payload = build_raw_payload(blob, 8)
        net, meta, exe = (self.folder / name for name in ("net.raw", "meta.h", "native"))
        net.write_bytes(payload)
        write_meta_header(meta, blob, 8, len(xz_compress(payload)), len(payload))
        subprocess.run(["g++", "-std=c++23", "-O3", "-march=native", "-include", meta,
                        ROOT / "nnue/test_eval.cpp", "-o", exe], check=True)
        raw = records(24)
        for i, row in enumerate(raw):
            row[8:8+i+1] = np.arange(i + 1) % 5 + 1
        s, t, _, _ = decode(raw)
        expected = forward_quantized_np(blob, s.numpy(), t.numpy())
        out = subprocess.check_output([exe, net], input=raw[:, :64].tobytes())
        np.testing.assert_array_equal(np.frombuffer(out, "<i4"), expected)

    def test_launcher(self):
        blob = TinyNNUE(NNUEConfig(hidden=16, hybrid=True)).export_quantized()
        raw = build_raw_payload(blob, 3)
        net = xz_compress(raw)
        meta = self.folder / "meta.h"
        write_meta_header(meta, blob, 3, len(net), len(raw))
        source = engine_source()
        with self.assertRaises(ValueError):
            pack(net, "", source)
        data, _, _ = pack(net, meta.read_text(), source)
        self.assertLessEqual(len(data), LIMIT_BYTES)
        exe = self.folder / "mini engine"
        exe.write_bytes(data)
        exe.chmod(0o700)
        commands = (
            "uci\nisready\nucinewgame\nposition startpos moves e2e4 d7d5 e4d5\n"
            "go binc 10 winc 5 btime 500 wtime 1000\n"
            "position startpos moves e2e4 d7d5 e4d5 d8d5\ngo wtime 500 btime 500\n"
            "ucinewgame\nposition startpos\ngo wtime 500 btime 500\nquit\n"
        )
        output = subprocess.check_output([exe], input=commands, text=True, timeout=60)
        self.assertIn("readyok", output)
        searches = output.split("bestmove ")
        self.assertEqual(len(searches), 4)
        for info, response in itertools.pairwise(searches):
            self.assertRegex(response, r"^[a-h][1-8][a-h][1-8]")
            self.assertEqual(info.split()[-1], response.split()[0])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
