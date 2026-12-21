"""Streaming binary loader for 160-byte REC_DT_V2 chess shards.

Reads pre-shuffled Stockfish-labeled positions from `/mnt/games/lily_v4flash/`
(e.g., `shards-hf-mpv3-110m` with 110M rows and `shards-av-full` with 40.7M rows)
and yields compact GPU/CPU batches of sparse piece-square indices for both the
side-to-move (STM) and opponent (NTM) perspectives.

REC_DT_V2 layout (160 bytes):
  boards[0:64]   uint8  0=empty, 1..6=STM PNBRQK, 7..12=NTM pnbrqk (a1=0..h8=63)
  v_cp[144:146]  int16  Stockfish centipawn score from STM perspective
  aux[150:154]   uint8  [castle(0..15), ep_eff(0..8), ...]
  wdl_game[154]  uint8  0=L, 1=D, 2=W, 255=missing
  flags[155]     uint8  bit0=is_check, bit1=opp_has_check_reply, bit2=best_gives_check
"""
from __future__ import annotations

import glob
import os
import queue
import random
import threading
from collections.abc import Iterator

import numpy as np
import torch

REC_SIZE = 160
DEFAULT_TRAIN_DIRS = (
    "/mnt/games/lily_v4flash/shards-hf-mpv3-110m",
    "/mnt/games/lily_v4flash/shards-av-full",
)
DEFAULT_VAL_PATH = "/mnt/games/lily_v4flash/shards-hf-mpv3-110m/val.bin"

# Precomputed LUT: piece token (0..12) x square (0..63) -> (stm_feat, ntm_feat)
# Sentinel index = num_inputs (maps to a zero-weight padding slot in EmbeddingBag).
def build_feature_luts(half_input: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (stm_lut, ntm_lut, mir_sq) as int64 NumPy arrays.

    stm_lut[p, sq] and ntm_lut[p, sq] map board token `p` (0..12) on square `sq` (0..63)
    to the feature index in [0, num_inputs), or num_inputs for empty square (p == 0).
    """
    num_inputs = 384 if half_input else 768
    stm_lut = np.full((13, 64), num_inputs, dtype=np.int64)
    ntm_lut = np.full((13, 64), num_inputs, dtype=np.int64)
    for p in range(1, 13):
        is_them = 1 if p >= 7 else 0
        ptype = (p - 7) if is_them else (p - 1)
        for sq in range(64):
            sq_ntm = sq ^ 56
            if half_input:
                f = sq & 7
                mf = f if f <= 3 else 7 - f
                s_stm = (sq >> 3) * 4 + mf
                s_ntm = (sq_ntm >> 3) * 4 + mf
                stride = 32
                color_stride = 192
            else:
                s_stm = sq
                s_ntm = sq_ntm
                stride = 64
                color_stride = 384
            stm_lut[p, sq] = is_them * color_stride + ptype * stride + s_stm
            ntm_lut[p, sq] = (1 - is_them) * color_stride + ptype * stride + s_ntm
    mir_sq = np.array([sq ^ 7 for sq in range(64)], dtype=np.int64)
    return stm_lut, ntm_lut, mir_sq


def list_train_shards(dirs: list[str] | tuple[str, ...]) -> list[str]:
    files: list[str] = []
    for d in dirs:
        found = sorted(glob.glob(os.path.join(d, "train_*.bin")))
        if not found:
            raise FileNotFoundError(f"No train_*.bin shards found in {d}")
        files.extend(found)
    return files


def shard_rows(path: str) -> int:
    rows, remainder = divmod(os.path.getsize(path), REC_SIZE)
    if remainder:
        raise ValueError(f"{path}: incomplete {REC_SIZE}-byte record")
    return rows


def epoch_paths(paths: list[str], rng: random.Random) -> list[str]:
    # Keep short runs representative of each source. With a global shuffle,
    # seed 42 gave the first 20M positions exclusively to the HF source.
    groups = {}
    for path in paths:
        groups.setdefault(os.path.dirname(path), []).append(path)
    ordered = []
    for group in groups.values():
        rng.shuffle(group)
        for i, path in enumerate(group):
            ordered.append(((i + 0.5) / len(group), path))
    ordered.sort(key=lambda item: item[0])
    return [path for _, path in ordered]


class ValidationBoards:
    """Match the network's board features independently of auxiliary bytes."""

    def __init__(self, raw: np.ndarray, mirror: bool, half_input: bool = False):
        self.half_input = half_input
        boards = raw[:, :64]
        self.keys = set(self._keys(boards))
        if mirror and not half_input:
            mirrored = boards.reshape(-1, 8, 8)[:, :, ::-1].reshape(-1, 64)
            self.keys.update(self._keys(mirrored))

    def _keys(self, boards: np.ndarray) -> list[bytes]:
        if self.half_input:
            # Each mirrored square pair is independently interchangeable.
            ranks = boards.reshape(-1, 8, 8)
            left, right = ranks[:, :, :4], ranks[:, :, :3:-1]
            boards = np.concatenate((np.minimum(left, right), np.maximum(left, right)), axis=2)
        return np.ascontiguousarray(boards).reshape(-1, 64).view("V64").ravel().tolist()

    def exclude(self, raw: np.ndarray) -> np.ndarray:
        keys = self._keys(raw[:, :64])
        blocked = np.fromiter(map(self.keys.__contains__, keys), bool, len(keys))
        return raw[~blocked] if blocked.any() else raw


def check_boards(raw: np.ndarray, path: str):
    boards = raw[:, :64]
    if np.any(boards > 12) or np.any(np.count_nonzero(boards, axis=1) > 32):
        raise ValueError(f"{path}: invalid piece token or more than 32 pieces")


def decode_batch_gpu(
    raw: torch.Tensor,
    stm_lut_t: torch.Tensor,
    ntm_lut_t: torch.Tensor,
    num_inputs: int,
    mirror_aug: bool = True,
    max_cp: int = 10000,
    skip_checks: bool = True,
    max_pieces: int = 32,
    tactical_filter: str = "none",
    return_quiet: bool = False,
) -> tuple[torch.Tensor, ...] | None:
    """Decode a `(B, 160)` uint8 tensor on GPU into `(stm_idx, ntm_idx, v_cp, wdl_game[, is_quiet])`.

    Returns `stm_idx` and `ntm_idx` of shape `(B', max_pieces)` (padded with `num_inputs`).
    REC_DT_V2 move bytes [96:98] encode best move `m0`: `to = m0 & 63`, `from = (m0 >> 6) & 63`.
    `tactical_filter`: "none" | "quiet" (skip cap/ep/promo) | "quiet_strict" (+ skip best_gives_check).
    """
    # Widen before abs: abs(int16(-32768)) wraps and admits CP_PAD.
    v_cp = raw[:, 144:146].contiguous().view(torch.int16).squeeze(1).int()
    keep = v_cp.abs() < max_cp
    if skip_checks:
        keep &= (raw[:, 155] & 1) == 0
    rows = keep.nonzero(as_tuple=True)[0]
    if rows.numel() == 0:
        return None
    raw = raw.index_select(0, rows)
    v_cp = v_cp.index_select(0, rows)

    boards = raw[:, :64]
    is_quiet = None
    if tactical_filter != "none" or return_quiet:
        m0 = raw[:, 96:98].contiguous().view(torch.uint16).squeeze(1).long()
        to = m0 & 63
        frm = (m0 >> 6) & 63
        ar = torch.arange(len(raw), device=raw.device)
        src_p = boards[ar, frm]
        dst_p = boards[ar, to]
        is_cap = (dst_p >= 7) & (dst_p <= 12)
        is_ep = (src_p == 1) & (dst_p == 0) & ((frm & 7) != (to & 7))
        is_promo = (src_p == 1) & (to >= 56)
        is_quiet = (~is_cap) & (~is_ep) & (~is_promo)
        if tactical_filter == "quiet_strict" or return_quiet:
            is_quiet_strict = is_quiet & ((raw[:, 155] & 4) == 0)
            if tactical_filter == "quiet_strict":
                is_quiet = is_quiet_strict
        if tactical_filter in ("quiet", "quiet_strict"):
            qrows = is_quiet.nonzero(as_tuple=True)[0]
            if qrows.numel() == 0:
                return None
            raw = raw.index_select(0, qrows)
            v_cp = v_cp.index_select(0, qrows)
            boards = raw[:, :64]
            is_quiet = is_quiet.index_select(0, qrows)
        elif tactical_filter != "none":
            raise ValueError(f"Unknown tactical_filter: {tactical_filter}")
        elif return_quiet:
            is_quiet = is_quiet_strict

    # Select occupied squares before the LUT lookups. Any selected empty
    # squares map to the padding index. Mirroring changes only the square.
    pieces, squares = boards.topk(max_pieces, dim=1, sorted=False)
    if mirror_aug and num_inputs != 384:
        can_mir = (raw[:, 150] == 0) & (raw[:, 151] == 0)
        do_mir = can_mir & (torch.rand(len(raw), device=raw.device) < 0.5)
        squares ^= do_mir[:, None].long() * 7
    pieces = pieces.long()
    stm_idx = stm_lut_t[pieces, squares]
    ntm_idx = ntm_lut_t[pieces, squares]
    wdl_game = raw[:, 154]
    if return_quiet:
        return stm_idx, ntm_idx, v_cp.float(), wdl_game, is_quiet
    return stm_idx, ntm_idx, v_cp.float(), wdl_game


class ShardStreamer:
    """Background-prefetched streaming reader over REC_DT_V2 binary shards."""

    def __init__(
        self,
        shard_paths: list[str],
        batch_size: int,
        seed: int = 0,
        chunk_rows: int = 262_144,
        queue_depth: int = 3,
        epochs: int = 1,
        max_rows: int = 0,
        holdout: ValidationBoards | None = None,
    ):
        if min(batch_size, chunk_rows, queue_depth, epochs) <= 0 or max_rows < 0:
            raise ValueError("Invalid batch, chunk, queue, epoch or row count")
        self.holdout = holdout
        self.shard_paths = list(shard_paths)
        self.batch_size = batch_size
        self.seed = seed
        self.chunk_rows = chunk_rows
        self.queue_depth = queue_depth
        self.epochs = epochs
        self.max_rows = max_rows

    def _chunks(self, stop: threading.Event) -> Iterator[np.ndarray]:
        rng = random.Random(self.seed)
        rows_emitted = 0
        for _ in range(self.epochs):
            for path in epoch_paths(self.shard_paths, rng):
                if stop.is_set():
                    return
                remaining = shard_rows(path)
                with open(path, "rb") as f:
                    while remaining and not stop.is_set():
                        take = min(self.chunk_rows, remaining)
                        if self.max_rows:
                            take = min(take, self.max_rows - rows_emitted)
                        buf = np.frombuffer(f.read(take * REC_SIZE), dtype=np.uint8).reshape(take, REC_SIZE)
                        remaining -= take
                        check_boards(buf, path)
                        if self.holdout:
                            buf = self.holdout.exclude(buf)
                            if not len(buf):
                                continue
                        perm = np.random.default_rng(rng.getrandbits(32)).permutation(len(buf))
                        yield buf[perm]
                        rows_emitted += len(buf)
                        if stop.is_set() or rows_emitted == self.max_rows:
                            return

    def __iter__(self) -> Iterator[np.ndarray]:
        q: queue.Queue[np.ndarray | BaseException | None] = queue.Queue(maxsize=self.queue_depth)
        stop = threading.Event()

        def enqueue(item):
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.2)
                    return
                except queue.Full:
                    continue

        def worker():
            try:
                for chunk in self._chunks(stop):
                    enqueue(chunk)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the consumer
                enqueue(exc)
            finally:
                enqueue(None)

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        tail = np.empty((0, REC_SIZE), dtype=np.uint8)
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                # Carry short chunks across shard/epoch boundaries.
                if len(tail):
                    count = min(self.batch_size - len(tail), len(item))
                    tail = np.concatenate((tail, item[:count]))
                    item = item[count:]
                    if len(tail) < self.batch_size:
                        continue
                    yield tail
                end = len(item) // self.batch_size * self.batch_size
                for start in range(0, end, self.batch_size):
                    yield item[start:start + self.batch_size]
                tail = item[end:].copy()
            if len(tail):
                yield tail
        finally:
            stop.set()
            t.join(timeout=2.0)


def load_val_tensor(val_path: str, max_rows: int = 200_000) -> np.ndarray:
    total = min(shard_rows(val_path), max_rows)
    if total <= 0:
        raise ValueError(f"{val_path}: no validation rows")
    raw = np.fromfile(val_path, dtype=np.uint8, count=total * REC_SIZE).reshape(total, REC_SIZE)
    check_boards(raw, val_path)
    return raw


def fen_to_rec_boards(fen: str) -> tuple[np.ndarray, int]:
    """Parse a FEN into STM-canonical `boards[64]` matching REC_DT_V2 encoding."""
    parts = fen.strip().split()
    if len(parts) < 2 or parts[1] not in ("w", "b"):
        raise ValueError("Expected FEN board and side to move")
    ranks = parts[0].split("/")
    if len(ranks) != 8:
        raise ValueError("Expected eight FEN ranks")
    stm = int(parts[1] == "b")
    tokens = "PNBRQKpnbrqk"
    boards = np.zeros(64, dtype=np.uint8)
    for rank, row in enumerate(reversed(ranks)):
        file = 0
        for ch in row:
            if ch in "12345678":
                file += int(ch)
            elif ch in tokens and file < 8:
                token = tokens.index(ch.swapcase() if stm else ch) + 1
                boards[(rank * 8 + file) ^ (56 * stm)] = token
                file += 1
            else:
                raise ValueError(f"Invalid FEN rank: {row}")
        if file != 8:
            raise ValueError(f"Invalid FEN rank: {row}")
    return boards, stm
