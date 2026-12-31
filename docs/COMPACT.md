# Quark Nano and Mini freeze · 2026-12-31

Keep these versions available while development continues on Quark Full.
The snapshot uses commit `e708178` with the Nano changes in `src/search.cpp`.

| Launcher | Native BMI2 | Portable | Limit |
| --- | ---: | ---: | ---: |
| Nano HCE | 4,089 B | 4,064 B | 4,096 B |
| Mini Adaptive, 128 units | 32,197 B | 32,123 B | 32,768 B |

## Rebuild and check

From the repository root or the archive's `snapshot/` directory, run
`python3 tests/frozen.py --out compact-release`. Use a new output directory.
Omit `--out` to check a change without retaining the files. The script builds
in a temporary tree, checks the complete launcher hashes and size limits,
and skips the native pair on machines without Linux x86-64 BMI2.
Run `make check` separately for the general regression suite.

Use `make nano` and `make mini-tuned` for individual builds. The tuned Mini
target writes `nnue/build/quark-mini-tuned` using `nnue/mini/avonly`.
Plain `make mini` builds the earlier 96-unit network. The archive names the
tuned launcher `quark-mini` in both mode directories.

These Linux launchers compile on startup. Nano needs Brotli and Mini needs
xz. Both need g++ with C++23 support. Use the portable directory when the
host lacks BMI2. Both modes compile with `-march=native` on the playing host.
The freeze used GCC 16.2.1, xz 5.8.5, Brotli CLI 1.2.1 and Python brotli
1.2.0. Compression changes can alter the fingerprints.

## Selection evidence

Nano had grown to 4,143 bytes. Restoring its correction history reads after
null moves and its clock-based stopping rule reproduced both launchers from
`0afdeb6` byte for byte. Mini and Full keep their own search behavior.
On the test host both Nano move generators searched 5,343,307 bench nodes.
With floating-point contraction disabled, both searched 5,137,846 nodes.
Compare bench counts with identical compiler settings.

Tuned Mini matches the tested `a86bc38` release. Across 2,000 games
at 1+0.01 it scored 1,466 wins, 455 draws and 79 losses against the
December 27 Mini, or +296.94 Elo (paired 95% interval +281.93 to +312.91).
The 36 cp repetition penalty scored 448 wins, 1,103 draws and 449 losses
against tuned Mini in a separate 2,000-game match. Its estimate of
−0.17 Elo (−9.73 to +9.39) gave no reason to include it.
Both tuned move generators passed perft and searched 1,894,039 bench nodes.

## Nano evaluation experiment

The 40k-node Stockfish traces provide ranked moves and search effort.
For evaluation targets we ran fresh 8k-node Stockfish searches on 13,000
quiet positions drawn from those traces. We fitted 12 middlegame and
12 endgame coefficients on 10,000 positions, selected on 1,500 and tested
on 1,500. Mean squared error between sigmoid-transformed scores fell
from 0.025180 to 0.024539. This measures agreement with the teacher.

With Nano searching 8k nodes, agreement with Stockfish's 40k-node move
rose from 2,041 to 2,081 on 5,000 validation positions and fell from
2,108 to 2,087 on 5,000 test positions. Search parameters stayed fixed.

The fitted portable launcher scored 239 wins, 343 draws and 218 losses
against frozen portable Nano over 400 color-reversed opening pairs at
1+0.01. The paired 95% interval for +9.12 Elo was −8.51 to +26.80.
The candidate measured 4,061 bytes portable and 4,104 bytes native.
It remains experimental because the match was inconclusive and native
exceeded the limit.
