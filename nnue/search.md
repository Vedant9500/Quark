# Search tuning with Stockfish

`make mini-teacher` builds an experimental 32 KiB Mini launcher and a
benchmark binary under `nnue/build/`. It uses the bundled threat network.
Stockfish is only needed to generate new training data. The default
`make mini` search remains separate.

## What went wrong at depth 15.26

The original 400-game result against `402b32d` was −11.3 ±22.5 Elo.
The interval includes zero. A controlled match isolated a more specific
problem. Removing only the update that scored quiet moves from consecutive
static evaluations gained **46.6 ±18.4 Elo** over that experimental build
in 600 games. Average depth on 128 openings fell from 15.26 to 14.52
at 120,000 nodes per position.

The update often penalized a move before the search had established its
value. Mini used the resulting score for ordering, futility pruning and
late move reductions. I replayed 20 turns from each of 28 games with
30,000 nodes per move, retaining the hash table and histories within a
game. On turns 11–20, a negative history adjustment alone tipped the
futility test toward rejection in 10.12% of quiet move probes, compared
with 3.49% without the update. These probes count quiet candidates at
non-root, non-PV nodes after at least one viable move. The test excludes
rejections that would already follow from the quiet move count or static
evaluation. One rejection can also skip lower-ranked quiet moves.

In round 193, with Black to move, Mini chose 17...c5.

```text
r1b2rk1/pp2q2p/n1p2np1/3p4/3P2P1/2NR1P2/PP2P3/1KQ2BNR b - - 3 17
```

A fresh search capped at 180,000 nodes reproduced that choice. Mini spent
983 of 167,775 completed nodes on 17...Nc7. Removing the update raised
that to 50,152 of 123,849 and switched the move to 17...Nc7. Stockfish
spent 135,937 of 147,550 there. At 600,000 nodes per forced move it
scored 17...Nc7 at −27 cp and 17...c5 at −184 cp from Black's perspective,
with 18.g5 as the reply to 17...c5. The replay starts with empty tables
and illustrates one failure mode. The original game had a clock and
persistent history.

## Generate the traces

Use a local Stockfish 19 source tree with its matching network files.
The script copies the sources to a new directory, links the local
network files and adds counters to the copy. It checks the expected
source layout before making the copy. The examples use Linux, a CPU
with AVX-512 ICL support and Python 3.10+ with python-chess, NumPy and
SciPy. Choose an appropriate Stockfish ARCH for the host.

```sh
make mini-bench
make mini-teacher
D=nnue/build
python3 scripts/mini_teacher.py instrument "$HOME/sf-src/src" "$D/sf-trace"
make -C "$D/sf-trace" -j4 ARCH=x86-64-avx512icl stockfish
python3 scripts/mini_teacher.py trace "$D/sf-trace/stockfish" tests/openings.fen \
  --nodes 40000 --replies > "$D/openings.jsonl"
python3 scripts/mini_teacher.py compare "$D/openings.jsonl" --details
python3 scripts/mini_teacher.py compare "$D/openings.jsonl" --details \
  --mini "$D/quark-mini-teacher-bench"
```

Each input line is a nonterminal FEN. The output has one JSON record
per position. Each iteration contains depth, cumulative nodes and a map
from root move to cumulative subtree nodes in Stockfish's search ranking.
The first key is its selected move. Preserve key order when processing
these files. With `--replies`, each branch record includes the iteration
depth, nodes spent on that visit and the move sequence through ply two
or three. Only visits costing at least 64 nodes appear. Repeated searches
can produce several records for the same line. Totals at different plies
overlap. The instrumented build matched the unmodified engine's move
and node count on all 386 completed iterations across 25 replay positions.

The comparison prints Mini's move, Stockfish's move, the fraction of
Mini's nodes devoted to Stockfish's choice and the overlap between their
root distributions. Overlap sums the smaller of the two node fractions
for each move. A larger overlap alone does not establish a strength gain.

## Fit and test a new rule

Use separate games for training and evaluation. The experiment used
1,800 training and 480 test positions. To repeat it with your own FENs,
put one position on each line of `train.fen` and `test.fen`.

```sh
for split in train test; do
  python3 scripts/mini_teacher.py trace "$D/sf-trace/stockfish" "$split.fen" \
    --jobs 4 --nodes 40000 > "$D/$split.jsonl"
done
python3 scripts/mini_teacher.py fit "$D/train.jsonl" "$D/test.jsonl"
python3 tests/packed.py --teacher
```

The fit uses the last completed iteration. It keeps positions with at
least two quiet moves and at least 10% of nodes spent on quiet moves.
Each position contributes equally. The targets are the proportions of
quiet move effort. A regularized softmax learns five coefficients.
The output is scaled by 1,000 for the `policy` function under
`QUARK_TEACHER` in `src/search.cpp`. Fitting prints new values without
editing the engine. The initial SF19 values were +1104 for leaving an attacked
square with a non-pawn, −1284 for entering one, +1770 for castling, +516
for reaching c3–f6 and +613 for a pawn reaching its sixth or seventh rank.

Among the 400 eligible test positions, the highest-ranked quiet move
received an average 11.54% of Stockfish's quiet effort, splitting ties
uniformly, versus 3.56% for a uniform ranking. This compares the learned
rule with a uniform ranking. Mini already has dynamic history. Adding
the rule alone to current Mini lost 31.94 ±18.07 Elo over 600 games.

The experimental build also adjusts reverse futility and late move
reductions, keeping a full search ply for captures and promising checks
or PV moves. Its score still influences pruning. On the round 193
position it changed the move to 17...Bd7 and still spent just 2.10%
of its nodes on 17...Nc7.

## Initial SF19 results on December 29, 2026

| Build | Mean depth at 120k nodes | Median nodes to depth 12 | Same move as Stockfish | Correct puzzle starts at 30k nodes |
| --- | ---: | ---: | ---: | ---: |
| Current Mini | 13.60 | 40,603 | 58.75% | 904 |
| Deeper prototype | 15.26 | 25,598.5 | 55.21% | 906 |
| Deeper prototype without evaluation-based history | 14.52 | 31,608 | 57.50% | 912 |
| Teacher build | 14.23 | 32,912.5 | 57.92% | 891 |

Depth uses the same 128 openings as [the width benchmark](README.md#mini-search-width-december-29-2026).
Move agreement uses all 480 test positions at 40,000 nodes, including
positions where captures dominate. The puzzles are the 1,000 positions
from the width benchmark. The clean launchers used one thread and 8 MiB
each. The workspace's separate early mate stop changes some node counts.

The teacher build scored 122 wins, 227 draws and 71 losses against the
15.26-depth prototype (+42.40 ±22.99 Elo) and 155 wins, 475 draws and
170 losses against current Mini (−6.52 ±15.06 Elo). Fastchess used both
colors at 1+0.01 with eight concurrent games, starting at entries 34251
and 33801 respectively in `8moves_v3.pgn`. Some tests overlapped on the
CPU. These matches compare the complete builds. The history-only test
already showed a similar gain against the deeper prototype. There is no
evidence here that the learned weights alone improve playing strength.

The clean SF19 teacher launcher was 31,572 bytes. With the workspace's early
mate stop it was 31,585 bytes. Native and portable teacher builds agreed
on 2,015,056 fixed-depth bench nodes.

## Development build and node budgets

The larger run uses Stockfish development commit
`feb944e2d7a5549e46a7fa741422e2729b4be706` with `nn-6abd563d6cfa.nnue`.
This identifies the local snapshot independently of release names. Each
search uses one thread, a fresh 8 MiB hash and a position supplied as a FEN.
The trace records only completed iterations under the cap. The UCI command
allows an extra 1,000 nodes so an interrupted iteration cannot become a label.

From the shuffled training split I took 750 positions for searches at
160k and another 250 at 640k. Every completed iteration through 40k in
these runs matched the original 40k trace. On all 1,000, the best move at
160k matched the 40k choice 75.0% of the time and appeared among the
three moves receiving most effort at 40k in 91.8% of cases. Mean overlap
of the root effort distributions was 80.5%.

| Budget | Same choice as 640k on 250 positions | 640k choice in top three by effort | Mean overlap |
| --- | ---: | ---: | ---: |
| 40k | 72.4% | 89.2% | 72.3% |
| 80k | 77.6% | 92.4% | 78.3% |
| 100k | 79.6% | 94.4% | 80.8% |
| 160k | 82.0% | 95.6% | 85.5% |
| 320k | 89.6% | 98.4% | 92.2% |
| 40k plus selective 160k | 79.6% | 93.6% | 80.4% |

The selective rule keeps a move if it led the last three completed
iterations and took at least 60% of all nodes. Of 1,000 positions, 604
qualified. Their move agreement at 160k was 89.7%, versus 52.5% on the
others. On the 250-position subset the rule re-searched 93, costing
99,520 nodes per position on average with fresh searches, before UCI
overhead. This sample gives no advantage over a flat 100k at equal cost.

On the separate 750 positions, 40k and 160k chose different moves 196
times. I searched each of these moves separately with `searchmoves` and
160k nodes. Eight pairs included a mate score. Among the remaining 188,
88 were within 10 cp. The 160k choice led by at least 50 cp in 23 pairs,
the 40k choice in nine. These comparisons use the same evaluator and are
noisy, especially in positions with a large advantage for one side.

I also fitted two models on the same 750 positions, using either 40k or
160k traces, then measured cross-entropy on the separate 250 at 640k.
Lower values mean the predicted effort was closer to the recorded effort.

| Training cap | Root | Reply | Continuation |
| --- | ---: | ---: | ---: |
| 40k | 2.95455 | 2.88916 | 2.95232 |
| 160k | 2.95368 | 2.88746 | 2.94969 |

For these five weights, re-searching everything four times deeper
produced little change. A more expressive model might behave differently.

## Reproduce the larger fit

Use the files in the trace archive or generate splits from collections of
Mini PGNs. The split key hashes the first 16 plies. Positions start at ply
20 and are separated by at least nine plies within a game. The sampler
deduplicates the first four fields of the FEN across all splits. The
opening grouping does not exclude transpositions to related positions.

```sh
D=nnue/build/dev-traces
python3 scripts/mini_positions.py nnue/build/mini-{depth,round3,round2,match}/*.pgn \
  --out "$D/positions" --jobs 6
python3 scripts/mini_generate.py "$D/engine/stockfish" "$D/positions" "$D/data" --jobs 12
python3 scripts/mini_refine.py "$D/engine/stockfish" "$D/data" "$D/deeper"
OPENBLAS_NUM_THREADS=1 python3 scripts/mini_fit_tree.py "$D/data" --cache "$D/cache" \
  --extra "$D"/cal-*.jsonl "$D"/deeper/*.jsonl
python3 tests/mini_tree.py
```

The archive includes the calibration files for the first 1,000 training
rows. To use fresh splits, omit the calibration glob or regenerate those
files with the archive's `calibrate.py` in `$D`. Each override replaces
an existing training trace by index after checking its FEN. The other
1,000 overrides come from the first uncertain training positions after
the calibration sample. Validation and test rows keep their 40k budgets.

For each row the fit uses root effort, then follows the final root choice
and the most searched recorded reply. It sums repeated visits separately
at each ply. Each distribution must have two quiet moves with positive
effort and at least 10% quiet effort. Missing visits count as zero, so
each of the two internal distributions receives half weight to limit the
effect of the 64-node recording threshold. Effort includes searches that
refuted a move. The target describes how the teacher spent nodes, without
assuming every expensive move is good.

The full fit uses 43,625 root distributions, 38,615 replies and 35,468
continuations. The current `make mini-teacher` uses +1084 for escaping,
−1328 for entering an attack, +2119 for castling, +400 for reaching the
central rectangle and +940 for advanced pawn pushes. Only the experimental build uses these coefficients. Both builds use
the same NNUE and fit the 32 KiB budget.

## Held-out Mini results with the development teacher

I verified 60,000 distinct positions from 22,650 games and 11,271 opening
lines. The base set contains 862,130 completed iterations and 5,903,183
recorded internal visits. Mean completed search size on the training
split was 28,760 nodes under the 40,000 cap.

On the 5,000 test positions, the fitted prior lowered root cross-entropy
from 2.99550 with the earlier SF19 coefficients to 2.99234. Both ranked
moves receiving an average of 11.559% of quiet effort first, splitting
ties evenly. Changing the weights barely changed that ranking.

Each Mini searched up to 40k nodes. The deeper reference used a further
750 searches on the first 750 test rows. The last column measures the
fraction of positions where Mini spent less than 1% of its completed
nodes on the teacher's eventual choice.

| Mini | Reference | Positions | Mean depth | Same choice | Mean effort on teacher choice | Root overlap | Under 1% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 40k | 5,000 | 12.63 | 52.66% | 44.27% | 57.12% | 15.82% |
| Trained | 40k | 5,000 | 13.09 | 52.34% | 44.92% | 57.26% | 16.58% |
| Current | 160k | 750 | 12.70 | 53.87% | 44.16% | 55.62% | 13.47% |
| Trained | 160k | 750 | 13.16 | 52.00% | 44.34% | 55.54% | 14.53% |

The 40k agreement difference was −0.32 percentage points with an
approximate 95% interval of ±1.18 points, clustering paired differences
by opening. Against 160k it was −1.87 ±3.20 points. These tests do not
show that the extra depth improved move selection.

Clean native and portable teacher builds passed perft and both searched
1,829,427 bench nodes. The clean launcher took 31,573 bytes and the
workspace version with the separate early mate stop took 31,586 bytes.

The clean trained launcher scored 83 wins, 231 draws and 86 losses
against Mini with the in-window depth reduction in 400 games, or **−2.61 ±19.80 Elo**.
Fastchess used 1+0.01 and ten concurrent games. I verified both colors
were played on each of 200 distinct opening lines from `8moves_v3.pgn`
absent from all three splits. Other CPU jobs overlapped with the match.
This result leaves the gain unresolved. The default remains unchanged.
