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

## Learning when to reduce root moves, December 30, 2026

The earlier teacher build adjusted quiet move ordering. The new experiments
keep Mini's ordering and change how deeply it probes a late quiet move.
The reference is the default Mini from `fbab77b`.

```sh
make mini-bench
OPENBLAS_NUM_THREADS=1 python3 scripts/mini_lmr.py nnue/build/dev-traces/data
make mini-effort
make mini-lmr
python3 tests/mini_tree.py
python3 tests/packed.py --mini --teacher --effort --lmr
```

The packed test also needs built Nano, Mini and teacher launchers. Use
`make nano mini mini-teacher` to build them first. The fitting command
prints weights and validation statistics without editing engine sources.
It requires NumPy, SciPy and the 40k trace shards from the larger fit.

### What the model predicts

`profile 16000 reductions` adds a line whenever a quiet root move at
depth six or more failed to beat alpha after a reduction of at least two
plies. The search must have finished the probe with an absolute alpha
below 2,000. A completed probe can belong to an unfinished iteration.
Fields follow this order.

```text
lmr position depth move safe check escape prior_nodes nodes_before reduction alpha_minus_score
```

Each row is a search decision. A move can appear at multiple depths or
during aspiration retries. A hit means Stockfish picked that move at 40k.
This target cannot establish that a deeper Mini search would pick it or
that picking it would win the game.

I fitted logistic regression on 1,103,157 probes from 8,000 positions.
The features use only information available before the reduced search.
The bias was −7.069. The coefficients were +2.077 for passing the static
exchange test, +1.046 for giving check, +0.569 for moving a non-pawn
from an attacked square, +0.485 for log2(1 + previous nodes spent on the
move), and −0.194 per ply of depth. The labels came from the first key
of the teacher's final completed root iteration.

On 273,468 validation probes from 2,000 other positions, 3,739 were
hits. The validation set also served to screen candidate thresholds.

| Selection rule | Probes flagged | Hits | Share of all hits |
| --- | ---: | ---: | ---: |
| Previous effort over 1% | 32,774 | 1,793 | 47.95% |
| Fitted log odds at least −4 | 42,178 | 2,052 | 54.88% |
| Integer approximation in Mini | 72,315 | 2,582 | 69.06% |

`mini-effort` removes one ply of reduction if the quiet root move
has already used more than 1% of total search nodes. It can also remove
a one-ply reduction. `mini-lmr` removes one ply from reductions of two
or more when the integer rule fires. It rounds the coefficients to
tenths and uses bit width for the logarithm. This approximation flagged
more probes than the original fit. Both rules apply across depths.
Neither changes captures or internal nodes directly.

### Search results

| Build | Depth at 40k | Same choice as Stockfish | Under 1% on Stockfish's move | Puzzle starts at 30k |
| --- | ---: | ---: | ---: | ---: |
| Default | 12.63 | 52.66% | 15.82% | 904 |
| Effort | 12.62 | 52.48% | 14.88% | 914 |
| Fitted LMR | 12.60 | 52.36% | 13.74% | 916 |

The first three measures use 5,000 test positions and the last completed
iteration of each engine. Puzzles use the earlier 1,000-position set.
Against the deeper 160k reference on 750 positions, move agreement was
53.87%, 52.80% and 51.87% respectively.

I forced each distinct candidate through a separate 160k Stockfish
search where any Mini build changed its move. Effort changed 241 choices
relative to default. Excluding eight comparisons with mate scores, it
gained at least 50 cp in 22 cases and lost at least 50 cp in 37.
Fitted LMR changed 233 choices, with 24 such gains and 32 losses after
excluding ten comparisons with mate scores. These scores share an
evaluator and are sensitive to the search budget.

```text
r1b1qrk1/p1p1b1pp/1np5/3pP1B1/8/1N3N2/PPQ2PPP/R4RK1 b - - 4 14
```

Here default Mini found 14...Rxf3 at depth 13 under the 40k cap.
Both variants completed depth 11 and played 14...Bxg5. At 160k both
recovered 14...Rxf3. Stockfish scored the moves +88 and −94 cp for
Black with one million nodes per forced move. Extra work on quiet moves
can leave too little time to finish an iteration that finds a capture.

### Paired matches against default Mini

| Candidate | Clock | Wins | Draws | Losses | Elo |
| --- | --- | ---: | ---: | ---: | ---: |
| Extra reduction for unsafe quiet moves | 0.6+0.006 | 62 | 158 | 80 | −20.87 ±26.41 |
| Effort | 0.6+0.006 | 115 | 204 | 81 | +29.60 ±24.55 |
| Effort confirmation | 1+0.01 | 182 | 431 | 187 | −2.17 ±15.96 |
| Fitted LMR | 0.6+0.006 | 86 | 190 | 84 | +1.93 ±25.14 |

Each match used both colors. I checked that all 930 opening pairs were
distinct and absent from the trace splits. Fastchess ran 9, 10, 11 and
4 concurrent games respectively. Some matches and other CPU work
overlapped. The clean builds exclude the workspace's separate mate stop.
Effort's first result did not repeat on fresh openings at the longer
clock. Both new searches remain opt-in. The default and earlier teacher
launchers were byte-identical to their controls. The clean effort and
LMR launchers were 31,448 and 31,483 bytes. Native and portable builds
agreed on 2,663,482 and 2,684,599 fixed-depth nodes respectively.

## Cost of internal quiet pruning, December 30, 2026

I compared Mini against the local Stockfish development snapshot
`feb944e2d7a5549e46a7fa741422e2729b4be706`. The search source matched
that Git object byte for byte. These are the relevant decisions in that
revision.

* [Quiet move ordering](https://github.com/official-stockfish/Stockfish/blob/feb944e2d7a5549e46a7fa741422e2729b4be706/src/movepick.cpp#L227-L264)
  rewards direct checks that pass a static exchange test. This improves
  the chance a forcing move is tried before quiet moves get skipped.
* [Shallow pruning](https://github.com/official-stockfish/Stockfish/blob/feb944e2d7a5549e46a7fa741422e2729b4be706/src/search.cpp#L1212-L1297)
  estimates the next reduced depth. Checks and captures follow different
  tests from ordinary quiet moves. For quiet moves, history affects the
  depth estimate and the allowed exchange loss varies quadratically with
  that estimate. The move-count limit can still skip later checks.
* [Reductions and re-search](https://github.com/official-stockfish/Stockfish/blob/feb944e2d7a5549e46a7fa741422e2729b4be706/src/search.cpp#L1378-L1465)
  use the expected node type, transposition table information, correction
  magnitude and move history. Stockfish keeps a minimum search depth
  and can re-search when the reduced probe beats alpha.
* [Quiescence](https://github.com/official-stockfish/Stockfish/blob/feb944e2d7a5549e46a7fa741422e2729b4be706/src/search.cpp#L1849-L1884)
  treats checks and recaptures specially before applying the capture-count
  limit. Mini already filters captures by exchange value. The new
  experiments focus on quiet moves outside quiescence.

### What Mini skipped

I sampled 871,328 quiet decisions on 7,500 roots at 12,000 Mini nodes
per root. Each candidate was legal, came after a viable move at a
non-PV node outside check, and had one to six plies left. When Mini
skips a whole group of quiets, only the first rejected move is visible.

I replayed the candidate from the original parent with a normal
unreduced narrow window, then a full window at child depth
`max(3, depth + 1)`. Each replay restored table writes, histories,
stack and counters. I verified that the original search and the
instrumented one produced identical sampled decisions and the same
final completed profiles on all 7,500 roots. Ten deeper probes hit the
40,000-node limit and were excluded from fitting and scoring.

Of 19,250 validation moves rejected by the move-count limit, 549
exceeded alpha in the deeper replay (2.85%). Of 513 safe checks in
that group, 67 did so (13.06%). A safe check here means a move that
gives check and passes Mini's zero-threshold exchange test.

I also sampled 20,000 distinct internal positions by rejection reason.
Stockfish evaluated the candidate and a searched alternative separately
at 12,000 nodes per forced move with a fresh hash. Among non-mate
training pairs rejected by move count or futility, 46 of 135 safe checks
beat the alternative by at least 50 cp. The validation result was 14 of
36. For safe non-checks it was 155 of 1,068 in validation. Such a gap
does not establish that the candidate would clear Mini's alpha. The
reference move is the best move Mini searched at a narrow-window node
and may itself be poorly evaluated.

### Experimental builds

```sh
make mini-checks mini-prune mini-reduced
OPENBLAS_NUM_THREADS=1 python3 scripts/mini_pruning.py nnue/build/prune/dataset
python3 tests/mini_tree.py
```

The fit reads the extracted `train.npy` and `validation.npy` files.
The dataset README describes the replay code and row format. The scripts
use the Stockfish pairs as a separate quality check. The fitting labels
come from Mini's deeper scores relative to the actual parent alpha.
Those scores are in Mini units, which can differ from Stockfish cp.

* **Checks** adds 4,800 ordering points to direct quiet checks by knights,
  bishops, rooks and queens when the destination appears safe or passes
  the exchange test. The bonus also affects the existing history-based
  pruning and reductions.
* **Prune** adds a per-move test learned from 695,741 training rows.
  A positive margin gets a weight of one plus the margin divided by 50,
  capped at five. I scaled the coefficients by the static evaluation
  coefficient and rounded them to integer operations. On 175,587
  validation rows the offline margin of 150 flagged 13.56% of searched
  candidates. Of those, 0.697% exceeded alpha and 0.161% exceeded it
  by at least 50. This estimate uses the original move order. In the
  engine the check bonus changes history scores, and exchange tests are
  gated by the enemy attack map. The rule tests each legal candidate
  separately because a later move may give check.
* **Reduced** combines the check bonus with a quiet futility test using
  the expected probe depth after the base reduction. It uses a margin
  tuned to Mini's scores. It does not implement all of Stockfish's tests.

### Results

| Build | Bytes | Bench nodes | Million nodes/s | Opening nodes to depth 12 | Puzzle nodes to depth 12 | Puzzle starts | Same move as 160k teacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 31,443 | 2,536,451 | 3.29 | 40,603 | 14,421 | 904 | 53.87% |
| Checks | 31,514 | 2,731,220 | 3.07 | 43,939.5 | 13,580.5 | 926 | 54.40% |
| Prune | 31,569 | 2,471,203 | 3.10 | 44,698.5 | 12,568.5 | 927 | 55.20% |
| Reduced | 31,536 | 2,701,810 | 3.18 | 47,524.5 | 13,245 | 920 | 53.07% |

Depth costs are medians over 128 openings and 1,000 puzzles with caps
of 120k and 30k respectively. Unfinished depths count above the cap.
Move agreement uses 750 test positions at 40k Mini nodes. Throughput
uses the median of four interleaved fixed-depth runs after the matches.
These are separate measures. Prune saved 2.6% of bench nodes while
throughput fell by 5.6%. Its tactical savings did not extend to openings.

| Candidate | Opponent | Clock | Wins | Draws | Losses | Elo |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Checks | Default | 0.6+0.006 | 103 | 211 | 86 | +14.77 ±23.27 |
| Checks | Default | 1+0.01 | 136 | 328 | 136 | 0.00 ±17.74 |
| Prune | Checks | 0.6+0.006 | 99 | 196 | 105 | −5.21 ±23.99 |
| Reduced | Checks | 0.6+0.006 | 100 | 201 | 99 | +0.87 ±21.76 |

I verified 900 distinct opening pairs outside the original dataset.
Fastchess used 9, 8, 7 and 7 concurrent games respectively. Other jobs
shared the CPU. Each experimental launcher matched its tested packed
input byte for byte in a clean tree without the workspace mate stop.
Native and portable fixed-depth node counts agreed, and all three
passed perft. The default launcher stayed byte-identical to the control.

## Position-dependent search

`make mini-adaptive` builds a separate experiment. Test it with
`python3 tests/packed.py --adaptive` after building Nano. The control
is the default search at `fbab77b`. Both use the same weights and
the same 8 MiB hash table.

### Which Stockfish ideas does Mini use?

| Decision | Default Mini | Experiments |
| --- | --- | --- |
| Estimate the reduced depth before pruning a quiet move | Uses current depth. The reduction comes later. | Reduced estimates depth from move rank and depth. Adaptive keeps the original futility formula. |
| Rank safe checks before the quiet-move limit | Reduces a checking move less if it survives pruning. | Checks, Prune and Reduced reward direct checks. Adaptive does this under tactical pressure. All four omit pawn, castling and discovered checks from the bonus. |
| Use history, improvement and exchange safety | History affects ordering and futility. Improvement affects reverse futility and the quiet limit. Static exchange evaluation filters losing moves. | Adaptive also runs Prune's fitted per-move test under pressure. |
| Vary reductions by node type and evaluation uncertainty | Uses principal variation status, including prior hash-table evidence, and child cutoff counts. Correction history adjusts the evaluation. | Adaptive uses threats and improvement. Neither build predicts cut versus all nodes or scales reductions by the magnitude of the evaluation correction. |

### How the switch works

The evaluator already counts attacks for the network. At each node,
either side can trigger the tactical rules by attacking a weak non-pawn
piece, controlling a square next to the enemy king twice or controlling
at least three such squares. A side in check skips evaluation and keeps
the tactical settings. When a hash move cuts off, no checking squares
need to be computed. Otherwise the tactical branch computes knight and
slider check targets once for the batch of quiet moves.

Elsewhere the reverse futility margin falls from 82 to 66 per ply.
After a null move falls short of beta by 1–56 points, the engine still
searches a real move but spends one fewer ply. This adapts the
[Stockfish null-move near miss](https://github.com/official-stockfish/Stockfish/blob/feb944e2d7a5549e46a7fa741422e2729b4be706/src/search.cpp#L1108-L1111)
to Mini's existing null search. A late quiet move with a negative
ordering score gets one extra ply of reduction outside the principal
variation if the position is failing to improve and the move gives no check.

I screened 65 settings using 96 openings at 75k nodes and 640 puzzle
starts at 22k. The selected setting reached depth 12 in a median 39,343
opening nodes and found 585 starts. Default used 44,167 and found 569.
I also tested predicted cut nodes and the absolute evaluation correction
in a separate 24-setting screen. For example, backing off reductions
when the correction reached 40 points and increasing them at expected
cut nodes without a hash move found 589 starts but raised opening cost
to 45,975. Those adjustments stayed out of the build.

### Evaluation on separate positions

| Metric | Default | Adaptive |
| --- | ---: | ---: |
| Median nodes to depth 12 on 128 openings | 40,603 | 39,057 |
| Mean completed depth at 120k on those openings | 13.60 | 14.02 |
| Median nodes to depth 12 on 1,000 puzzles | 14,421 | 12,528 |
| Puzzles reaching depth 12 within 30k | 876 | 930 |
| Correct puzzle first moves at 30k | 904 | 924 |
| Same move as Stockfish at 160k on 750 positions, Mini at 40k | 404 | 394 |
| Less than 1% of effort on that Stockfish move | 101 | 112 |

Adaptive reached depth 12 more cheaply on 75 of 128 openings. A paired
bootstrap of the median cost change gave a wide 95% interval from
−13.0% to +7.8%. It solved 37 puzzle starts that default missed and
missed 17 that default found. These tests measure the first move only.

On 252 disagreements I forced both choices through separate 160k-node
Stockfish searches with a fresh hash. Nine comparisons involved a mate
score. In the other 243, each build had the higher score 113 times and
17 tied. Adaptive was better by at least 50 cp in 28 and worse by at
least 50 cp in 39. In ten of the 39, it spent less than 1% of completed
search nodes on the default move. In 19 it had actually selected the
default move at some iteration of depth six or more.

`3q2k1/5ppb/1rp1p3/3p4/p2P2P1/Pr2PP1N/1P1Q1R1P/2R3K1 w - - 5 33`

In this position (probe 102), both builds completed depth 11 at the 40k
budget. Default first chose 33.Rc3 at depth nine and had spent 8,236 nodes
on it by depth 11. Adaptive had spent 60 and chose 33.Qe1. Stockfish
gave Rc3 +19 and Qe1 −89 cp in the forced searches. With more time,
Adaptive found Rc3 at depth 12 after 50,502 nodes and kept it through
depth 17. This is an example of a late discovery. Root visits alone
cannot establish which internal pruning decision caused the delay.

Removing just the near-null rule recovered the default choice on 19
of those 39 misses, but also lost seven of the 28 gains back to default.
This comparison selects positions by outcome. On 1,250 validation
positions at 20k Mini nodes, removing it raised agreement with the 40k
teacher from 49.68% to 50.40%. On another 2,000 test positions at 40k
each, removing it lowered agreement from 53.60% to 52.60%. Default
scored 53.05% there. These results give little support for using move
agreement alone to decide which rule to keep.

The tactical switch fired on 30.4% of positive-depth evaluations in
the openings and 68.8% in the puzzles. Counting positive-depth batches
that needed scoring after the hash move, 696,280 of 2,296,387 opening
batches and 3,540,922 of 4,780,434 puzzle batches used tactical ordering.
The instrumented search reproduced the completed profiles byte for byte.

### Paired matches

| Opponent | Clock | Wins | Draws | Losses | Elo and approximate 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Default | 0.6+0.006 | 124 | 250 | 106 | +13.0 [−9.0, +35.2] |
| Default | 1+0.01 | 161 | 418 | 141 | +9.7 [−6.7, +26.0] |

Both matches used the clean default (31,443 bytes) and Adaptive
(31,640 bytes), with 11 concurrent games. Pooling the two clocks by
game gives 619/1,200 and **+11.0 Elo [−2.2, +24.2]**. The interval
uses the observed standard error across 600 reversed-color pairs.
The default stays unchanged. All three earlier experimental launchers
and the default packed identically to their controls. Native and
portable Adaptive passed perft and searched 2,186,417 benchmark nodes.

Against the original December 27 Mini, the workspace Adaptive launcher
(31,652 bytes) scored 306 wins, 156 draws and 38 losses at 1+0.01 with
12 concurrent games. Both builds included the local forced-mate stop.
The original was the same 30,514-byte launcher used in the previous
500-game comparison. The result was **384/500, or +207.95 Elo**.
Assuming independent opening pairs, the one-sided 95% Hoeffding upper
bound is `0.768 + sqrt(log(20) / 500)`, or 84.54% (+295.15 Elo).
That is below the +340 target for this build and test setup. It does
not establish a ceiling for other 32 KiB engines. Different opening
samples make subtracting the previous +189 estimate unreliable.

The three matches used 850 distinct openings outside the teacher data,
each played in both colors. Other tests shared the CPU during parts of
the matches. Each engine was compiled once from its packed source.

In four interleaved fixed-depth runs after the matches, median speed
was 3.01 million nodes/s for default, 2.96 for Adaptive, 2.89 for
Prune and 2.94 for Checks. Adaptive used 13.8% fewer benchmark nodes
than default at a 1.7% throughput cost. The opening sample's median
node saving was smaller, at 3.8%.

## Follow-up on the OpenCode experiments

I recounted the PGNs from `/tmp/opencode` with scores from the candidate's
perspective. The supplied analysis script skips the first game by
splitting before the second Event header. Fastchess reports the base
engine first in those logs. The corrected confirmation results at 1+0.01
were +0.58 ±12.26 Elo for quiet check extensions, −1.04 ±13.92 for a
root retry within 15 points of alpha, and −2.61 ±11.90 for a tempo bonus
of 12. None established a gain.

The two strongest repeated results I followed up protected a quiet
root move that had already consumed more than 5% of the search. Each
removed one ply from its late move reduction. The candidate scored
+19.71 and +22.03 Elo at 0.2+0.002. Both screens used the same 300
opening lines.

I tested that rule alone on top of Adaptive. Both engines used the
same evaluator optimizations below. I selected 600 other opening lines
outside the teacher dataset and previous screens, played both colors
at 1+0.01, and checked every game against the book. The candidate scored
241 wins, 727 draws and 232 losses. Its **+2.61 Elo [−9.46, +14.67]**
uses an approximate paired 95% interval. I left the rule out.

| Measure | Adaptive | Adaptive with 5% rule |
| --- | ---: | ---: |
| Median nodes to depth 12 on 128 openings | 39,057 | 38,112 |
| Mean depth on the same openings at 120k | 14.02 | 13.96 |
| Puzzle starts at 30k | 924/1,000 | 926/1,000 |
| Same choice as the 160k teacher at 40k | 394/750 | 389/750 |
| Same choice on the other 4,250 tests at 40k each | 2,242 | 2,247 |
| Below 1% on the teacher's choice on those 4,250 | 651 | 689 |

The two builds disagreed 157 times in the 750-position sample. I forced
each move separately through Stockfish at 160k nodes with a fresh hash.
Five pairs had mate scores. Among the other 152, the 5% rule gained at
least 50 cp in 18 and lost at least 50 cp in 19.

A limitation of using prior effort is that a promising branch may
never get enough attention to qualify. In 1,467 of the 4,250 other
positions, Adaptive never chose Stockfish's move at a completed depth
of six or more and also missed it at the end. On those positions, the
move averaged 3.39% of root visits. In 897 of the 1,467, its cumulative
share never exceeded 5% at a completed iteration from depth six through
the penultimate depth. The engine tests the rule during a search, so
these snapshots describe effort and cannot identify every trigger.

### Reusing evaluation work

The threat network now applies threat weights during activation. On
AVX-512BW each pair of eight-row sums lies in [−128, 112]. It is safe
to add the pair in bytes and widen it before adding the other pair.
A separate scalar test uses the original weights directly and covers
both extremes as well as the bundled network.

Mini now caches the scaled static evaluation, enemy attack map and,
for Adaptive, tactical pressure. The cache holds 16,384 entries of 24
bytes, or 384 KiB in addition to the existing 8 MiB transposition table.
It compares the full 64-bit position key on every hit. History corrections
and search bounds are applied independently. Mini loads a single network
and reuses the cache across positions.

| Evaluation cache hits | Default | Adaptive |
| --- | ---: | ---: |
| 128 openings | 19.54% | 20.91% |
| 1,000 puzzles | 43.07% | 44.15% |

The pre-change and integrated branch profiles matched byte for byte
over 52,531 completed iterations on 1,878 positions per build. Native
and portable tests passed perft and agreed on the fixed-depth node
counts. The native launchers measured 31,552 and 31,765 bytes in the
clean comparison. With the workspace forced-mate stop they measured
31,564 and 31,777 bytes. All eight Mini modes fit the size limit on
both native and portable builds.

### Direct check against the original Mini

I unpacked the 31,777-byte workspace Adaptive launcher and the original
30,514-byte December 27 launcher. Both include the local mate stop.
Each used one thread with 12 simultaneous games at 1+0.01. The 250
opening lines were distinct from the 600 effort-test lines and each
was played in both colors. Other jobs shared the CPU during parts of
both matches. I validated all games against the book.

Adaptive won 310, drew 155 and lost 35, scoring 387.5/500 (77.50%).
That is **+214.85 Elo** with an approximate paired 95% interval from
+186.77 to +245.67. Assuming independent opening pairs, the one-sided
95% Hoeffding upper bound is `0.775 + sqrt(log(20) / 500)`, or 85.24%
(+304.63 Elo). This build falls short of the +340 target at this clock.
It does not prove the target impossible under the size limit. The earlier
+207.95 estimate used different openings, so the difference between
those two results cannot isolate the benefit of faster evaluation.

After the matches I interleaved ten fixed-depth runs per build in
randomized order on the Ryzen 7 7840HS. Default increased from 3.169 to
3.402 million nodes/s (+7.4%). Adaptive increased from 3.119 to 3.330
million nodes/s (+6.8%). These are medians on this processor. The
benchmarks kept exactly 2,536,451 and 2,186,417 nodes respectively.

## Ranking quiet root moves before search

Can Mini spot a promising move before iterative deepening gives it any
visits? I fitted a model to Stockfish dev `feb944e2` at 40,000 nodes
using the same 50,000 training positions as the earlier experiments.
To repeat the fit with NumPy and SciPy installed, run

```sh
make mini-bench
OPENBLAS_NUM_THREADS=1 python3 scripts/mini_root.py nnue/build/dev-traces/data
```

The threat-network bench command `quiet` reads one FEN per line. It
prints the zero-based position index, move in UCI notation, static
evaluation change from the mover's perspective, whether the move passes
static exchange evaluation at zero, and whether it gives check. This
command adds no code to the packed engine.

Mini generated 1,320,009 legal quiet moves. Of the training positions,
39,315 had at least three quiet options and a quiet teacher choice.
Each contributed one softmax loss. I clipped evaluation changes to
±200 during fitting and used the full change for the integer ranking.
The fitted score adds 147 for passing the exchange test and 71 for
check. On 3,891 qualifying test positions, the teacher choice ranked
in the top three 51.71% of the time, up from 43.23% for evaluation
change alone. Tied scores share a rank.

I tested two ways to give these moves more search time in Adaptive
at `8735d87`. Both compute the ranking once at the root. From depth
four, a quiet move normally reduced by at least two plies gets one
ply back if its score is close enough to the highest quiet score.
The broad cutoff of 100 included 46.94% of quiet moves before the
depth and reduction tests. The narrow cutoff of 25 included 11.83%.

| Measure | Adaptive | Within 100 | Within 25 |
| --- | ---: | ---: | ---: |
| Native launcher bytes | 31,765 | 31,880 | 31,878 |
| Mean depth on 128 openings at 120k nodes | 14.02 | 13.91 | 13.90 |
| Correct first moves on 1,000 puzzles at 30k | 924 | 919 | 924 |
| Matches with Stockfish at 160k on 750 positions | 394 | 408 | 389 |
| Stockfish move below 1% of visits on those 750 | 112 | 89 | 109 |
| Matches on 3,322 quiet Stockfish choices at 40k | 1,532 | 1,539 | 1,534 |
| Matches on 928 captures or promotions at 40k | 710 | 716 | 721 |
| Stockfish move below 1% on those 4,250 combined | 651 | 612 | 659 |

Mini had 40,000 nodes for both Stockfish comparisons. These counts
use cumulative visits at the last completed iteration. The two sets
of positions are disjoint. The narrow rule gained 13 matches on the
larger set, 11 of them on captures or promotions. The improvement in
ranking quiet moves translated to very few extra quiet choices.

The broad rule found 33.Rc3 in the earlier example, spending 12,866
visits on it instead of 60. But in
`4r1k1/6p1/3p3p/2pP4/1r2N2n/4Q2P/R4N1q/2B2K1B b - - 0 34`,
it reached depth 13 and chose 34...Qe5. Adaptive found 34...Rf8 at
depth 12. The broad rule spent only 93 visits on Rf8, down from
14,797. With a fresh 160,000 nodes per forced move Stockfish scored
Qe5 at −363 cp and Rf8 at +18 cp for Black. The narrow rule kept
Adaptive's choices in both examples.

### Matches against Adaptive

I used separate opening sets for each 800-game match at 1+0.01,
reversing colors for each pair. All engines ran single-threaded, with
12 games in parallel and some CPU time shared with other tests. I
unpacked the native launchers once and verified openings, colors,
terminations and decisive results against the PGNs. The approximate
95% intervals use the standard error of the opening-pair scores.

| Rule | Wins | Draws | Losses | Elo | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Within 100 | 145 | 474 | 181 | −15.65 | −30.98 to −0.37 |
| Within 25, first set | 163 | 492 | 145 | +7.82 | −6.83 to +22.49 |
| Within 25, second set | 161 | 455 | 184 | −9.99 | −25.13 to +5.11 |
| Within 25, combined | 324 | 947 | 329 | −1.09 | −11.62 to +9.44 |

The first positive estimate did not replicate. Neither ranking rule
went into the playing engine. The bench command agreed with python-chess
on all 132,527 quiet moves and check flags in the 5,000 test positions.

## Expected cutoffs and evaluation corrections

I screened 11 variations of late move reduction against Adaptive. The
search predicts a cutoff at the child of a reduced probe. Ordinary
zero-window searches alternate that prediction between parent and child.
The size of the evaluation correction is the absolute difference between
the raw network evaluation and its value after history adjustments,
before substituting a transposition table score.

Four settings went through a second comparison. Each changes the
reduction by one ply on late quiet moves outside the principal variation,
excluding positions in check, checking moves and nodes previously marked
as principal variation nodes. The first two settings reduce more when
a cutoff is expected. The third reduces less regardless of cutoff
prediction. The last adds the requirement of a negative move score to
the cutoff prediction.

| Condition | Mean opening depth | Puzzle starts | Validation matches | Teacher below 1% |
| --- | ---: | ---: | ---: | ---: |
| Adaptive | 14.16 | 924 | 2,121 | 687 |
| Expected cutoff, correction below 40 | 14.16 | 926 | 2,121 | 718 |
| Expected cutoff, correction below 16 | 14.23 | 927 | 2,104 | 711 |
| Correction at least 48 | 14.24 | 921 | 2,125 | 690 |
| Expected cutoff, correction below 24, negative score | 14.28 | 927 | 2,122 | 686 |

The second comparison used 128 openings at 130k nodes, 1,000 puzzles
at 30k and the remaining 4,200 validation positions at 16k. Stockfish
used 40k. The last rule fit in 31,811 bytes. It preserved agreement
on average, with 183 newly matched choices and 182 lost matches.

### Where the saved nodes went

I counted visits inside the last rule's eligible branches, including
re-searches. I counted only completed branches and excluded nested
ones from the visit totals. With the counters enabled the per-depth
profiles matched the uninstrumented versions exactly. Both engines
spent 16,640,000 nodes across the openings.

| Completed branches | Adaptive | Cutoff rule |
| --- | ---: | ---: |
| Visits inside eligible branches | 838,787 | 676,649 |
| Share of total visits | 5.04% | 4.07% |
| Visits inside all non-checking, non-PV reduced quiet branches | 6,489,447 | 6,453,196 |
| Visits in their initial probes that failed low | 5,028,657 | 4,987,645 |

The two counters use different boundaries. The first includes moves
whose normal reduction is zero. The second includes only positive
reductions, across all move scores and correction sizes. An initial
probe that fails low still provides information needed for pruning.
Treating every such visit as waste would overstate the opportunity.

For a broader look I split the reduced probes by expected cutoff, move
score, evaluation correction and whether the probe reached beyond
quiescence. In Adaptive, one group accounted for 1,164,793 visits in
failed probes, or 7.00% of the total budget. These moves had a negative
score, no predicted cutoff and at least one ply of regular search left
after reduction. Just 1,134 of 531,065 outermost completed branches
in that group eventually cut off. This gives us a group to investigate.
It cannot tell us how many cutoffs a shallower search would miss.

### Fixed-depth check

The median paired cost of reaching depth 12 on an opening fell 0.41%
with the cutoff rule. Yet the total across those same openings rose
1.42%. I therefore stopped all four builds immediately after depth 12
on every position. These totals include aspiration retries and exclude
the cost of evaluating quiet candidates before search.

| Build | Nodes on 1,878 positions | Change | Puzzle starts out of 1,000 | Stockfish matches out of 750 |
| --- | ---: | ---: | ---: | ---: |
| Adaptive | 44,677,663 | | 920 | 398 |
| Within 100 | 45,414,234 | +1.65% | 915 | 414 |
| Within 25 | 44,730,832 | +0.12% | 913 | 409 |
| Expected cutoff, correction below 24, negative score | 44,790,154 | +0.25% | 918 | 399 |

The totals give each node the same weight, so expensive positions
matter more. With 5,000 paired bootstrap resamples of the openings,
the approximate 95% interval for the change in total opening nodes
with the cutoff rule ran from −4.29% to +7.80%. These measurements
leave room for a small gain or loss.

In a fourth match on another 400 opening pairs, the cutoff rule won
164, drew 469 and lost 167 at 1+0.01. That gives **−1.30 Elo** against
Adaptive, with an approximate paired 95% interval from −16.15 to
+13.54. These games cannot establish that the strengths are equal.

After the matches I timed depth 12 on the 128 openings, with one
warmup per engine and six pairs in randomized order. Each run had to
reproduce its saved profile. The cutoff build took longer in all six
pairs. Median elapsed time rose from 1.512 to 1.563 seconds (+3.4%).
I kept Adaptive unchanged. A smaller share of visits in the targeted
branches did not yield a cheaper search overall on this machine.

## December 31 tuned Mini

The time-control experiments on December 30 used a different search from
the saved `quark-mini-final-tm` launcher. At `fcd8ef2` I reproduced that
launcher byte for byte with the default search. Adding `--search adaptive`
reproduced the executable code section of the `u16_o9` match binary.
Both used identical weights from the first epoch of `warm_h128_avonly`.
Adding Elo estimates from earlier tests does not establish a direct score.

`make mini-tuned` now builds the 128-unit network with Adaptive and
the tuned clock. The launcher and profiling commands are in the
[build instructions](README.md#building-the-engines). The weights
are in `nnue/mini/avonly/`. The network header specifies a divisor
of two for threat weights. The old benchmark loader accepted only four.
The loader, scalar evaluation and SIMD evaluation now agree with the
packed runtime. The packer rejects a mismatched divisor or row count.

### Where search time went

I screened 15 changes to late quiet probes outside the principal
variation. The earlier observation that many negative-history moves
failed low held some promise. Reducing these moves one ply more at
predicted non-cut nodes raised mean depth on 128 openings from 14.42
to 14.56 at 130k nodes. On the larger puzzle set the same rule lost
eight correct first moves. A broader variant reduced moves with scores
below 3,000. It cost five correct puzzle starts and 23 teacher matches.

| Rule | Median nodes to depth 12 | Starts at 30k out of 1,000 | Teacher matches out of 4,200 | Teacher below 1% |
| --- | ---: | ---: | ---: | ---: |
| Tuned Adaptive | 38,933 | 925 | 2,129 | 663 |
| Negative score | 38,237 | 917 | 2,140 | 674 |
| Score below 3,000 | 35,946 | 920 | 2,106 | 675 |
| Negative score with noisy hash move | 38,933 | 923 | 2,127 | 662 |
| Exchange test using reduced depth | 39,180 | 927 | 2,121 | 657 |

Mini used 16k nodes against 40k for Stockfish on the validation
positions. The opening median counts missing depth 12 at 130k. I kept
the existing pruning rules.

### Evaluation cache

The index selects one of 524,288 slots with the low 19 bits of the
position hash. The remaining 45 bits fit in one word alongside a
signed 16-bit score and a tactical flag. The second word holds the
opposing attack map. This retains all 64 bits of key comparison in an
8 MiB cache, down from 12 MiB. A zero signature always misses and
out-of-range scores bypass storage.

Mini starts both table loads as soon as the child hash is ready. It
then updates the accumulator for the main piece move before any king
orientation refresh. The attack map, score and tactical flag needed
by the search stay the same. Across 128 openings, 1,000 puzzles and
4,200 validation positions, all 59,753 completed iterations matched
the previous profiles byte for byte, including visits by root move.

After the comparison matches I ran the 24-position benchmark on this
Ryzen 7 7840HS in randomized order, with one warmup and ten measured
runs per build. All four builds visited 1,894,039 nodes.

| Adaptive with 128 units | Median million nodes/s | Evaluation cache |
| --- | ---: | ---: |
| Before | 3.485 | 12 MiB |
| Prefetch evaluation | 3.622 | 12 MiB |
| Also defer the main piece update | 3.692 | 12 MiB |
| Also compact the cache | 3.671 | 8 MiB |

The last version gives up about 0.6% of the measured peak to save
4 MiB per process. It ran 5.3% faster than the starting build here.
The native launcher is 32,197 bytes and the portable launcher is
32,123 bytes. Both satisfy the 32,768-byte limit.

### Direct matches against December 27

The optimized Mini scored **+296.9 Elo** in 2,000 games against the
30,514-byte December 27 launcher. The approximate paired 95% interval
was +281.9 to +312.9. Reaching +340 would require 1,752.5 points under
these conditions. Mini earned 1,693.5. This measures the current build
at one time control and leaves the attainable ceiling open.

| Challenger | Opening set | Wins | Draws | Losses | Elo | Paired 95% interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Saved final-tm | A | 680 | 247 | 73 | +244.6 | +224 to +267 |
| Adaptive, same weights and clock | A | 688 | 262 | 50 | +262.2 | +243 to +283 |
| Optimized Adaptive | A | 731 | 230 | 39 | +295.9 | +275 to +319 |
| Optimized Adaptive | B | 735 | 225 | 40 | +297.9 | +277 to +321 |

Fastchess ran 12 games at a time, one thread per engine, with one
second plus 10 ms per move. Each set used 500 different eight-move
openings with colors reversed. Set A used rounds 2451–2950 of the
comparison book. Set B came from a separate shuffle of 8moves_v3
with previously used opening lines filtered out. After an interruption
in B I kept 340 complete pairs, dropped two single games and replayed
from pair 341. I checked the opening moves, game lengths, results and
final positions against the PGNs. There were no time forfeits.

For each opening I averaged the two game scores. I converted the mean
and the endpoints of its normal interval (±1.96 standard errors) to
Elo using 400 log10(p / (1 − p)). On set A, optimization improved
the score by 2.70 ±2.26 percentage points across the same pairs.
Background load varied between matches, so this comparison cannot
isolate the Elo value of a 5.3% speed increase.

A second check uses only the fact that pair scores lie in [0, 1].
Assuming independent opening pairs and a true mean of at least
q = 0.876229 (+340), the Chernoff bound on a result as low as
p = 0.84675 is exp(−1000 × D(p ∥ q)) = 0.0233 rounded up. Here
D(p ∥ q) = p ln(p/q) + (1−p) ln((1−p)/(1−q)). Shared CPU load
can weaken the independence assumption. This tests a particular
build and match setup. It cannot rule out a stronger 32 KiB engine.

### What the lost games reveal

I replayed the 50 losses in the Adaptive match before optimization.
For all 2,821 Mini turns after book through move 70, I ran Stockfish
dev `feb944e2` twice at 12k nodes, unrestricted and forced to the move
played. I ranked the score gaps after mapping each score in centipawns
to 1 / (1 + exp(−cp / 100)). I repeated the top two per game at 160k
and kept the larger gap. In 27 cases the best move scored at least
−100 cp, the game move at most −100 cp and the gap at least 100 cp.
Of those, 23 best moves were quiet. With fresh tables Mini found 8 of
the 27 at 40k nodes and 18 at 320k. At 640k Stockfish still classified
25 of the 27 as costly. At 1.28M nodes Mini matched 19 of those 25 and
chose only one move that Stockfish scored at least 100 cp worse.

In round 278, Mini played 30...b5 after reaching depth 15 in 53 ms.

```text
1r5r/1p3p1P/3p4/4p1k1/3PPpp1/8/PP3PP1/1K3R1R b - - 0 30
```

A fresh Mini search preferred 30...Kg6 at depths 15–21 and switched
to 30...Rbe8 at depth 22, even though Kg6 had received 59.5% of the
nodes. It returned to Kg6 at depth 24 after 2,392,851 nodes. Forced
Stockfish searches at four million nodes scored Kg6 at −152, Rbe8 at
−268 and b5 at −354 cp. Kg6 offered the best defense in this test.
The scores give no assurance of a draw. Blindly keeping the previous
iteration's choice would also discard good switches. Among 99 changes
on 750 probe positions, the last choice matched Stockfish 38 times
and the prior one 20 times. On 35 switches in 1,000 puzzles those
counts were 26 and two.

### How much history to keep

To approximate the original game state I searched earlier turns to the
completed depths in the PGN and retained both tables and histories.
The replay omits unfinished iterations. It reproduced 17 game moves
on the 25 costly positions and matched Stockfish on three. Halving
quiet and continuation history at the critical turn raised the latter
count to ten but increased total nodes from 1,341,697 to 1,534,937
(+14.4%). These positions were selected from losses.

I then sampled one turn per game from the first 160 pairs of the
optimized match on A, choosing the turn by round number regardless
of result. Mini searched earlier choices at 16k nodes and the sampled
turn at 40k. Halving history on that turn changed 69 of 320 moves and
reduced matches with 80k Stockfish from 187 to 182. Scoring both moves
separately at 80k gave 12 gains and 11 losses of at least 50 cp.
Clipping each change to ±100 cp gave a mean gain of 0.07 cp.

Applying the same discount on **every** turn produced 151 wins,
479 draws and 170 losses against the optimized engine on another
400 opening pairs at 1+0.01. That gives −8.3 Elo with a paired
95% interval from −22.6 to +6.1. I kept the original histories.

### Draws and repetition

Of the 455 draws in the optimized matches, 363 ended by repetition,
63 by insufficient material, 25 by the fifty-move rule and four by
stalemate. One fifty-move draw also qualified as a repetition.

In each of the 364 games with a repeated final position I went back
to the first of its three occurrences and examined Mini's next turn.
Fourteen moves were forced. I supplied the entire move history to
Stockfish and let it search all alternatives to the played move at
120k nodes. In 216 of 350 positions the best alternative scored
at least zero, but only four reached +50 cp. Another move could
still lead to a repetition. Declining the draw would often mean
playing on in an equal position or accepting a worse one.

I tried a 36 cp repetition penalty from the root player's perspective
when at least eight pieces remained. On set A this scored 755 wins,
196 draws and 49 losses against December 27, **+305.5 Elo** with a
paired interval from +284.1 to +328.8. Repetition draws fell from 187
to 129. The change added 24 wins and ten losses, worth seven points
in 1,000 games. The paired score difference of +0.70 ±2.35 percentage
points is inconclusive. I left this rule out of `mini-tuned`.

### Earlier chances in drawn games

For each draw I selected the first post-book turn with Mini's highest
reported score among turns with more than one legal move. Stockfish
at 160k nodes gave Mini at least +100 cp in 64 of 455 games. Starting
there, I checked up to 12 Mini choices per game at 40k nodes, then
rechecked the largest change in the transformed score at 320k. I used
the whole game history for these searches. In 26 cases Stockfish gave
the best move at least +100 cp, the game move at most +30 cp and the
gap at least 100 cp. **23 of the 26 preferred moves were quiet.**
A positive evaluation alone does not prove a forced win.

I collected those 26 positions with the 25 defenses from the losses.
Here is how often a fresh Mini search matched the deeper Stockfish move
and how often that move received less than 1% of Mini's nodes.

| Mini budget | Defenses matched | Defenses below 1% | Conversions matched | Conversions below 1% |
| --- | ---: | ---: | ---: | ---: |
| 40k | 7 | 5 | 5 | 8 |
| 80k | 8 | 4 | 6 | 7 |
| 160k | 15 | 2 | 12 | 3 |
| 320k | 18 | 2 | 18 | 3 |
| 640k | 19 | 2 | 18 | 1 |

These positions were selected for mistakes. The replay starts from
the FEN and omits prior moves. At 40k nodes Mini missed 39 teacher
moves and spent less than 1% on only 13 of them. That makes the
evaluation of already explored lines worth investigating alongside
move ordering. At 640k nodes only three teacher moves still received
less than 1%. More aggressive pruning could easily hide these moves.
