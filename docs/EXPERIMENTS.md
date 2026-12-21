# Quark experiment log

These experiments measure search speed and playing strength while keeping
the mini executable within 4,096 bytes. Phases 1–7 ran on December 19, 2026.

## Phase 10 · CCRL rating estimate, December 20, 2026

These are anchored estimates, not CCRL ratings. CCRL ratings come from
BayesElo over the testers' own pool at the list conditions (40/15 or Blitz
2+1 scaled to an i7-4770K, 128/256 MB hash, book to 12 moves, EGTB, ponder
off). Here Quark played Stockfish 19, whose published CCRL ratings serve as
the anchor: 3628 ±10 at 1 CPU and 3649 ±15 at 4 CPU on the 40/15 list
(computed December 18, 2026), and 3792 ±9 at 1 CPU and 3805 ±21 at 8 CPU on
the Blitz list (computed December 12, 2026). The estimate adds the measured
logistic Elo gap to the anchor rating.

Matches ran on the Ryzen 7 7840HS with fastchess alpha 1.8.3, the 99-line
fastchess `openings.epd` suite in both colors, 64 MiB hash per engine, draw
adjudication at move 40 (10 moves within 10 cp) and resignation after 6
moves above 1000 cp, and no tablebases. Single-thread games used eight
concurrent games pinned to one logical CPU per physical core.

### Single thread

| Match | TC | W/D/L | Score | Elo vs SF19 |
|---|---|---:|---:|---:|
| Quark 1T vs SF19 1T | 2+0.02, 40g | 0/5/35 | 6.25% | −470 ±181 |
| Quark 1T vs SF19 1T | 20+0.2, 100g | 0/27/73 | 13.50% | −323 ±52 |
| Quark 1T vs SF19 1T | 60+0.6, 60g | 0/16/44 | 13.33% | −325 ±69 |

The gap at 20+0.2 and 60+0.6 agree, while the bullet-clock gap is much
larger, so the estimate uses the two longer clocks: 21.5 points in 160 games
(13.44%) is −324 Elo against SF19. Quark drew 43 of those games but won none.
Adding the gap to the anchors gives **≈3304 on the CCRL 40/15 scale**
(3628 − 324) and **≈3468 on the CCRL Blitz scale** (3792 − 324), with roughly
±50 Elo of statistical and time-control-transfer uncertainty.

A Stockfish `UCI_Elo` ladder was tried first and discarded as an anchor. At
2+0.02 Quark scored 98.8% against Elo 2600, 80.0% against 2800, 51.2% against
3000 and 37.5% against 3190 (40 games each), but at 20+0.2 it scored 64.5%
against Elo 3000 (47/35/18 in 100 games, +104). That pairing puts the limited
engine 427 Elo below full SF19 at this clock, not the ~792 implied by its
label against SF19's Blitz rating. Its move is picked at a fixed search
depth, so at short clocks the search barely passes that depth and the label
compresses. The ladder is only calibrated near its 120+1 reference clock.

### Multithreaded (8 threads)

| Match | TC | W/D/L | Score | Elo |
|---|---|---:|---:|---:|
| Quark 8T vs Quark 1T | 10+0.1, 60g | 35/22/3 | 76.67% | +207 ±65 |
| Quark 8T vs SF19 8T | 10+0.1, 40g | 0/8/32 | 10.00% | −382 ±115 |

At equal thread counts the direct anchor gives **≈3423 on the CCRL Blitz
8-CPU scale** (3805 − 382), or ≈3267 against the 40/15 4-CPU anchor. The
same-binary gain (+207) instead implies ≈3512 (40/15) or ≈3675 (Blitz)
against a 1-thread pool. The two routes differ because they imply Stockfish
gains about +265 Elo from 8 threads at 10+0.1 — far more than the +13 (Blitz,
1→8 CPU) and +21 (40/15, 1→4 CPU) premiums in CCRL's own lists, where longer
clocks and pool composition compress the thread premium. The direct
equal-thread match is the more defensible multithreaded figure, but with
only 40 games its uncertainty is about ±120 Elo. In short, Quark's parallel
search gains real strength (+207 over itself at 1T), yet at equal resources
it remains roughly 380 Elo below Stockfish 19, much as at 1 thread.

To repeat the single-thread anchor at the middle clock:

```sh
taskset -c 0,2,4,6,8,10,12,14 fastchess -engine cmd=./quark name=Quark \
  option.Threads=1 option.Hash=64 -engine cmd=~/sf-src/src/stockfish \
  name=SF19 option.Threads=1 option.Hash=64 -each tc=20+0.2 -rounds 50 \
  -repeat -openings file=~/fastchess-src/app/tests/data/openings.epd \
  format=epd order=sequential -concurrency 8 \
  -draw movenumber=40 movecount=10 score=10 \
  -resign movecount=6 score=1000 -pgnout file=st-full-20.pgn -recover
```

## Phase 9 · Evaluation, move ordering and extensions, December 20, 2026

The baseline is the phase 8 build with worker voting. The full engine now
tries a validated hash move before generating a list. It scores captures
and promotions first, tests each exchange when it reaches the front, and
defers losing captures until after quiet moves. Quiescence outside check
skips quiets and losing captures. The full generator still handles perft.
This follows the ordering used by [Reckless](https://github.com/codedeliveryservice/Reckless/blob/main/src/movepick.rs).

The evaluator counts the union of each side's attacks, including defended
pieces. A square contributes once even when several pieces attack it.
The packed weights are +7 in the middlegame and −2 in the endgame. I chose
small weights after comparing features against Stockfish 19 static scores
on Quark self-play positions. On 12,871 separate positions from Lily's
blunder suite with absolute Stockfish scores below 450 cp, mean absolute
disagreement fell from 147.49 to 146.67 cp after calibrating score scale
and side-to-move offset on the self-play sample. This measures agreement
with another evaluator. Playing strength needs a match.

The singular search now challenges the table move at its score minus
one unit per ply, up from half a unit. Following the stricter multicut
test in [PlentyChess](https://github.com/Yoshie2000/PlentyChess/blob/main/src/search.cpp),
an alternative must fail high at a threshold at least as high as beta.
The cutoff returns that threshold. The alternatives remain at half depth.

### Work per benchmark

| Counter | Phase 8 | Phase 9 |
|---|---:|---:|
| Nodes | 6,342,186 | 6,197,857 |
| Nodes eligible for quiet moves | 1,400,464 | 1,359,876 |
| Quiet lists generated | 1,400,464 | 743,594 |
| Quiet moves scored | 34,499,819 | 19,972,885 |
| Exchange tests for ordering | 6,221,879 | 4,231,500 |
| Multicuts / singular tests at depth 4–5 | 22,502 / 52,458 | 17,080 / 55,628 |
| At depth 6–8 | 12,638 / 29,804 | 9,625 / 32,147 |
| At depth 9 and above | 2,448 / 7,509 | 1,502 / 7,279 |
| Longest line in plies | 41 | 50 |

Staging skipped quiet generation at 45.3% of eligible nodes. Across the
whole benchmark, Quark scored 42.1% fewer quiet moves and ran 32.0% fewer
ordering exchange tests. Eight alternating runs per build on CPU 6 gave
4,482,112 and 4,633,912 median NPS (+3.4%). The search trees differ.

### Timed depth comparison

Each engine searched the same 100 openings with 100 ms per move, a fresh
16 MiB hash and one logical CPU per physical core. I reversed the order on
alternate positions. The table uses the last UCI depth report without an
upper or lower bound. Engines differ in how they count nodes, reduce late
moves and extend promising lines, so depth alone cannot rank them.

| Build | 1 thread depth | 1 thread NPS | 8 threads depth | 8 threads NPS |
|---|---:|---:|---:|---:|
| Phase 8 | 14.18 | 3,973,068 | 15.34 | 28,802,788 |
| Phase 9 | 13.76 | 4,230,738 | 15.24 | 30,835,380 |
| Stockfish 19 | 14.94 | 1,031,563 | 16.09 | 7,228,560 |

To compare the current build with the local Stockfish checkout, run

```sh
taskset -c 0,2,4,6,8,10,12,14 python3 scripts/threads.py ./quark ~/fastchess-src/app/tests/data/openings.epd --compare ~/sf-src/src/stockfish --threads 1 8 --ms 100
```

### Single-thread matches

Each trial faced phase 8 at 1+0.01 with 16 MiB per engine. Fastchess
played the 100 phase 3 openings in both colors. Trials ran in pairs with
four concurrent games each on separate sets of physical cores. Some
builds and verification runs overlapped the matches. The estimates are
uncorrected for selecting among several trials on the same openings.

| Trial | Wins | Draws | Losses | Score | Fastchess Elo |
|---|---:|---:|---:|---:|---:|
| Separate pawn and non-pawn correction tables | 51 | 96 | 53 | 49.50% | −3.47 ± 34.15 |
| Bonus for attacking more valuable pieces | 53 | 86 | 61 | 48.00% | −13.90 ± 34.10 |
| Controlled squares | 68 | 75 | 57 | 52.75% | +19.13 ± 36.24 |
| Wider singular margin | 62 | 82 | 56 | 51.50% | +10.43 ± 33.08 |
| Smaller margin for exact table scores | 59 | 77 | 64 | 48.75% | −8.69 ± 35.32 |
| Staged move generation | 50 | 93 | 57 | 48.25% | −12.17 ± 29.50 |
| Staging, controlled squares and wider margin | 58 | 78 | 64 | 48.50% | −10.43 ± 33.08 |
| Same three changes with stricter multicut | 65 | 92 | 43 | 55.50% | +38.37 ± 32.27 |

At 5+0.05, the combined build with stricter multicut scored 6 wins,
15 draws and 3 losses (56.25%, +43.66 ± 73.17 Elo). Six games ran at
once. The 12 positions in `tests/openings.fen` have no overlap with the
100 used above. This sample is too small to confirm an Elo gain.

### Tactical tradeoff

On Lily's 300 Win At Chess positions, the combined build solved 204
at 25 ms per position, down from 212 for phase 8. I also tested limits
on extensions using the same suite, one thread and a cold hash per
position. All variants below the combined build change just one rule.

| Build | Bench nodes | Solved at 20k nodes | Solved at 100k nodes |
|---|---:|---:|---:|
| Phase 8 | 6,342,186 | 146 | 205 |
| Combined with stricter multicut | 6,197,857 | 142 | 198 |
| Cap double and triple extensions at root depth + 2 | 4,939,685 | 140 | 203 |
| Cap double and triple extensions at root depth + 4 | 5,843,392 | 142 | 209 |
| Remove triple extensions | 6,827,847 | 146 | 206 |
| Start singular search at depth 6 | 5,628,528 | 149 | 211 |

Delaying the singular search to depth 6 solved the most tactics, but
scored 58 wins, 68 draws and 74 losses against phase 8 at 1+0.01
(46%, −27.85 ± 33.94 Elo, eight concurrent games). I kept the depth 4
threshold for match play. The tactical regression remains open.

`make check` passed. The 4,088-byte mini was byte-identical to phase 8.
The sanitized move picker test compared 6,897,768 moves over 72,277
positions. I replayed all 1,824 games with python-chess to check legality,
results and color pairing. A separate 180-search test varied the worker
count, node limit, stop and ponder commands.

## Phase 8 · Parallel search, December 20, 2026

At `5bb725c`, workers already shared a transposition table. Only the main
worker contributed to UCI node counts and chose the final move. Helpers
could influence that choice through table entries, even when the reported
NPS looked flat.

I used Stockfish's worker selection in `src/thread.cpp` at `edb0d9d` as
a reference. Quark sums the completed depths supporting each move and
reports the deepest result for the winning move. A mate takes precedence.
An interrupted iteration has no vote. Fixed-depth searches still use the
main worker. Helpers publish node counts in batches of 4,096 and add the
remainder before the final report. The main worker still uses its own
node distribution to allocate time.

### Thread scaling

Each run started a fresh engine with 16 MiB of hash. The script reversed
the order of thread counts on alternate positions. These are means over
the 100 phase 3 openings with 100 ms per move, using one logical CPU per
physical core and no concurrent match.

| Threads | Reported NPS | Completed depth |
|---:|---:|---:|
| 1 | 4,099,942 | 14.28 |
| 2 | 8,185,671 | 14.67 |
| 4 | 16,254,234 | 14.94 |
| 8 | 31,103,337 | 15.48 |

NPS includes work repeated across threads. The last single-thread report
is from the last completed iteration. The parallel report also counts
nodes from the interrupted iteration, using the score from a completed one.
To repeat with the same CPU layout and Fastchess opening file, run

```sh
taskset -c 0,2,4,6,8,10,12,14 python3 scripts/threads.py ./quark ~/fastchess-src/app/tests/data/openings.epd --ms 100
```

The native single-thread bench matched `5bb725c` at 6,342,186 nodes.
Six alternating runs per build on CPU 6 gave median NPS of 4,240,346
before and 4,526,956 after, with substantial variation between runs.
At one thread, both builds also agreed on every score, move and node
count through depth 12 on all 100 openings (12,371,747 nodes each).
`make check` passed and the 4,088-byte mini was byte-for-byte unchanged.

### Matches

Fastchess alpha 1.8.3, 16 MiB per engine, two games at a time on the eight
physical cores of the Ryzen 7 7840HS. The first two tests used the 100 phase 3
openings in both colors at 0.35+0.004. The short clock makes these
screening results sensitive to thread startup and scheduling.

| Four-thread candidate vs | Clock | Wins | Draws | Losses | Score | Fastchess Elo |
|---|---|---:|---:|---:|---:|---:|
| Four threads at `5bb725c` | 0.35+0.004 | 60 | 85 | 55 | 51.25% | +8.69 ± 31.45 |
| One thread, same binary | 0.35+0.004 | 143 | 48 | 9 | 83.50% | +281.68 ± 46.22 |
| One thread, same binary | 5+0.05 | 13 | 11 | 0 | 77.08% | +210.72 ± 93.08 |

The equal-thread result leaves the effect of worker voting unresolved.
The other two matches measure the benefit of extra CPU resources. The
longer match used the 12 fresh positions in [openings.fen](../tests/openings.fen)
in both colors. Four threads averaged depth 17.42 on the first move versus
16.67 for one thread. With only 12 pairs, the size of that strength gain
is uncertain. Replaying all 424 games with python-chess confirmed the
opening pairs, legal moves and final results.

## Phase 7 · Overlap evaluation with the transposition table read

The full engine searched **9.3% more nodes per second** with the same
6,342,186 bench nodes. Median throughput rose from 4,042,184 NPS at
`a8a40cd` to 4,419,641 NPS. The new build was faster in all ten pairs.
I ran `taskset -c 6 python3 scripts/bench.py --runs 10` with the two
native binaries on a Ryzen 7 7840HS, GCC 16.2.1, with no concurrent match.

`Board::make()` already requests the child table entry. Previously the
search waited for the probe before evaluating the board. It now uses that
wait to compute the raw score unless the side to move is in check. A table
cutoff still skips correction history and the write to `stack_eval`.
This cost 479,135 extra evaluations on top of 5,609,771 in the baseline.

Separate timer profiles sampled the instruction pointer about every 51 µs
and used GCC debug information to include inlined calls. On the baseline,
evaluation took 21.9% of samples, the table probe 19.6% and move scoring
15.3%. The non-pawn piece loop accounted for 72% of evaluation samples.
With early evaluation, the probe fell to 10.5% and evaluation rose to
25.9%. A separate 4,096-entry evaluation cache added 64 KiB per worker
and only about 2% over early evaluation in a four-run trial. I left it out.

With 16 MiB of hash and one thread, both builds returned identical scores,
best moves and node counts at each depth through 12 on the 100 phase 3
openings, totaling 12,371,747 nodes each. The x86-64 v1 builds also agreed
at 6,451,384 bench nodes. The native UBSan bench and `make check` passed.
Mini remained byte-for-byte identical at 4,088 bytes.

Against `a8a40cd`, the new build scored **69 wins, 66 draws and 65 losses**
at 1+0.01. Fastchess reported **+6.95 ± 37.12 Elo**, leaving the strength
change unresolved. The match used the phase 5 setup with colors reversed
for each opening. All games ended normally. On the first move from each
opening, the new build reached a mean depth of 12.69 in 57.77 ms versus
12.51 in 57.89 ms. It searched deeper in 17 positions, matched depth in
82 and finished shallower in one.

## Phase 6 · Draw rules, promotions and king evaluation

The first full build with all five fixes scored **54 wins, 88 draws and
58 losses** against `0ba409f` at 1+0.01. Fastchess reported **−6.95 ± 28.94
Elo**. The match used the phase 5 setup and openings. It preceded the final
code compaction. Both builds of the candidate searched 6,342,186 native
bench nodes. The result leaves the strength change unresolved.

The full native and x86-64 v1 builds both reached 4,865,609 nodes at
start-position perft depth 5. The v1 bench searched 6,451,384 nodes.
Compiling the native build with `-ffp-contract=off` reproduced that count.
Use the same target and floating-point flags for node comparisons.

Mini and its reference both searched 7,121,565 nodes. Mini uses the
halfmove clock to index game history, shares the repetition, promotion
and king evaluation fixes, and omits the TT prefetch to fit in 4,088 bytes.
Legal en passant hashing and insufficient-material detection are full-only.

## Phase 5 · Pawn cache, search and time management

Against `be9dd68`, the native build scored **57.75%** in 200 games at
1+0.01. Fastchess reported **+54.29 ± 38.93 Elo**. All games ended in
mate or a draw. No best-move/PV mismatch warnings came from the new build.
The result measures the combined changes, including clock allocation.

### Matches

Fastchess alpha 1.8.3, one thread and 16 MiB per engine, six games in
parallel. Each row used the same 100 openings as phase 3, once in each color.
The final match overlapped some builds and correctness checks. Results at
longer clocks and on independent openings remain unverified.

| Candidate | Opponent | Wins | Draws | Losses | Score |
|---|---|---:|---:|---:|---:|
| Initial cache, correctness and clock changes | `be9dd68` | 79 | 69 | 52 | 56.75% |
| Two entries per hash bucket | Same build without buckets, both keeping the last completed PV | 62 | 82 | 56 | 51.50% |
| Fixed-point reductions with cut-node and improving adjustments | Two-entry table | 49 | 88 | 63 | 46.50% |
| Score remaining moves after the hash move | Two-entry table | 73 | 68 | 59 | 53.50% |
| Final combined build | `be9dd68` | 84 | 63 | 53 | 57.75% |

The two-entry table and delayed scoring results individually include zero
within Fastchess's reported Elo intervals. Delayed scoring allows history
updates during the first search to affect subsequent move ordering.
The hash move must appear in the generated list before it gets priority.
The fixed-point reduction trial searched only 5,593,060 bench nodes and
lost its match, so the original reduction formula stays.

### Speed and size

Ryzen 7 7840HS, GCC 16.2.1, native makefile flags. Eight alternating runs
per build on logical CPU 6 with no concurrent match.

| Build | Bench nodes | Median NPS |
|---|---:|---:|
| `be9dd68` | 6,258,791 | 4,035,352 |
| Final | 7,457,099 | 4,035,228 |

Throughput was flat. The final search visits 19.1% more nodes for the
same bench depth. The earlier evaluation and lookup changes alone kept
6,258,791 nodes and raised median throughput 6.9% in a separate eight-run
comparison. The final pawn cache stores both colors in one 32-byte entry.
The 1,024 entries occupy 32 KiB per worker, down from 48 KiB. Only the
king-distance bonuses need recalculating when a king moves.

Two other trials stayed out. A separate quiescence specialization measured
1.4% slower than its control. Integer quiet-move scoring with a final
division by ten changed the tree from 6,258,791 to 6,058,677 nodes.
Rounding can affect move ordering even when the weights look equivalent.

Mini shrank from 4,096 to 4,069 bytes. It shares the legal move count with
the history update loop, omits worker synchronization and uses a name order
selected for LZMA compression. Mini and its parity build both searched
6,321,439 nodes. The full native and x86-64 v1 builds agreed on bench and
depth-5 perft. UBSan passed the native bench, depth-5 perft and UCI tests.

## Phase 4 · Check evasions and search throughput

The profile pointed to transposition table reads and move selection. The full
engine now filters replies to check before scoring them. A non-king piece
must take the checker or block its ray. The separate en passant path still
uses the resulting board to test legality. A double pawn push only needs to
land on the ray. The search also starts fetching a likely child table entry
earlier, evaluates exchanges using local occupancy and stops sorting pruned
quiet moves when at most one losing capture remains.

Removing illegal options can reorder moves with equal scores. This changed
the benchmark tree, so a build containing only the check-evasion change
served as a second control. With that control, the remaining optimizations
matched the node count, best move and root score on each of 100 opening
positions searched through depth 12 (11,706,685 nodes total).

### Measurements

The new build scored **56.75% against phase 3**, with 76 wins, 75 draws and
49 losses. All 200 games ended normally. Fastchess played the same 100
openings as phase 3 in both colors at 1+0.01, one thread and 16 MiB of hash
per engine. The opponent was the saved phase 3 executable. This is one
short time control, and results at longer controls remain open.

The following medians come from eight runs per build, on logical CPU 6 of
the same Ryzen 7 7840HS. The order reversed each round, with no concurrent
matches. Use this run's phase 3 median for the comparison because CPU
frequency varies between sessions.

| Full build | Bench nodes | Median NPS |
|---|---:|---:|
| Phase 3 | 6,540,309 | 3,965,129 |
| Phase 3 with check-evasion filtering alone | 6,346,974 | 4,132,356 |
| Phase 4 | 6,346,974 | 4,672,380 |

Throughput rose **17.8%** over phase 3. With the same check-evasion
filter and node count, the remaining changes increased NPS by 13.1%.
The native build with BMI2 disabled searched 6,346,974 nodes. With
`-march=x86-64-v2`, both the check-evasion control and phase 4 searched
6,360,465 nodes.

### Validation

- Both the previous and final builds matched python-chess on the legal moves
  in 21,058 positions, including checks, en passant and promotions. The
  comparison used Quark's existing queen-only promotion convention.
- `make check` passed, including five new perft cases. The full build now
  accepts a quoted FEN, e.g. `./quark perft 3 'k7/8/8/3pP3/4K3/8/8/8 w - d6 0 1'`
  returns 217. Start-position depth 5 returned 4,865,609.
- The native UBSan bench and depth-5 perft passed. The parity build uses
  mini's move generator and aspiration settings. Both parity builds searched
  6,072,906 nodes, and the 4,095-byte mini matched the original byte for byte.

## Phase 3 results · 2026-12-19

The full build now keeps each worker's quiet, capture, continuation and
correction histories between moves. Previously every `go` constructed a
fresh `Thread`. Node counters and root move statistics still start at zero
on every search. `ucinewgame` and changing Threads discard the histories.
Send `ucinewgame` between independent games, as `scripts/match.py` now does.

Evaluation took 5,743,953 calls in a 6,540,309-node profile. The full engine
now precomputes material plus piece-square values and short-range attacks,
unrolls the piece-type loop and caches pawn scores per worker. Cache hits
require both pawn bitboards and both king squares to match. Occupancy-dependent
mobility and pawn push threats are still evaluated at each node. The BMI2
slider tables use 107,648 entries instead of 294,912, with one lookup per
bishop or rook. A move selection rewrite showed no clear gain and was dropped.

### Single-thread speed

Ryzen 7 7840HS, GCC 16.2.1, makefile native flags. Six runs per binary on
logical CPU 6 with the order reversed each round, no concurrent matches.
The first two rows have identical bench node counts. The increase over the
previous local build was **33.3%**. The reference engine uses different aspiration windows.

| Build | Bench nodes | Median NPS |
|---|---:|---:|
| Previous local build (phase 2) | 6,540,309 | 2,917,180 |
| Phase 3 full build | 6,540,309 | 3,888,461 |
| Reference engine | 6,072,906 | 2,586,416 |

### Paired games

Fastchess alpha 1.8.3, one thread and 16 MiB hash per engine, six games
in parallel. Each opening was played with colors reversed. Clocks are
seconds per side plus increment per move. Rows are separate experiments.

| First engine vs opponent | Clock | Wins | Draws | Losses | Score |
|---|---|---:|---:|---:|---:|
| Initial lookup tables and loop unrolling vs reference engine | 1+0.01 | 88 | 70 | 42 | 61.5% |
| Persistent histories vs fresh histories, both with pawn cache before slider packing | 0.65+0.008 | 84 | 75 | 41 | 60.75% |
| Final build vs reference engine | 1+0.01 | 113 | 62 | 25 | 72.0% |
| Final build vs reference engine | 3+0.03 | 22 | 15 | 11 | 61.46% |

All 248 games with the final build ended normally. The 3+0.03 run reused
the first 24 openings, so its estimate is less precise. In the 1+0.01 run,
the first move from each of the 100 positions averaged a reported depth of
13.24 in 74.59 ms for the final build versus the reference engine's 12.32 in 75.64 ms. These are short-clock
results on one CPU and one opening suite.

### Checks and reproduction

`make check` runs the full bench and start-position perft at depths 4 and 5
(197,281 and 4,865,609). It also compares mini against a full build using
mini's fixed aspiration window. Both searched 6,072,906 nodes here. The
rebuilt 4,095-byte mini matched the original byte for byte. A separate
comparison to the phase 2 code matched 154,464 evaluations across 1,000
random playouts and one million non-pawn attack masks. The native UBSan
bench passed. With `-march=x86-64-v2`, both old and new builds searched
6,540,308 nodes.

For a new comparison, place the reference engine at `./opponent`.
The following commands use Fastchess's `app/tests/data/openings.epd` in
a sibling checkout. The original file had SHA-256
`421a4efcddb95c3e70b1f9ad6abbeab1edcb6ab8e9ae743d94c42a5d78a6e82a`.

```sh
make quark
python3 scripts/bench.py ./opponent ./quark
fastchess -engine cmd=./quark name=Quark -engine cmd=./opponent name=opponent \
  -each tc=1+0.01 option.Hash=16 option.Threads=1 -rounds 100 -repeat \
  -openings file=../fastchess/app/tests/data/openings.epd format=epd order=sequential \
  -concurrency 6 -pgnout file=quark-opponent.pgn -recover
```

## Phase 1 (abandoned): hand-written C engine

The first attempt used a single C file. It passed perft and had a full
search (TT, PVS, NMP, LMR, singular, ProbCut, unified QS), but:

- bench (same 24 FENs, depth 15): **26,912,743 nodes vs reference engine 6,072,906** —
  ~4.4× more nodes for the same depth, i.e. much weaker search efficiency;
- 8-game mini-match at 50 ms/move lost **0–8**; 50 ms games reached
  depth 12–13 vs reference engine 15–16;
- packed mini source 15.9K chars → **6.6 KB** xz vs the 4095-byte budget
  (the reference mini is 8,885 chars). Golfing the C source down to ~9.4K
  chars while keeping strength looked infeasible.

Goose (Go→C) was investigated first and rejected: toolchain absent on user
machines (mini artifact must self-compile with system gcc/g++), and its
speed claims were layout benchmarks, not search wins.

## Phase 2 · C++ baseline

The project adopted an MIT-licensed C++ engine, minifier, build scripts and
MIT license. The reference benchmark searched 6,072,906 nodes.
The original mini build occupied 4,095 bytes.

### Architecture facts that drive everything

- One unified core: the minifier concatenates `src/*.cpp`, strips text
  between `#ifdef OB` and `#endif` (keeping the `#else` branch), strips
  comments, renames identifiers, folds constants, then `compress.sh`
  sweeps xz params (mf × nice) at build time. `#define OB` and
  `#define OB_MINI` are both defined in `src/chess.cpp`, so the full build
  compiles the union; OB_MINI code (bench, mini `start()` signature) exists
  in full too.
- **Full-only features must live inside `#ifdef OB` blocks** — that strips
  them from mini, keeping the artifact at 4095 bytes. Mini has exactly
  **1 byte of slack** (4095/4096), so any shared-code growth breaks it.
  Two leak traps found: `#if defined(OB) && ...` is *not* matched by the
  stripper (only literal `#ifdef OB` is), and an `#ifdef OB` block placed
  before `#define OB` in the file silently excludes the code in the full
  build.
- The reference search included PVS, TT, razoring, reverse futility,
  null-move, singular+multicut, LMR with history/check adjustments,
  quiet/noisy/continuation/correction histories, SEE pruning, aspiration
  windows, unified QS. Board is **copied per move** (`Board child = board`,
  ~144 bytes); eval is from-scratch packed mg/eg with a byteswap color flip.
- Some pruning experiments drew on Stockfish's search implementation.

### Measurement method

- **Correctness gate:** perft must stay exact (197281 @4, 4865609 @5) and
  bench node count must be *identical* for node-neutral changes.
- **Speed:** interleaved A/B bench runs (alternate binaries) to cancel
  thermal/frequency drift.
- The early strength tests used `python3 scripts/match.py ./quark ./opponent 50 12`
  with 12 openings in both colors and a 16 MiB hash per engine. Treat these
  short 24-game results as preliminary.

- **Bench nodes are NOT strength.** Depth-15 node counts dropped 39% for
  IIR while match strength fell ~90 Elo (IIR just searches shallower).
  Matches decide; bench only gates correctness/speed.

## Experiments

| # | Change | Hypothesis | Bench nodes (d15) | Match vs reference (24g, 50ms) | Verdict |
|---|--------|-----------|-------------------|-------------------------------|---------|
| 1 | LMR `log()` → precomputed table (`REDt[64][64]`, `#ifdef OB`) | libm `log` per reduced move is a hot-path cost | 6,072,906 (identical, by construction) | — (nps-neutral interleaved) | **Keep** (harmless, removes libm from search) |
| 2 | Aspiration delta scaling (`delta += delta/3+4` on fail, `#ifdef OB`; was fixed 9) | Fixed tiny window wastes re-searches on fail-high/low | 6,540,309 (+7.7%) | **54.2%, +29 Elo** (W5 D16 L3) | **Keep** (best-known config; noisy) |
| 3 | TT depth-preferred replacement (store only if new key / deeper / exact) | Always-overwrite thrashes good entries | alone: 6,877,197 (+13%); with #2: 5,913,469 (−2.6%) | with #2: 47.9%, −14 Elo | **Reverted** (hurt alone; combo gain was bench illusion) |
| 4a | IIR depth≥6, no TT move (`#ifdef OB`) | SF-style: reduce when no stored move | 4,705,892 (−28% vs #2) | **39.6%, −73 Elo** | **Dropped** |
| 4b | IIR depth≥4 + QS cap-futility | more aggressive IIR | 3,708,686 (−43% vs #2) | **37.5%, −89 Elo** | **Dropped** |
| 5 | QS capture futility (`eval+306+VALUE[capt]<alpha`, pre-make) | SF QS futilityBase rule | 6,291,219 (−3.8% vs #2) | **25.0%, −191 Elo** | **Dropped.** Prunes checking captures (no gives-check test) and never raises `best` like SF's `bestValue=max(...)` — systematic score bias at every QS node |
| 6 | ProbCut + small-ProbCut (SF constants: beta+241−64·improving, +428) | SF-proven pruning | 6,431,470 (−1.7% vs #2) | 47.9%, −14 Elo | **Parked off** (neutral at 24g; revisit with more games) |
| 7 | PEXT sliding attacks, full-only (`#ifdef OB` + `#if __BMI2__`, hyperbola fallback) | Hyperbola/ray in `attack()` is hot (movegen, eval mobility, `attackers()`) | 6,540,309 **identical**; perft exact | 47.9%, −14 Elo (W6 D11 L7, 24g) | **Keep.** Interleaved nps ~2.63M vs ~2.40M (**+~10%**). Match ≈ aspiration-only run within noise (σ≈35 Elo @24g); node-identical search + faster nps cannot be weaker in theory — true effects of #2/#7 are <30 Elo and need 96+ games to resolve |

### PEXT implementation notes (bugs found & fixed)

- Relevant-occupancy masks must include ray squares **except the terminal
  board-edge square**. First version required `0<r<7 && 0<f<7` for every
  step, which deleted entire rays starting on an edge file (a-file rook got
  rank-only mask). Caught by a standalone equivalence test
  comparing table lookups against the direct formula over 200,000 random
  occupancies. All comparisons passed after the fix.
- Subset enumeration `occ=(occ-mask)&mask` ascending from 0 is correct;
  an early `if(!occ) break` placed before the decrement filled only the
  empty subset (zero tables → broken legality, perft 1,059,028).
- Tables fill from the hyperbola formula itself, so PEXT == hyperbola by
  construction; bench/perft equality is the in-engine proof.
- On Zen 1/2, PEXT is slow (microcoded); compile-time `__BMI2__` gate means
  `-march=native` users on such CPUs get PEXT anyway. Runtime CPUID gate is
  a possible refinement.

## Phase 2 source state

ON: LMR table, aspiration scaling, PEXT (all `#ifdef OB`-gated).
The disabled experiments included IIR, capture futility, continuation
history pruning and ProbCut. The mini build remained identical to the reference build.

## Phase 2 follow-ups

1. **Finish the A+PEXT match** (was 6 games in: W3 D2 L1, discarded) and a
   longer confirmation match (48–96 games) for aspiration scaling alone —
   +29 Elo @24g is within noise.
2. **Test staged toggles one at a time** on top of A+PEXT: main-search
   capture futility (SF: `eval+234+200·depth+VALUE[capt]<alpha`, with
   `legals>0` + `!child.checkers` guards already in the staged code),
   continuation-history pruning (`move_scores < -4000·depth`), ProbCut with
   more games.
3. **Node-identical speed work:** incremental material+PST+phase in
   `Board::edit()` (eval still loops for mobility/threats); remove eval's
   byteswap color-flip by mirroring PST indices per color; cache king
   squares in `Board`. Each must keep bench nodes *exactly* 6,540,309.
4. **Time management:** Quark uses fixed `TIME_SOFT = limit/20` adjusted only
   by best-move node fraction. SF-style scaling (score stability, mate
   scores, complexity) is untested territory at fixed-time matches.
5. **Parameter tuning via matches** (LMR coefficients, futility margins,
   history bonus `min(200d-60,1715)`) — slow, needs SPRT-style runs.

## Lessons

- Bench node count measures search *shape*, not strength. Any depth-cutting
  change (IIR, razoring variants) fakes bench wins. Always match-test.
- SF constants don't transfer blindly: SF's QS futility and IIR assume
  SF's `bestValue` bookkeeping, movepicker stages, and node-type flags
  (followPV/allNode) that Quark's search doesn't have.
- The minifier stripper is line-based and literal (`#ifdef OB` only);
  nested `#if` inside a stripped block ends stripping early at its
  `#endif` — gate carefully and always re-check `make mini` size.
- Interleaved A/B benching is essential: this machine's nps drifts
  ±10% between back-to-back runs.
