# Quark experiment log

These experiments measure single-thread search speed and playing strength while keeping
the mini executable within 4,096 bytes. Results are from December 19, 2026.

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
