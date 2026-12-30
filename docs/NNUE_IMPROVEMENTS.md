# Quark 32 KiB NNUE — Improvement Roadmap & Experiment Log

This document records the measured diagnostics on the baseline `i4_84_2ep.pt`
network, the ranked high-priority improvements, the full backlog of
brainstormed stretch ideas (so nothing is lost), and experiment results.

## 1. Constraints & Baseline

- **Hard limit:** `quark-mini` self-extracting launcher + compressed C++ source
  + compressed network must fit in **32,768 bytes**.
- **Current best baseline (`i4_84_2ep.pt`):**
  - Architecture: `768 -> 84x2 -> 1`, SCReLU, `int4` (`[-7, +7]`), per-neuron
    `absmax` scale, `col`-major nibble packing (`ENC_I4_COL = 5`).
  - Training: 2 epochs (`245M` seen / `199.6M` kept), AdamW (`lr=4e-3 -> 1e-4`,
    `wd=1e-4`), WDL MSE (`wdl_scale=400`), `sparsity_l1=1.5e-4`, `batch=16384`.
  - Validation (`val.bin`, 100k HF rows): `val_wdl_mse = 0.011572`,
    `val_mae_450 = 95.7cp`, `sparsity = 15.0%`.
  - Sizes: `launcher=241 B`, `src_xz=5,385 B`, `net_xz=26,480 B`,
    `packed=32,106 B` (updated mini: `32,279 B`, **489 B free**).
  - Match results ([nnue/README.md](../nnue/README.md)): Pure NNUE vs HCE
    **−65.0 ± 39.3 Elo**; 50/50 Blend vs HCE **+54.3 to +68.6 Elo** (~+120 Elo
    complementary signal).

## 2. Measured Diagnostics on `i4_84_2ep.pt` & Shards

| Finding | Measured Value | Implication |
|---|---|---|
| Queen crushes pawn range | Mean `\|w_ft_q\|`: **P=1.70 (39%z)**, N=2.55, B=2.85, R=3.39, **Q=4.44 (4%z)** | Baking material into `w_ft_q` wastes `int4` precision on pawns. |
| Additive rank-1 structure | `material[c,p,j]` = **54.8%** var; `+ rank + file` = **75.4%** var; 2D residual std `1.83` vs raw `3.69` | Factoring `W = M + R + F + Δ` eliminates massive redundancy. |
| Spatial correlation | Adj file **0.646**, adj rank **0.668**, mirror file **0.557** | 2D prediction + TV/mirror regularization unlock big LZMA savings. |
| Perspective symmetry | **82 / 84** neurons have `wo_stm * wo_ntm < 0` | Almost every neuron acts as a signed difference across sides. |
| Low-rank SVD spectrum | top-16: 73.8%, **top-32: 85.7%**, top-48: 93.0% | High redundancy across hidden neurons. |
| Impossible pawn squares | 2,688 zero weights on pawn ranks 1 & 8 (1,266 B entropy) | Drop them completely from the encoded weight stream. |
| Endgame error gap | `<=10p` (7.5% of val): **MAE450=155.0cp, WDL_MSE=0.03353** vs opening `26-32p`: **66.7cp, 0.00439** | Endgame MSE is **7.6× worse** than opening. |
| High-eval saturation bias | `450–1000cp`: bias **−46.5cp**; `>1000cp`: bias **−189.2cp** | Single output scale / no output buckets compresses winning scores. |
| Mid-training spikes | `i4_84_2ep` step 12000: `95.5 → 108.7cp` (`lr=4.7e-4`); `t176_sp` & `i4_144_half` spiked +13–20cp | Discontinuous `absmax` scaling jumps + STE chatter without EMA. |
| `wdl_game` missing | **100% `255` (missing)** in both `shards-hf-mpv3-110m` and `shards-av-full` | `--wdl-blend` is a no-op on current shards. |
| Shard score skew | HF: median `\|cp\|=72`, p99 `3320`; AV: median `\|cp\|=242`, p99 `1200` | Check HF vs AV impact on both val MSE and Elo. |
| Uncompressed 2D-pred savings | Current col-nibble: **25,808 B** vs 2D avg-pred mod15 nop18 nibble: **24,392 B** (weights only) | **−1,416 B** lossless savings before retraining. |
| Un-retrained `M+R+F+Δ` | `M(448B)+R(2015B)+F(1805B)` + `Δ`: ternary `16.2 KB`, int2 `13.0 KB`, int3 `17.2 KB` (order-0 entropy) | Huge capacity unlock (`H=112–160` potential) once QAT-trained. |

## 3. High-Priority / High-Certainty Plan (Execute First)

### Phase 1: Lossless Compression
- [x] Add `ENC_I4_2D_COL = 8` (2D avg-predictor `((up+left)>>1)` mod 16, skipping
      pawn ranks 1 & 8, col-major nibble-packed) in `export.py` and `mini_eval.h`.
- [ ] Optional: add `ENC_B3_NOP18` / `ENC_T2_NOP18` for ternary experiments.
- [x] Verify bit-exact parity Python ↔ C++ in `test_nnue.py` and measure actual
      `quark-mini` packed byte savings (including `src_xz` decoder delta).
- [x] Slim unused decoders in `mini_eval.h` when packing `quark-mini`
      (`strip_inactive_blocks` in `pack_mini.py`).

### Phase 2: QAT, Optimizer, Loss & Data Pipeline (Isolated Ablations)
Run controlled ablations on RTX 4060 (20M–30M positions each, ~15–25s/run):
- [x] **LSQ (Learned Step Size Quantization)** per-neuron step size vs `absmax`
      *(tested: filled bins uniformly, +1.7 KB without TV; kept `absmax` + TV+mir+L1)*.
- [x] **Shadow weight clipping** (Bullet-style `[-1.98, 1.98]`) *(tested: no-op
      at these weight norms; skipped)*.
- [x] **EMA** of model weights *(tested: eliminated spikes, big AV/MAE gain → **kept**)*.
- [x] **Loss function:** WDL MSE (`p=2.0`) vs power-law (`p=2.5`, `p=2.6`) vs BCE
      *(tested: `pow25/26` worse; BCE neutral → **kept MSE**)*.
- [x] **Optimizer:** AdamW (`beta2=0.999` vs `0.95/0.98`, tuned `eps`) vs Ranger
      *(tested: Ranger much worse; `b95/b98` larger → **kept AdamW 0.9/0.999**)*.
- [x] **Rate-distortion regularization:** 2D spatial Total Variation (`TV`) +
      mirror-file symmetry penalty vs `sparsity_l1` *(**kept** — −1.0 KB + −2.0 cp!)*.
- [x] **Tequila** deadzone reactivation for ternary QAT *(tested: `0.01348`,
      still trailed `int4`)*.
- [x] **Phase-weighted loss** *(tested: `0.01299`, worse size & MAE; buckets
      handled endgames better)*.
- [x] **Shard mix:** HF-only vs HF+AV *(tested across 5 val sets: **kept HF+AV**)*.
- [x] **Capture/quiet filtering:** decoded `REC_DT_V2` bytes `96..119` (12×`uint16` moves: `to=m&63`, `from=(m>>6)&63`, `promo=m>>12`) and `120..143` (sorted `int16` scores, `scores[:,0]==v_cp` 100%). Added backward-compatible `--tactical-filter {none,quiet,quiet_strict}` and `--tactical-weight` in `dataset.py`/`train.py`. **Massive win (+55 Elo Pure vs Blend, +37 Elo Blend vs `D3`, −1.4 KB)!**
- [x] **Quantization polish / longer schedule:** tested frozen-`w_q` polish
      *(minor AV gain only)* and 3-epoch `450M` run *(major win → **kept**)*.

### Phase 3: Factored Additive Feature Transformer (`W = M + R + F + Δ`)
- [x] Implement startup-reconstructed prototype `W = M + R + F + Δ` (in scratch).
- [x] Test independent bitwidths (`ternary`, `int2`, `int3`) with TV+L1.
- [x] Sweep `H` (`96–160`) vs 26.8 KB budget *(great `eg_mse=0.03426`, but
      `R+F` ate ~9.7 KB and trailed flat `int4` overall → **parked**)*.

### Phase 4: Architecture Upgrades (Equal Packed Bytes)
- [x] **Output buckets** (4 and 8 piece-count buckets; with `L1=16`, 8 buckets
      cost only 128 weights! → **kept `bkt=8`**).
- [x] **Pairwise multiplication** *(tested: halves output weights, slightly worse
      `avg5` than `SCReLU + L1=16` → **parked**)*.
- [x] **Bipolar / dual-sided activation** *(tested: `0.01396`, clearly worse → **dropped**)*.
- [x] **Tiny `L1` hidden layer** (`2*H -> 16/24 -> 1`, `int4` weights + AVX2
      `maddubs` SIMD kernel → **kept, +125 Elo equal-nodes / 3.6× faster than scalar**)*.
- [ ] **Tiny HCE-lite / classical features** check *(not tested yet)*.

### Phase 5: Long Training, Packing & Match Validation
- [x] Train the winning configuration on full shards (`3` epochs, `450M` seen,
      both `ctrl` and distilled `d3`).
- [x] Export with tuned LZMA, pack `quark-mini` (`31,943 B` `< 32,768 B`), pass
      `test_nnue.py` + `make check-nnue`.
- [x] Match test (`fastchess` vs `i4_84_2ep` mini: **+127.0 Elo**, full pure vs
      HCE: **+34.9 Elo**, full blend vs HCE: **+79.5 Elo**).

## 4. Brainstormed Stretch Ideas (After High-Priority Stack)

Keep all of these here so we can systematically test them once Phases 1–4 land:

1. **[x] 2D-DCT / Haar Basis Feature Transformer (startup-inverted)** — *Tested & parked!*
   - Prototyped `6×8` pawn + `8×8` piece 2D-DCT with `sep_dc`, hard band quantization, and sparse `int4` L1. Untruncated sparse DCT matched accuracy (`avg4=0.01167`) but ballooned to `38,006 B` (+9.7 KB vs `base_h92`); band-clamped DCT shrank to `23.5–23.9 KB` but blurred sharp 1-square spatial edges (`0.01288–0.01302 / 95.2–95.4 cp` vs `base_h92` `0.01253 / 91.7 cp`). Spatial `ENC_I4_2D_COL` wins the Pareto frontier.
2. **Learned 8×8 Codebook / Product Quantization (VQ-PST)**
   - Learn `K = 64` or `128` shared normalized `8×8` board templates (center,
     pawn storm, passer, rim penalty, back rank). Store 1-byte index + scale +
     sparse residual `Δ` per `(c, p, j)` slice. Reconstruct at startup.
3. **[x] Two-Stage Teacher Distillation ("Small-Net Specialist")** — *Done!*
   - Trained FP32 teacher (`768 -> 512x2 -> 32 -> 1`, 8 buckets) and distilled
     `α=0.3` into `h92_l1_16_b8_3ep_d3` (`0.01053 / 88.7cp` vs ctrl `0.01072 / 91.0cp`;
     Elo vs `ctrl`: `−12.2 ± 40.9`, noise).
4. **HCE-Orthogonal Residual Distillation (for Full Blend)**
   - For `quark-nnue` (50/50 Blend), train the tiny net specifically on
     `v_cp - α * quark_HCE` (or learn a phase-gated blend `w(phase)*HCE + NNUE`).
5. **Direct Soft-Entropy Bottleneck QAT + Custom Entropy Coder**
   - Add a differentiable rate term `λ * H_soft(residuals)` during QAT.
   - Test a tiny static rANS / range coder **only if** its compressed C++
     decoder is smaller than the bytes it saves over tuned LZMA.
6. **Coarse King-Zone Buckets (3 buckets: Q-side / Center / K-side)**
   - Apply only to a tiny pawn+king residual slice rather than full HalfKA,
     keeping budget under a few KB.
7. **Low-Rank + Sparse FT (`W = U·V + Δ` or `M+R+F + U·V + Δ`)**
   - Since top-32 SVD explains 85.7% of `i4_84_2ep`, store `U(768×k)` + `V(k×H)`
     + sparse `Δ` and reconstruct flat `(768, H)` at startup.
8. **[x] Capture/quiet filtering** *(done — huge win!)* & **Search-Error Weighting** *(still open: `scores[120:143]` top-2 move gap `cp[0]-cp[1]` is now decoded!)*
   - Upweight positions near decision boundaries (low `|v_cp|`, close candidate
     moves) where eval errors flip alpha-beta cutoffs.

## 5. Experiment Log

### Phase 1 — Lossless 2D Predictor Encoding (`ENC_I4_2D_COL = 8`)
- Added `ENC_I4_2D_COL = 8` (2D avg-predictor `((up+left)>>1)` mod 16, pawn
  ranks 1 & 8 skipped, col-major nibbles) in `export.py`, `mini_eval.h`,
  `embed.py`, and inactive-decoder stripping in `pack_mini.py`.
- `i4_84_2ep.pt`: `net_xz` **26,480 → 25,065 B (−1,415 B)**; packed
  **32,106 → 30,892 B (−1,214 B, 1,876 B free)**. Verified 10/10 tests & UCI boot.

### Phase 2 — Isolated Ablations (25M seen, `H=84`, `int4`)
| Experiment | `hf_mse` | `hf_mae450` | `eg_mse` | `av_mse` | `w_xz` | Spikes | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline` (`absmax`) | 0.01291 | 100.0 | 0.03799 | 0.01299 | 26,112 B | 1 | ref |
| `lsq` | 0.01295 | 99.1 | 0.03824 | 0.01326 | 27,851 B | 1 | fills all bins (+1.7 KB) |
| `lsq_ema998` | 0.01298 | 98.7 | 0.03758 | **0.01223** | 27,639 B | **0** | **Keep EMA** |
| `lsq_tv` | **0.01289** | 99.0 | 0.03815 | 0.01314 | 26,957 B | 1 | **Keep TV** (−894 B vs LSQ) |
| `lsq_tv_mir` | **0.01286** | 98.8 | 0.03789 | 0.01314 | 26,637 B | 1 | **Keep mirror** (−1.2 KB vs LSQ) |
| `absmax_tv_l1` (+EMA) | 0.01300 | **98.0** | **0.03747** | **0.01217** | **25,082 B** | **0** | **Strong win (−1.0 KB!)** |
| `lsq_tv_l1_ema` | 0.01291 | 98.5 | 0.03773 | **0.01216** | 26,170 B | **0** | solid |
| `lsq_pow25 / pow26` | 0.01312–15 | 100.6–102.2 | 0.0388–90 | 0.0138 | 28,048+ B | 1 | **Drop** |
| `lsq_bce` | 0.01296 | 99.2 | 0.03820 | 0.01341 | 27,922 B | 1 | neutral |
| `lsq_b95 / b98` | 0.01297–06 | 99.2–99.8 | 0.0384–88 | 0.0132–33 | 28,550+ B | 1 | worse size |
| `lsq_ranger` | 0.01577 | 107.9 | 0.04280 | 0.02024 | 28,190 B | 1 | **Drop** |
| `lsq_bipolar` | 0.01396 | 102.6 | 0.03952 | 0.01450 | 27,737 B | 1 | **Drop** |
| `lsq_pairwise` | 0.01300 | 99.1 | 0.03778 | 0.01311 | 27,328 B | 1 | halves out_w |
| `lsq_bkt8` | **0.01286** | 98.8 | **0.03691** | 0.01300 | 27,621 B | 1 | **Keep buckets** (−0.0013 eg) |
| `tern_abs160 / teq160` | 0.01348 | 101.2 | 0.0395 | 0.0143–48 | 22.0 KB | 1 | trails `int4` |

**5-val-set lesson (`HF`, `AV`, `Selfplay`, `CBTest`, `Puzzles`):**
- `HF+AV` (`h84_all_tv`) crushed `HF-only` (`h84_hf_tv`) on **all 4 OOD sets**:
  `av` `0.01204 vs 0.01382`, `sp` `0.01264 vs 0.01395`, `cb` `0.01097 vs 0.01256`,
  `pz` `0.03268 vs 0.03302` (only `0.00015` worse on `hf`). **Always train on HF+AV!**

### Phase 3 — Factored `M+R+F+Δ` FT (25M seen)
- Best endgame MSE (`mrf_t_h160_b8`: `eg=0.03426`), **but** overall `hf_mse`
  (`0.01314–0.01334`) trailed flat `int4` at ~26 KB because `R+F` alone took
  ~9.7 KB and `Δ` stayed dense (`13–23%` zero). **Parked** in favor of `L1` + buckets.

### Phase 4 — Tiny `L1` Hidden Layer + Output Buckets (25M seen, HF+AV, 5 val sets)
| Config | `net_xz` | `avg5` | `hf_mse` | `hf_mae` | `eg_mse` | `av_mse` | `sp_mse` | `cb_mse` | `pz_mse` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `h84_nol2_b0` | 25,089 B | 0.01631 | 0.01290 | 97.6 | 0.03751 | 0.01224 | 0.01259 | 0.01114 | 0.03266 |
| **`h80_l1_16_i4_b8`** | **24,491 B** | **0.01577** | **0.01232** | **92.0** | **0.03545** | **0.01147** | **0.01185** | **0.01055** | 0.03269 |
| `h80_l1_16_i8_b8` | 25,516 B | **0.01573** | 0.01236 | 93.0 | 0.03553 | 0.01164 | 0.01209 | 0.01066 | **0.03190** |
| `h84_l1_8_i4_b0` | 25,167 B | 0.01600 | 0.01260 | 93.6 | 0.03583 | 0.01194 | 0.01255 | 0.01078 | 0.03212 |
| `h84_pw_l1_16_i4_b8` | 24,811 B | 0.01614 | 0.01244 | 91.4 | 0.03603 | 0.01206 | 0.01223 | 0.01102 | 0.03298 |

**Biggest win:** Adding `L1=16` (int4) + 8 piece-count output buckets (`bkt=8`)
beat `h84_nol2_b0` by **−5.6 cp MAE450**, **−0.00206 EG MSE**, **−0.00054 avg5**,
while being **−598 B smaller**!

### Full Training Runs
| Run / Experiment | Key Change | val_wdl_mse | val_mae_450 | net_xz | packed | Notes |
|---|---|---:|---:|---:|---:|---|
| `i4_84_2ep` (baseline) | Old best (2ep, 245M seen) | 0.011572 | 95.7cp | 26,480 B | 32,106 B | Reference baseline |
| `h80_l1_16_b8` | 2D+TV+mir+EMA+`L1=16`+`bkt=8` | 0.011084 | 92.9cp | 22,697 B | 29,102 B* | 3,666 B free |
| `h80_l1_24_b8` | 2D+TV+mir+EMA+`L1=24`+`bkt=8` | 0.011058 | 92.8cp | 22,715 B | 29,120 B* | 3,648 B free |
| **`h84_l1_16_b8`** | 2D+TV+mir+EMA+`L1=16`+`bkt=8` | **0.011003** | 94.4cp | **23,315 B** | **29,859 B** | **2,909 B free (AVX2 SIMD)** |
| **`h92_l1_24_b8`** | 2D+TV+mir+EMA+`L1=24`+`bkt=8` | **0.010856** | **91.4cp** | **26,511 B** | 32,761 B* | 33,062 B w/ AVX2 (+294 B) |
| `h96_l1_16_b8` | 2D+TV+mir+EMA+`L1=16`+`bkt=8` | 0.010902 | 92.0cp | 27,370 B | 33,773 B* | over w/ current reg |
| `h96_l1_24_b8` | 2D+TV+mir+EMA+`L1=24`+`bkt=8` | 0.010876 | 91.7cp | 27,231 B | 33,634 B* | over w/ current reg |

*\*Packed sizes before AVX2 `maddubs` fast path (~+140 B `src_xz`).*

### Throughput (AVX2 `maddubs` Optimization)
- Naive scalar `if (a1)` `L1` kernel dropped NPS severely (`1.13M–1.46M`, −66% to −74%).
- Transposing `l1_w_q` to `l1_w_t` (`32`-padded) at startup and using branchless
  AVX2 `_mm256_maddubs_epi16` (with portable scalar fallback and
  `min(255, (x*x)>>8)` parity) jumped NPS **3.6×**:
  - `full_pure_i484`: 5,508,152 nodes, **5,007,410 NPS** (+0.0%)
  - `full_pure_h84l16_simd`: 5,048,488 nodes, **4,087,844 NPS** (−18.4%)
  - `full_pure_h92l24_simd`: 5,001,904 nodes, **3,772,174 NPS** (−24.7%)

### Fastchess Match Validation (200 games each, `8moves_v3.pgn`, `1T`, `8 MB`)
| Match | TC | W / D / L | Score | Fastchess Elo ± 95% CI |
|---|---|---:|---:|---:|
| `H92_L1_24_B8` vs `I4_84_2EP` (equal nodes) | 50k nodes | 106 / 57 / 37 | 67.25% | **+124.99 ± 41.79** (LOS 100%) |
| `MINI_H84_L1_16_B8` (29,859 B) vs `MINI_I4_84_2EP` (30,892 B) | 1+0.01 | 108 / 54 / 38 | 67.50% | **+126.97 ± 39.61** (nElo +169.5) |
| `Full Pure H92_L1_24_B8` vs `Full Pure I4_84_2EP` | 1+0.01 | 85 / 78 / 37 | 62.00% | **+85.04 ± 37.89** (nElo +113.0) |
| `Full Pure H92_L1_24_B8` vs `Full HCE` (`./quark`) | 1+0.01 | 77 / 65 / 58 | 54.75% | **+33.11 ± 38.95** (was −65.0!) |
### Brainstorm #3 — Two-Stage Teacher Distillation (`768→512×2→32→1`, 8 bkts)
- Teacher FP32 (2ep, `245M` seen): `hf=0.00898`, `mae=80.4cp`, `eg=0.02656`,
  `av=0.00644`, `sp=0.00794`, `cb=0.00591`, `pz=0.03334`.
- Alpha screen (25M, `h92_l1_16_b8`): `α=0.3` won `avg5` (`0.02181` vs `0.02198`
  for `0.0`, `0.02236` for `0.5`, `0.02243` for `0.7`).
- Full 3-epoch (`450M` seen, `h92_l1_16_b8`, `tv=7e-4, mir=3.5e-4, l1=2.0e-4`):
  - `h92_l1_16_b8_3ep_ctrl`: `hf=0.01072`, `mae=91.0cp`, `eg=0.03018`,
    `net_xz=24,772 B` (2.80 bpw), packed **`31,320 B`** (1,448 B free),
    parity `MAE450=79.99cp`.
  - **`h92_l1_16_b8_3ep_d3` (α=0.3)**: **`hf=0.01053` (−9.0% vs baseline!)**,
    **`mae=88.7cp` (−7.0cp!)**, **`eg=0.03015` (−10.1%!)**,
    `net_xz=25,395 B` (2.88 bpw), packed **`31,943 B`** (825 B free),
    parity **`MAE450=77.78cp`** (down from `83.44cp`!).

### Final Fastchess Results (`h92_l1_16_b8_3ep_d3`, 200 games each, `1+0.01`)
| Match | W / D / L | Score | Fastchess Elo ± 95% CI |
|---|---|---:|---:|
| **`MINI_D3` vs `MINI_I4_84_2EP`** | **105 / 60 / 35** | **67.50%** | **`+126.97 ± 41.52`** (`nElo +161.8`) |
| `MINI_D3` vs `MINI_CTRL` (distill isolated) | 62 / 69 / 69 | 48.25% | −12.17 ± 40.88 (noise) |
| **`FULL_PURE_D3` vs `FULL_HCE` (`./quark`)** | **76 / 68 / 56** | **55.00%** | **`+34.86 ± 38.77`** (was −65.0 → **+100 Elo swing!**) |
| **`FULL_BLEND_D3` vs `FULL_HCE` (open 101–200)** | **76 / 93 / 31** | **61.25%** | **`+79.53 ± 35.05`** (was +54.3 → **+25 Elo!**) |

### Remaining Brainstormed Ideas to Try Next
- **VQ-PST codebook** (`K=64..128` learned 8×8 templates + sparse residual)
- **HCE-orthogonal residual distillation** (dedicated net for `quark-nnue` Blend)
- **Direct soft-entropy bottleneck QAT** (+ evaluate custom static rANS coder vs LZMA)
- **Coarse 3-bucket king-zone slice** (Q-side / Center / K-side for pawns+king)
- **Low-rank + sparse FT** (`W = U·V + Δ`, startup-reconstructed)
- **Search-error / multi-PV gap weighting** using decoded `REC_DT_V2` scores `[120:143]`
- **`H=112, L1=16, bkt=8` (`2H=224 = 7×32` exact AVX2!)** — test on full build (or under 32 KiB if tightened below 2.4 bpw)

## 6. Sprint 2 — Quiet Filtering, 2D-DCT & `H=96` AVX2 Alignment

### Decoded `REC_DT_V2` Tactical Fields
- `moves[96:120]`: 12 × `uint16` candidate moves (`to = m & 63`, `from = (m >> 6) & 63`, `promo = m >> 12`; 100.0% `from` in STM `1..6`).
- `scores[120:144]`: 12 × `int16` sorted centipawn scores (`scores[:, 0] == v_cp` 100.0%).
- Tactical error on `h92_ctrl` (non-check rows):
  - `hf`: `QUIET_STR` (72.1%) `0.00853 / 82.4 cp` vs `BIG_CAP` `0.01836 / 126.2 cp` vs `BEST_CHK` `0.02400 / 135.5 cp`.
  - `av`: `QUIET_STR` (68.8%) `0.00552 / 86.3 cp` vs `BIG_CAP` `0.02078 / 153.2 cp` (3.76×) vs `BEST_CHK` `0.01645 / 144.7 cp` (3.0×).

### Quiet-Filter & `H=96` Ablation (1,500 steps, HF+AV, 5 val sets)
| Run | `xz_est` | `hf_all` (`hf_q`) | `q_mae` | `eg` | `av_q` | `avg4` (`avg4_q`) |
|---|---:|---:|---:|---:|---:|---:|
| `base_h92` | 28,313 B | 0.01253 (0.01017) | 82.7 | 0.03589 | 0.00882 | 0.01180 (0.00932) |
| `skip_quiet_h92` | **27,838 B** | 0.01348 (0.00950) | 82.0 | 0.03552 | **0.00668** | 0.01188 (**0.00773**) |
| `skip_qstrict_h92` | **27,853 B** | 0.01378 (**0.00940**) | **80.3** | 0.03544 | 0.00678 | 0.01224 (**0.00772**) |
| `wt_025_h92` | 28,030 B | 0.01275 (0.00953) | 81.5 | **0.03501** | 0.00725 | **0.01138** (0.00801) |
| `h96_r11` | 28,831 B | **0.01230** (0.01000) | 83.2 | 0.03564 | 0.00889 | 0.01170 (0.00929) |

### 2D-DCT Startup-Inverted FT Ablation (1,500 steps, HF+AV, parked)
- Best band-clamped (`d_h160_b_c7_seps`): `xz=23,520 B`, `hf=0.01288 / 95.2 cp`, `avg4=0.01222` (blurs sharp 1-square spatial edges).
- Best sparse-`int4` untruncated (`sp_dct_h128_c14_l15`): `hf=0.01256 / 94.2 cp`, `avg4=0.01167`, but `xz=38,006 B` (+9.7 KB over `base_h92`).
- Spatial `ENC_I4_2D_COL` wins the Pareto frontier and stays installed.

### Full `v3` Runs (Installed Winner: **`h96_l1_16_b8_4ep_qs`**)
| Model | Epochs | Filter | `net_xz` (bpw) | Packed | `hf_q` (`q_mae`) | `eg` | `av_q` | `cb_q` | `avg4_q` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `h92_ctrl` | 3 | none | 24,772 B (2.80) | 31,320 B | 0.00853 (82.4) | 0.03018 | 0.00552 | 0.00492 | 0.00664 |
| `h92_d3` | 3 | none | 25,395 B (2.88) | 31,943 B | 0.00827 (79.8) | 0.03015 | 0.00553 | 0.00489 | 0.00661 |
| `h96_w25` | 3 | w=0.25 | 24,560 B (2.66) | 31,106 B | 0.00795 (78.4) | 0.02977 | 0.00469 | 0.00418 | 0.00591 |
| `h96_q` | 3 | quiet | 24,327 B (2.64) | 30,873 B | 0.00775 (**75.6**) | 0.02942 | 0.00434 | 0.00394 | 0.00563 |
| `h96_q_lr` | 3 | quiet | 25,000 B (2.71) | 31,546 B | 0.00803 (80.7) | 0.02971 | 0.00426 | 0.00386 | 0.00561 |
| `h96_l24_q` | 3 | quiet | 25,900 B (2.81) | 32,452 B | 0.00784 (77.9) | 0.02960 | 0.00440 | 0.00395 | 0.00567 |
| `h100_q` | 3 | quiet | 25,242 B (2.63) | 31,795 B | 0.00780 (76.4) | 0.02969 | 0.00436 | 0.00397 | 0.00565 |
| `h104_q` | 3 | quiet | 25,496 B (2.55) | 32,044 B | 0.00771 (77.0) | **0.02900** | 0.00425 | 0.00379 | 0.00555 |
| `h96_qs_3ep` | 3 | q_strict | 24,044 B (2.61) | 30,590 B | **0.00766** (75.9) | 0.03022 | 0.00420 | 0.00376 | 0.00543 |
| **`h96_qs_4ep`** | **4** | **q_strict** | **23,969 B (2.60)** | **30,515 B** | 0.00777 (77.5) | 0.02977 | **0.00405** | **0.00362** | **0.00538** |

### AVX2 `6×32` Alignment Benchmark (`scripts/bench.py`)
- `full_pure_d3` (`H=92`, `np=192` + tail zeroing): `3,572,303 median NPS` (`+0.0%`)
- **`full_pure_h96_q` (`H=96`, exact `192 = 6×32`):** **`3,692,321 median NPS` (`+3.4%`)**
- `full_pure_h100_q` (`H=100`, `np=224 = 7×32`): `3,487,818 median NPS` (`−2.4%`, `−5.5%` vs `H=96`)

### Sprint 2 Fastchess Results (`tc=1+0.01`, `8moves_v3.pgn`, `1T`, `8 MB`)
| Match | Games | W / D / L | Score | Fastchess Elo ± 95% CI | LOS |
|---|---:|---:|---:|---:|---:|
| **`FULL_PURE_H96_4EP_QS` vs `FULL_BLEND_H96_Q`** | **400** | **150 / 163 / 87** | **57.88%** | **`+55.18 ± 25.66`** | **100.00%** |
| **`FULL_BLEND_H96_4EP_QS` vs `FULL_BLEND_D3`** | **400** | **115 / 213 / 72** | **55.38%** | **`+37.49 ± 23.38`** | **99.92%** |
| **`FULL_BLEND_H96_4EP_QS` vs `FULL_BLEND_H96_Q`** | **400** | **117 / 193 / 90** | **53.37%** | **`+23.49 ± 23.07`** | **97.75%** |
| `FULL_BLEND_H96_Q` vs `FULL_BLEND_D3` | 400 | 112 / 193 / 95 | 52.12% | `+14.77 ± 23.27` | 89.40% |
| `FULL_PURE_H96_QS` vs `FULL_PURE_H96_Q` | 400 | 106 / 186 / 108 | 49.75% | `−1.74 ± 23.75` | 44.29% |
| `MINI_H96_Q` vs `MINI_I4_84_2EP` | 200 | 121 / 47 / 32 | 72.25% | **`+166.23 ± 44.88`** | 100.00% |
| `MINI_H96_W25` vs `MINI_CTRL` | 200 | 82 / 69 / 49 | 58.25% | **`+57.86 ± 40.12`** | 99.81% |
| `MINI_H96_Q` vs `MINI_CTRL` | 200 | 69 / 81 / 50 | 54.75% | `+33.11 ± 37.05` | 96.15% |
| `MINI_H96_4EP_QS` vs `MINI_H96_Q` | 200 | 59 / 87 / 54 | 51.25% | `+8.69 ± 35.98` | 68.26% |
| `MINI_H100_Q` vs `MINI_I4_84_2EP` | 200 | 116 / 47 / 37 | 69.75% | `+145.13 ± 41.55` | 100.00% |
| `MINI_H104_Q` vs `MINI_H96_QS` | 200 | 52 / 73 / 75 | 44.25% | `−40.13 ± 41.28` | 2.67% |
| `FULL_PURE_H96_QS` vs `FULL_HCE` | 200 | 99 / 64 / 37 | 65.50% | **`+111.37 ± 40.73`** | 100.00% |
| `FULL_PURE_H96_Q` vs `FULL_HCE` | 200 | 95 / 69 / 36 | 64.75% | **`+105.63 ± 37.13`** | 100.00% |
| `FULL_BLEND_H96_Q` vs `FULL_HCE` | 200 | 86 / 89 / 25 | 65.25% | **`+109.45 ± 38.44`** | 100.00% |
| `FULL_PURE_H96_Q` vs `FULL_PURE_D3` | 200 | 79 / 74 / 47 | 58.00% | **`+56.07 ± 38.08`** | 99.84% |
| `FULL_PURE_H96_Q` vs `FULL_BLEND_H96_Q` | 200 | 59 / 85 / 56 | 50.75% | `+5.21 ± 36.32` | 61.12% |
| `FULL_BLEND_H96_QS` vs `FULL_BLEND_H96_Q` | 200 | 57 / 98 / 45 | 53.00% | `+20.87 ± 32.61` | 89.63% |

## 5. Dec 30, 2026 Mini 32 KiB Session (`~+215 → ~+267 Elo` vs Dec 27 Base)

Starting point: `quark-mini-adaptive` (`31,777 B`, bundled `H=96, T=32, ext_div=4` net `22,739 B`), `+214.85 Elo` vs `nnue/build/mini-match/base.pak` (`30,514 B`).

### Winning Changes Committed
- **`nnue/mini_rt.h`** (new compact threat runtime): Flat aligned arrays, no `std::vector`, AVX-512BW `apply_piece`/`refresh_side`/`evaluate`, AVX-512VNNI L1, portable scalar fallback, `NNUE_EXT_DIV` (`4/2/1`) and optional `NNUE_THREAT_ROWS` (`32/48`). Freed **~1.9 KiB** (`31,777 → 29,895 B` on the old net). `nnue/mini_eval.h` remains intact for full/standalone builds.
- **Lazy value-order `see()`** (`src/board.cpp`): Probes attackers `pawn → knight → bishop → rook → queen → king` using a single local `occ` mask (+8.4% median NPS, exact node parity).
- **`CORRHIST_SIZE = 65536`** (`src/chess.cpp`, `QUARK_NNUE` only): Reduces collisions between pawn, white nonpawn, and black nonpawn keys in the shared `corrhist` table (**+13.2** and **+9.0** → **+11.1 Elo pooled over 1,000g**, 0 packed bytes; `262k` lost `−11.8`).
- **`EvalEntry cache[524288]`** (`src/board.cpp`): Fixed an ablation regex bug where `replace("65536", ...)` had overwritten threat bit shifts (`M * 65536` and `8 * 65536`). Clean monotonic scaling vs `64k`: `128k: +5.6`, `256k: +5.6`, **`512k: +6.3` Elo** (0 packed bytes; `64k` was `+9.6` pooled vs `16k`).
- **`SEE_MARGIN = 125`** (`src/search.cpp`): Monotonic peak across Rounds 3–6 (`57: 0.0`, `80: +6.1`, `100: +14.8`, **`125: +20.9 / +6.3`**, `150: +7.8`). Stacked `ec512 + corr65 + see125` scored **+11.8 Elo** (500g).
- **Quiet LMR history removal + null-move `corrhist` guard** (`src/search.cpp`): Removed noisy `move_scores[i] / QUIET_LMR_DIV` from quiet LMR (**+8.7 Elo**; monotonic curve `2560: -24.4 → 20480: +6.1 → disabled: +8.7`) and guarded the shared null-move sentinel `conthist[WHITE_PAWN]` in both 1-ply/2-ply continuation `corrhist` eval and update (**+4.3 Elo**).
- **GPU training & lossless packing pipeline** (`train_gpu.py`, `export_gpu.py`, `train_warm.py`, `train_teacher.py`, `train_distill.py`):
  - Warm-start Net2Net widening (`H=96 → 128`) with frozen per-neuron `s_q`/`l1_s_q`, `ext_div=2`, and raw un-normalized TV/L1 reg (fixed `0.15 * l1_s` wakeup rounding bug to `0.60 * l1_s`).
  - **Lossless `s_q + L1` permutation sorting** before LZMA export: **−179 to −271 B** free (0 code bytes, 0 accuracy loss).
  - **`AV`-distribution discovery**: Across matched runs, `AV` val MSE tracked real `1+0.01` `8moves_v3.pgn` Elo far better than `HF` MSE (`h128_ed2: AV=0.003605`, `av2best: AV=0.003392 / +15.65 Elo`, `av4_ep0: AV=0.003250 / +6.9`, `avonly_ep0: AV=0.003201 / +5.6`; 4 epochs of pure AV overfit).
  - Optional `QUARK_T48` (`NNUE_THREAT_ROWS 48`, 16 zero-extra-PEXT bits), `bkts=16`, and `flags |= 16` (`ext_div=1`) wired across `mini_rt.h`, `board.cpp`, `minifier/{mini.h,main.cpp}`, and `pack_mini.py` (all verified bit-exact: `T=48` AVX-512 vs Python `500/500`, `board.cpp` vs `ext16` `2,000/2,000`).

### Best Verified Packed Launchers (`<= 32,768 B`)
| Launcher | Arch | Size (Free) | Match Highlights (`1+0.01`, `8moves_v3.pgn`, disjoint) |
| --- | --- | ---: | --- |
| **`nnue/build/quark-mini-final-avonly`** | `H=128, T=32, b8, ed=2` | **32,172 B** (596 B) | **+40.13 ± 18.89 vs `cand_search` (600g, LOS 100.00%)**; +227.56 ± 25.37 vs `dec27_base` (600g) |
| `nnue/build/quark-mini-final-av2best` | `H=128, T=32, b8, ed=2` | 32,705 B (63 B) | +24.94 ± 18.16 vs `cand_search` (600g, LOS 99.66%); +227.56 ± 20.75 vs `dec27_base` (800g) |
| `nnue/build/quark-mini-final-peak-t48` | `H=128, T=48, b16, ed=2` | 32,681 B (87 B) | +234.56 ± 25.34 vs `dec27_base` (600g); −12.17 ± 16.46 vs `fin_avonly` (600g) |
| `nnue/build/quark-mini-final-av-t48` | `H=128, T=48, b16, ed=2` | 31,862 B (906 B) | +200.24 ± 23.94 vs `dec27_base` (600g; 4 ep pure AV overfit) |

- Parity & perft: `fin_avonly` native & portable passed `perft 5 = 4,865,609` and EP/double-check/ray-block perft with exact node parity (`1,894,039` bench nodes vs `2,536,451` default / `2,186,417` adaptive).
- Note: root `quark-mini` and `nnue/mini/` remain at the Dec 28 net pending promotion.

### Search-Reduction Audit (What to Keep vs Drop)
Most custom reductions were *not* hurting strength:
- **Keep post-alpha-raise `depth--`**: removing it lost **−16.5 Elo**.
- **Keep singular negative extension (`−2`)**: removing it lost **−14.8 Elo**.
- **Keep `FUTILITY_MARGIN = 45`**: `36` lost **−16.5**, `56` lost **−7.8**.
- **Keep `TT` replacement `depth + 4`**: `depth + 2` lost **−13.9**.
- **Keep adaptive NMP `depth--`**: pooled 900g without it was flat (**−1.1 Elo**).
- **Keep removed**: quiet LMR history `move_scores[i] / QUIET_LMR_DIV` (**+8.7 Elo**).

### Parked Ideas (Measured)
- **Teacher distillation (`train_teacher.py` `H=512, T=48, L1=32, b16`: `ALL=0.004470, HF=0.005733, AV=0.003306`)**: `alpha=0.7` student moved closer to teacher (`−8%` HF MSE) and shrank to `24,358 B`, but lost **−24.36 ± 20.42 Elo** (LOS 0.94%) because `AV` drifted up (`0.003605 → 0.003894`). An AV-weighted teacher has not been tried yet.
- **`H=160`**: At 25.5 KB, LZMA + TV/L1 clamped `30–34 / 160` neurons to zero; `H=128` (`~126` active) is the effective knee.
- **`ext_div=1`**: Shrunk `T=48` to `23,993 B` (`ext_z=0.72`, AV MAE `67.92 cp`) but hurt overall HF/AV balance.
- **Alternative entropy coding / predictor**: LZMA (`lc=2, lp=0, pb=0`) already compresses `ft_w` **1,023 B below** 0th-order nibble entropy (`20,861 B` vs `21,884.5 B`); existing `>> 1` predictor beats `(u+l+1) >> 1`.

### Round 9 & 9b Move Ordering / Standard Search Features (on `fin_avonly`)
None of the 12 classic additions beat `ae5f8e8` after 800-game replication (`0.5+0.005`, `8moves_v3.pgn`, disjoint openings):

| Feature | Round 9 (500g) | Round 9b Rep (800g) | Pooled / Verdict |
| --- | ---: | ---: | --- |
| `conthist_boost` (`14,10,17,26 → 10,12,20,30`) | +7.6 (108/295/97) | −10.4 (161/454/185) | −3.5 (1,300g) — drop |
| `lmr_clean_qhist` (`qhist / 10240`, no `+4800`) | +6.3 (111/287/102) | −12.6 (149/473/178) | −5.3 (1,300g) — drop |
| `countermove` (`CM[12*64], +4500`) | +4.2 (112/282/106) | — | drop (stack −1.7) |
| `ch_qhlmr` stack | — | +3.0 (180/447/173) | flat — drop |
| `ch_qhlmr_cm` stack | — | −1.7 (174/448/178) | flat — drop |
| `killer_2slot` (`+6000 / +4500`) | +1.4 (115/272/113) | — | drop |
| `lmr_uncond_imp` | −5.6 (102/288/110) | — | drop |
| `mvv_lva` | −6.3 (102/287/111) | — | drop |
| `check_ext` (`depth < 24`) | −6.3 (97/297/106) | — | drop |
| `qs_delta` (`+150`) | −7.6 (98/293/109) | — | drop |
| `sep_corr` (`3×65536`) | −9.0 (100/287/113) | — | drop (cache cost) |
| `asp_12` (`19 → 12`) | −9.0 (86/315/99) | — | drop |
| `probcut_d4_150` | −9.0 (85/317/98) | — | drop |
| `malus_half` (`-bonus / 2`) | −25.8 (97/269/134) | — | drop (symmetric critical) |

Quark Mini's existing ordering/search stack (`qhist[2][2][2][4096]` + 1/2/4-ply `conthist` + MVV + `nhist` + SEE + direct-check bonus + `0` quiet LMR history + symmetric malus + `CORRHIST_SIZE=65536` + `EvalCache=512k` + `SEE_MARGIN=125`) is already at a sharp local optimum; future gains should target fresh clean `AV`-like training data or an AV-weighted distillation teacher rather than more classic search tweaks.

## 7. Dec 30, 2026 Curated Data, Teacher Distillation & Time Management (`~+280 Elo` vs Dec 27 Base)

> **Key takeaway of this session:** Static quiet-position MSE/MAE on `AV` and `LTB` reached complete Elo saturation on `H=128, T=32` (3,000 games, all flat or negative despite `−2.65 cp` MAE drop). Switching to real-game time-management and endgame-scaling ablations immediately produced a verified, zero-bloat win (**+13.90 Elo at both `1+0.01` and `2+0.02`, +12.64 pooled over 2,200g, LOS 99.74%, 0 timeouts, −222 B packed**).

### 7.1 Research Findings Applied
- **Stockfish `nnue-pytorch` & Bullet power loss (`pow = 2.5–2.6`):** Theoretically tolerates tiny ±15 cp label noise while penalizing big eval blunders harder. Implemented `--loss-pow` in `nnue/train_warm.py` with gradient-scale normalization matched to MSE at `|err| = 0.05` (`c_norm = (2/p) * 0.05^(2-p)`, i.e. `3.578×` at `p = 2.5`) so compression-aware TV/L1 regularization weights transfer without crushing weights to zero. *Measured result:* `pow = 2.0` beat `2.5` on every val metric and compressed ~1.6 KB smaller.
- **`Ramora0/chess-av-mates` (`AV`) format:** Derived from DeepMind's *"Grandmaster-Level Chess Without Search"* (SF16 ~50 ms/move WDL), inverted via Lichess's constant `cp = round(log(p_win / (1 - p_win)) / 0.00368208)` (`1 / 0.00368208 = 271.59`). Labels are **STM perspective** (flip board `sq^56, col^1` for Black, keep `cp` sign).
- **`Lichess/chess-position-evaluations` (`linn-trackb/hf`, `LTB`) format:** Community-evaluated positions (`depth >= 20`, median `13.1M` nodes, Syzygy-exact endgames). Labels are **White perspective** (**must negate `cp` when `stm == 'b'`**). Shards are ordered by eval batch, so `data_0019` is draw-heavier than `data_0008..0018`.
- **Symmetry check:** Both color-flip and horizontal file-mirror (`wm = 0 if file >= 4 else 7`) symmetry are already exact by construction in Quark Mini's mirrored king-relative `768`-feature architecture with shared W/B weights — external flip augmentation is redundant.
- **Disk constraint:** `/mnt/data` only has ~6.3 GB free; always keep datasets under `/mnt/games/` (~85 GB free).

### 7.2 Dataset Curation & Audit Tables (stored on `/mnt/games/`)
- **64.2M unique quiet `AV` rows:** 21 original shards (`25.4M`, `/mnt/games/quark-train/av_00000..00020.part`) + 33 freshly converted shards (`38.8M`, `/mnt/games/quark-train-av2/avf_00000..00032.part` from shards `64..162`, bit-exact verified vs `av_00000.part` 127/127) + held-out `val_av_fresh.part` (shard `163`, `376,605` rows).
- **6.57M curated `depth >= 20` Stockfish rows** (`/mnt/games/quark-train-curated-ltb/ltbc_00000..00005.part`): filtered from `14.99M` raw `data_0008..0018` rows (`|cp| <= 1200` dropped `167,572`; `cp == 0` downsampled to `15%` keep for `pc <= 16` / `40%` for `pc > 16` dropped `1,559,387`; global 64-byte board dedup dropped **`6,691,310` — 44.7% duplicates**). Held-out `val_ltb_curated.part` (`132,641 / 306,790` rows from `data_0019`).

| Dataset | Rows | `cp==0` | `\|cp\|` p25/p50/p75/p90/p99 | `\|cp\|>600` | Unique | `n_mean` | `pc 2-5 / 6-9 / 26-29 / 30-32` |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `val_av` (old) | 122,103 | 1.26% | 71 / 218 / 496 / 685 / 1183 | 15.60% | 100.00% | 21.73 | 1.6 / 5.3 / 21.8 / 15.3 |
| `val_av_fresh` | 376,605 | 1.45% | 72 / 225 / 506 / 697 / 1216 | 16.27% | 99.94% | 21.40 | 2.4 / 6.0 / 21.4 / 15.1 |
| `av_00000` | 1,230,335 | 1.29% | 71 / 217 / 494 / 682 / 1185 | 15.38% | 100.00% | 21.70 | 1.8 / 5.2 / 21.7 / 15.5 |
| `avf_00000` | 1,168,249 | 1.34% | 71 / 221 / 499 / 688 / 1194 | 15.72% | 100.00% | 21.56 | 2.0 / 5.5 / 21.5 / 15.3 |
| `val_hf` (old) | 112,385 | 9.75% | 20 / 69 / 228 / 479 / 1459 | 5.40% | 100.00% | 22.45 | 1.6 / 5.1 / 25.3 / 17.7 |
| `val_ltb_d20` (raw) | 306,790 | **31.68%** | 0 / 19 / 81 / 227 / 648 | 1.39% | **52.42%** | 19.58 | 3.8 / 10.3 / 18.4 / 11.4 |
| `val_ltb_curated` | 132,641 | 11.62% | p50=40 / p90=309 / max=1198 | — | 100.00% | 21.79 | — |
| `ltbc_00000` (curated) | 1,200,000 | 3.45% | 41 / 161 / 409 / 594 / 973 | 9.65% | 100.00% | 21.27 | 0.9 / 4.9 / 20.8 / 12.0 |

**Material-balance calibration (`slope cp/pawn` for `|mat| <= 5` and STM tempo at `mat = 0`):**
- `AV_old` / `AV_fresh`: `mat=-3: -405/-417`, **`mat=0: +32.3/+25.5` (std `149–151`)**, `mat=+3: +477/+478`, **`slope = 135.8–138.8 cp/pawn`**.
- `LTB_curated`: `mat=-3: -375`, **`mat=0: +12.0` (std `196`)**, `mat=+3: +405`, **`slope = 125.2 cp/pawn`**.
- `HF_old`: `mat=-3: -353`, `mat=0: +8.4` (std `249`), `mat=+3: +302`, `slope = 110.6 cp/pawn` (bimodal tails in `pc 2–8`: med `5`, mean `452`).

**Cross-calibration on `4,455` exact overlapping boards** (`7.05M` `AV` vs `6.57M` `ltbc`):
- Overall: `corr = 0.9137`, `slope lt/av = 0.873`, `mean(av - lt) = +13.3 cp`, `med |diff| = 17.0 cp`, `WDL MSE = 0.000980` (~3.3× tighter than `H=128`'s error floor).
- Middlegames (`pc 21–28`, `n=926`): **`corr = 0.9788`**, `mean(av - lt) = +9.9 cp`, `med |diff| = 18.0 cp`, `lt==0: 1.8%`.
- Openings (`pc 29–32`, `n=3,329`): **`corr = 0.9734`**, `mean(av - lt) = +10.4 cp`, `med |diff| = 17.0 cp`, `lt==0: 1.9%`.
- Endgames (`pc 2–10`, `n=188`): **`corr = 0.6768`**, **`mean(av - lt) = +83.8 cp`**, **`lt==0: 54.3%`** — `AV` frequently hallucinated huge scores on tablebase draws (e.g., `+433` on a 4-piece dead draw scored `0` in `LTB`).
- Big disagreements (`|av - lt| > 150 cp`): `48 / 4,455` (`1.08%`), of which `11` are `lt == 0` exact draws and `25` are `|lt| > |av|` deeper tactical finds.

### 7.3 Quantization Clipping & Threat-Row Diagnostics
Audited on `fin_avonly`, `curA`, and `curD` (`H=128, T=32, ed=2`):
- **Scale saturation:** `s_q` stayed frozen at `base_h96` values (`min/p10/p50/p90/max = 7,014 / 9,976 / 14,697 / 24,105 / 37,162`, `l1_s = 3,264`). **`ft_weight` clipped at `±7` on `7.00–7.34%` of entries** (`l1_weight`: `4.86–6.03%`, `ext_weight`: `2.15–2.22%`), while `out_mul` rose `+13%` (`8,335 → 9,386 / 9,428`). Dead neurons: only `2 / 128` (`ft` and `l1`).
- **32 threat row mean `|w|` (% clipped at `±7`) on `curD`:**
  - `0–7` (core threats A): `1.84(3%)  2.11(7%)  2.05(7%)  1.34(4%)  0.75(0%)  0.70(0%)  0.93(1%)  1.27(3%)`
  - `8–15` (core threats B): `1.95(5%)  1.95(5%)  2.21(9%)  1.31(2%)  0.88(2%)  0.73(1%)  0.88(0%)  1.38(3%)`
  - `16–23` (`ext2` A): `1.00(2%)  1.38(1%)  1.06(2%)` **`0.48(0%)  0.43(0%)  0.35(0%)`** `0.70(0%)  0.95(1%)`
  - `24–31` (`ext2` B): `0.92(1%)  2.09(5%)  1.03(2%)` `0.77(2%)` **`0.50(0%)  0.37(0%)`** `0.85(0%)  1.04(2%)`
  - Rows **`19/27`** (`>=3` king-ring attackers), **`20/28`** (undefended king-ring attack), and **`21/29`** (`mobility > 0`, fires ~50% of the time with low signal) are severely under-utilized (`0.35–0.50`, `0%` clipped), while rows `0–2`, `8–10`, and `17/25` (advanced passed pawn) are `1.38–2.21` (`5–9%` clipped).
- **Exact packing overhead:** `launcher = 232 B + src_xz = 6,802–6,825 B` → max `net_xz ≈ 25,711 B` under `32,768 B`. Note that the engine's material-dependent scaling in `src/board.cpp:626` (`score * (145 + 4 * pc) / 240`, `0.67×` at `pc=4` → `1.14×` at `pc=32`) is applied after `nnue::evaluate` and partially damps `AV`'s inflated endgame scores.

### 7.4 Complete Training & Distillation Matrix (RTX 4060)
Upgraded `nnue/train_warm.py` (`--loss-pow`, `--extra-ltb-dir`, `--ltb-mult`, `--no-old-av`, `--val-ltb`, `--cp-max`, `--scale-cp`, `--eval-every`, `--select-on`), `nnue/train_teacher.py` (`--num-threats 32`, `--av-only`, `--extra-av-dir`, `--extra-ltb-dir`, `--val-fresh`, `--val-ltb`), and `nnue/train_distill.py` (`--unfreeze-scales` smooth `log_ds_ft`/`log_ds_l1`, `--from-scratch`, `T=32`, `b16`).

- **Teacher baseline:** `teacher_curated_h512_t32_b16.pt` (71M rows, 90/10 `AV+ltbc`, 3 ep, 7.5 min):
  `ALL=0.004639 (65.75)`, `HF=0.007113`, `old_AV=0.002363` (**−28.5% vs old HF+AV teacher's `0.003306`**), **`FRESH_AV=0.002392 (58.10 cp, −11.64 cp vs fin_avonly)`**, **`LTBC=0.004272 (67.73 cp, −4.98 cp)`**.

| Run | Arch / Data / Recipe | `net_xz` | `HF` MSE | `old_AV` MSE | `FRESH_AV` MSE (MAE) | `LTBC` MSE (MAE) | Elo vs `fin_avonly` (`600g`, `1+0.01`) |
| --- | --- | ---: | --- | --- | --- | --- | ---: |
| `base_h96` | `H=96, T=32, b8, ed=4` (Dec 28) | 22,739 B | 0.007323 | 0.003419 | 0.003479 (71.73) | 0.004664 (71.78) | — |
| `h128_ed2_fit` | `H=128, T=32, b8, ed=2` (`HF+AV`) | 24,922 B | 0.007020 | 0.003605 | 0.003705 (74.00) | 0.004635 (71.83) | — |
| `fin_avonly` | `H=128, T=32, b8, ed=2` (25M `AV`) | 24,916 B | 0.007425 | 0.003201 | 0.003253 (69.74) | 0.004696 (72.71) | **baseline** |
| `ltb20_ep0` | 25M `AV` + raw `LTB d>=20` | 24,857 B | 0.007349 | 0.003223 | 0.003276 (69.83) | 0.004581 (71.39) | +6.37 ± 16.25 (LOS 77.9%) |
| `ltb20_best` | 25M `AV` + raw `LTB d>=20` | 25,131 B | 0.007358 | 0.003316 | 0.003363 (70.78) | **0.004501 (70.07)** | −7.53 ± 16.17 (LOS 18.0%) |
| `curA` | 64M pure `AV`, `pow=2.0`, `tv=2.2e-3` | 24,248 B | 0.008092 | 0.003026 | **0.003068 (67.09)** | 0.004828 (73.54) | **−0.58 ± 18.42** (`135/329/136`, LOS 47.5%) |
| `curD` | 64M `AV` + 6.6M `ltbc` (90/10), `pow=2.0` | 24,337 B | 0.007925 | 0.003053 | 0.003100 (67.28) | **0.004656 (71.36)** | **−0.58 ± 17.78** (`136/327/137`, LOS 47.5%) |
| `curB0` | 64M pure `AV`, `pow=2.5` (ep0) | 25,437 B | 0.007851 | 0.003110 | 0.003143 (68.85) | 0.004874 (75.45) | **−1.74 ± 16.34** (`117/363/120`, LOS 41.7%) |
| `curB` (ep1) | 64M pure `AV`, `pow=2.5` | 25,893 B* | 0.008002 | 0.003055 | 0.003089 (68.11) | 0.004896 (75.52) | over budget |
| `curC` | 82/18 `AV+ltbc`, `pow=2.5` | 26,726 B* | 0.007609 | 0.003110 | 0.003157 (68.76) | 0.004605 (72.65) | over budget |
| `curE` | 64M pure `AV`, `tv=1.2e-3`, 3 ep | 26,623 B* | 0.008267 | **0.003014** | **0.003050 (67.21)** | 0.004924 (74.62) | +2.4 KB for +0.09 cp MAE (saturated) |
| `curF` | 90/10 `AV+ltbc`, `b8`, `tv=1.2e-3`, 3 ep | 27,044 B* | 0.007840 | 0.003026 | 0.003069 (67.18) | 0.004682 (72.06) | over budget |
| `curG` | 82/18 `AV+ltbc`, `b8`, `tv=1.2e-3`, 3 ep | 27,557 B* | 0.007707 | 0.003088 | 0.003136 (67.89) | 0.004574 (70.73) | over budget |
| `curH` | 90/10 `AV+ltbc`, **`b16`**, `tv=1.2e-3`, 3 ep | 27,226 B* | 0.007870 | **0.003017** | **0.003050 (66.99)** | 0.004722 (72.74) | `b16` beat `b8` (`curF`) for only +182 B |
| `dist1_warm_b16` | curated teacher, `α=0.85`, frozen `s_q` | **24,032 B** | 0.008273 | 0.003071 | 0.003104 (67.65) | 0.004937 (74.81) | **−11.01 ± 18.40** (`136/309/155`, LOS 12.0%) |
| `dist2ep1` | curated teacher, `α=0.85`, **unfrozen `s_q`**, `b16` | 25,539 B | 0.008286 | 0.003074 | 0.003112 (67.23) | 0.004863 (73.82) | **−8.11 ± 18.65** (`126/334/140`, LOS 19.7%) |
| `dist2` (ep2) | curated teacher, unfrozen `s_q`, `b16` | 25,733 B* | 0.008132 | 0.003036 | 0.003072 (67.02) | 0.004798 (73.57) | beat `dist1` on all 4 val sets |
| `dist3_scratch_b16` | from-scratch `H=128, b16`, unfrozen `s_q` | 27,827 B* | 0.008437 | 0.003129 | 0.003165 (67.94) | 0.004918 (74.19) | over budget |
| `dist4_scratch_h160` | from-scratch `H=160, b16`, unfrozen `s_q` | 30,457 B* (ep0) | 0.008785 | 0.003407 | 0.003428 (71.68) | 0.005051 (75.27) | cancelled |

*\*Exceeds the `~25,711 B` `net_xz` budget for `32,768 B` packed.*

**Key training lessons:**
1. **Static MAE ≠ Elo on this architecture:** 3,000 games (`curA`, `curD`, `curB0`, `dist1`, `dist2ep1`) all landed flat or negative vs `fin_avonly` despite cutting `FRESH_AV` by up to `−2.65 cp` MAE (`−5.7%` MSE).
2. **Distillation increases compressibility** (`dist1` dropped to `23,916 B` at `ep2` with `preset=9e,lc=2,lp=0,pb=1`), and **unfreezing `s_q` (`log_ds_ft`/`log_ds_l1`)** strictly dominated frozen `s_q` on all 4 validation sets (`HF`, `old_AV`, `FRESH_AV`, `LTBC`).
3. **`H=128` is capacity-saturated, not byte-saturated:** Relaxing reg (`curE` vs `curA`) spent `+2.4 KB` for only `0.09 cp` MAE (`67.09 → 67.00 cp`).
4. **Never rely on chained Elo estimates:** Adding sequential TM steps (`+18.3 + +17.4 + +10.4`) overstated the true gain by `>3×`; direct un-chained proofs measured `+13.90 ± 12.49`.

### 7.5 PGN Analysis & Complete Time-Management / Scaling Experiments
**3,000-game PGN audit (`fin_avonly` at `1+0.01`, `8moves_v3.pgn`):**
- Terminations: `adjudication 1,920 (64.0%)`, `normal 1,072 (35.7%)`, `time forfeit 8 (0.3%)` — almost zero flag risk, meaning `remaining / 31` left large unused clock.
- Ply counts p10/p25/p50/p75/p90: decisive `[78, 96, 121, 151, 198]`, draw `[77, 95, 120, 152, 197]`.
- Effective time spend diagnosis: `stable_moves` (`0.655×` at `d >= 5`) × node-effort fraction (`~0.84×` when `frac ~ 0.90`) reduced effective soft budget by `~0.70×`, so `u/31` effectively played at `~remaining/44`.

**Round A — Screening (`400g`, `0.5+0.005`, vs `base_tm`):**

| Variant | Change | Score (`400g`) | Approx Elo | LOS | PairsRatio |
| --- | --- | --- | ---: | ---: | ---: |
| `tm_nodedrop` | drop `clamp(1.0+(F-e)*.009,.72,1.7)` | **212.0/400 (53.00%, 103/218/79)** | **+20.9** | **97.61%** | **1.33** |
| `tm_31_inc8` | `u/31 + o*4/5` | 206.5/400 (51.62%, 96/221/83) | +11.3 | 85.25% | 1.23 |
| `scale_steep` | `(115+5*pc)/240` | 206.0/400 (51.50%, 87/238/75) | +10.4 | 84.37% | 1.21 |
| `tm_nostab` | drop `(1.18-.105*min(d,5))` | 204.0/400 (51.00%, 91/226/83) | +7.0 | 72.93% | 1.14 |
| `tm_24_inc8` | `u/24 + o*4/5` | 203.0/400 (50.75%, 85/236/79) | +5.2 | 68.80% | 1.04 |
| `scale_mild` | `(190+2*pc)/240` | 202.5/400 (50.62%, 88/229/83) | +4.3 | 67.27% | 1.06 |
| `tm_42_inc8` | `u/42 + o*4/5` | 199.5/400 (49.88%, 85/229/86) | −0.9 | 46.76% | 0.96 |
| `scale_flat` | `(240)/240` | 197.0/400 (49.25%, 77/240/83) | −5.2 | 30.96% | 0.95 |

**Round B — `800g` `1+0.01` Replications (vs `base_tm`):**
- **`rep_nodedrop`** (drops score-drop clamp only): **+18.26 ± 13.60** (`180/482/138`, **LOS 99.58%**, PairsRatio `1.44`; pooled 1,200g **+19.1**, LOS `>99.9%`).
- `rep_stack` (`steep + inc8 + noextra`): `+12.17 ± 15.35` (`169/490/141`, LOS `94.01%`, PairsRatio `1.20`).
- `rep_noextra` (also drops `stable_moves`): `+4.78 ± 13.86` (`156/499/145`, LOS `75.05%`, PairsRatio `0.97`) → **keep `stable_moves`**.
- `rep_inc8_nd` (`u/31 + o*4/5` + nodedrop): `+4.34 ± 13.41` (`145/520/135`, LOS `73.74%`, PairsRatio `1.11`) → keep `o*3/5` at `u/31`.
- `rep_steep` (`115+5*pc`): `+0.87 ± 14.85` (`148/506/146`, LOS `54.57%`) → **keep `145+4*pc`**.
- `rep_xsteep` (`80+6*pc`): `−9.56 ± 13.87` (`132/514/154`, LOS `8.82%`) → **keep `145+4*pc`**.

**Round C — `TIME_SOFT` Sweep on `nodedrop` (`600g` `1+0.01`, disjoint openings):**
- vs `rep_nodedrop` (`u/31+0.6·o`): `nd_u46` (302g) **`−20.73 ± 22.42`** (LOS `3.44%`), `nd_u38` **`−7.53 ± 16.01`** (LOS `17.80%`), **`nd_u24` `+17.39 ± 15.23`** (LOS `98.75%`, PairsRatio `1.45`).
- vs `nd_u24` (`u/24+0.6·o`): `u19_o6` `+6.95 ± 16.05` (LOS `80.22%`), `u15_o6` `+5.21 ± 15.52` (LOS `74.49%`), `u12_o6` `+6.95 ± 16.13` (LOS `80.10%`), `u24_o8` `+8.11 ± 16.28` (LOS `83.57%`), **`u16_o9` (`u/16+0.9·o`) `+10.43 ± 16.90`** (LOS `88.71%`, PairsRatio `1.26`), `u24_h3` (`hard = 3·Y`) `−9.27 ± 17.13` (LOS `14.42%` → **keep `hard = 9/2·Y`**).

**Round D — Direct Un-chained Proofs & Tie-breakers (0 timeouts across all runs):**
- **`u16_o9` vs orig `fin_avonly` (`base_tm`)**:
  - `0.5+0.005` (`600g`): **+9.27 ± 19.53** (`145/326/129`, LOS `82.42%`, PairsRatio `1.25`)
  - **`1+0.01` (`1,000g`)**: **+13.90 ± 12.49** (`217/606/177`, **LOS `98.56%`**, PairsRatio `1.33`)
  - **`2+0.02` (`600g`)**: **+13.90 ± 15.52** (`110/404/86`, **LOS `96.07%`**, PairsRatio `1.30`)
  - **Pooled (`2,200g`)**: **+12.64 ± 8.8** (**LOS `99.74%`**)
- Tie-breakers (`800g` `1+0.01`): `u16_o9` vs `rep_nodedrop` **+7.38 ± 15.39** (`168/481/151`, LOS `82.67%`); `nd_u24` vs `base_tm` **+6.95 ± 13.51** (`152/512/136`, LOS `84.36%`).

### 7.6 Committed Result & Best Packed Launchers (`93b2d2e`)
- Applied `TIME_SOFT = remaining / 16 + increment * 9 / 10` (`src/main.cpp:395`) and removed the score-drop clamp + dead `previous_score` (`src/search.cpp:1041-1045`) under `#ifdef QUARK_NNUE`.
- **`nnue/build/quark-mini-final-tm`**: **`31,950 B`** (**818 B free**, −222 B vs `fin_avonly` `32,172 B`), `launcher=232 B + src_xz=6,802 B + net_xz=24,916 B`, smoke check passed (`uciok readyok bestmove d2d4`).
- **`nnue/build/quark-mini-final-tm-portable`**: **`31,876 B`** (**892 B free**), smoke check passed.
- Nano check: `./mini native` + `g++ -O2 -std=c++23 -mbmi2 -fsyntax-only` passed (`-mbmi2` required for `__builtin_ia32_pext_di`).
- Note: `nnue/build/cur_match/` and scratch data scripts live under gitignored `nnue/build/`.

### 7.7 Highest-ROI Next Steps (Toward `+320–340 Elo`)
1. **Self-play / DAgger + WDL blending:** Generate Quark Mini games, collect the quiet/swing positions where it actually blunders, blend real game outcomes (`WDL`) with deep Stockfish / `teacher_curated` evals, and fine-tune (don't spend more GPU time chasing static `AV`/`LTB` MSE).
2. **Replace the 4 nearly-dead `ext2` threat rows (`19/27`, `20/28`, `21/29`, mean `|w|` `0.35–0.50`):** Swap in high-signal, zero-extra-PEXT features (e.g., king pawn shield, rook open/semi-open file, bishop/knight outposts, or finer passed-pawn rank buckets).
3. **Test `unfrozen s_q` (`log_ds_ft`/`log_ds_l1`) + `b16` directly on self-play/DAgger data** (`7.34%` `ft` weights currently hit `±7`), keeping `net_xz <= 25,700 B`.
4. **Verify `u16_o9` on non-increment TCs** if ever tested under sudden-death (`inc = 0`).
5. **Re-check `curA`/`curD` or `ltb20_ep0` directly against `fin_tm`** only if combining with new features/data.
