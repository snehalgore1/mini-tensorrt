# Milestone 1B hypotheses: pre-registered before their experiments

Each hypothesis is written down **before** its data exists:
- the claim
- the experiment that tests it
- the decision rule
- my prediction and the reasoning behind it

The verdict is added only after the measured outputs are pasted. It is presented for approval
(Checkpoint 5), and negative results are kept.

---

## H1: making the routing host-visible is a large share of V0 at small T

- **Claim.** In V0, the D2H copy of `offsets` plus the stream sync, together with the GPU
  idling while the host waits and then issues the expert GEMMs, is a large share of layer time
  when T is small.
- **Experiment.** `bench_moe_cuda` (V0 vs V0-oracle):
  - T ∈ {1, 4, 16, 64, 256, 1024, 4096} × routing ∈ {uniform, zipf s=1.2, same4}
  - CUDA-event p50 over 200 iterations, interleaved
  - same forced segments, same kernels, same cuBLAS calls
- **Measured quantity.** Δ = p50(V0) − p50(V0-oracle), and the share Δ / p50(V0).
- **Decision rule (proposed, needs your approval).**
  - H1 is **supported** if the share is ≥ 10% for some routing at T ≤ 16.
  - It is **refuted** if the share is < 10% at every T ≤ 16.
  - Results whose Δ is smaller than the run-to-run spread (p95 − p50 of V0-oracle) are reported
    as "not resolved", not as a number.
- **My prediction (estimate, made before any data): H1 is likely refuted at real gpt-oss-20b
  dims.**
  1. **Where the time goes.** Even at T = 1 the layer reads every touched expert's weights:
     4 experts × 99.6 MB ≈ 398 MB.
  2. **GEMM time at T = 1.** At the T4's 320 GB/s spec bandwidth that is ≳ 1.2 ms. With
     M = 1 GEMMs, cuBLAS is unlikely to reach the spec, so probably more.
  3. **The sync's cost.** It is one tiny D2H copy (132 B), the host waking up, and then the
     first cuBLAS launch. I expect it in the **tens of microseconds**.
  4. **Resulting share.** About 1–5% at T = 1, falling as T grows.
  5. **Where it could fail.** If cuBLAS launch latency at small M is much worse than expected,
     or if the host-side loop over 2·U GEMM launches is slow, the oracle hides part of it. The
     oracle still issues those launches, though, so the loop is not part of Δ.
- **Why it is still worth measuring.**
  - The prediction depends on the expert weights being large.
  - The same experiment at small hidden sizes, or with a faster GEMM (V1/V2), would raise the
    share. The stage breakdown (`--stages`) shows how close the GEMMs are to weight-streaming
    speed.
  - A refuted H1 is a real result: "for a 20B-dim MoE layer on a T4, removing the host sync is
    not where the time is."

**Verdict: refuted** (session 1; decision rule approved; T = 1 rows are not resolved, see below).

- **Run.** Colab T4 (sm_75), driver 580.82.07, CUDA 13.0, sha `18f24a9`, 200 timed iterations
  after 20 warm-up, L2 scrubbed. Raw data: `docs/moe/data/bench_moe_cuda_v0_s1.csv` and the
  stage breakdown in `docs/moe/data/bench_moe_cuda_v0_s1_stdout.txt`.
- **Correctness gate.** `moe_cuda_test` passed 92/92 on the T4 at `ee4b9c4`. That commit fixed
  two test-side problems found by the first run (D-MoE-21); the kernels and the timed path are
  the same as at `18f24a9`.

| Routing | T | Experts touched | V0 p50 (ms) | V0-oracle p50 (ms) | Δ (µs) | Share Δ / V0 | Spread (µs) | Resolved? |
|---|---|---|---|---|---|---|---|---|
| uniform | 1 | 4 | 1.770 | 1.747 | 22.9 | 1.29% | 326 | no |
| zipf | 1 | 4 | 1.768 | 1.749 | 19.2 | 1.09% | 327 | no |
| same4 | 1 | 4 | 1.777 | 1.749 | 28.1 | 1.58% | 325 | no |
| uniform | 4 | 14 | 5.923 | 5.902 | 20.5 | 0.35% | 18 | yes |
| zipf | 4 | 9 | 3.791 | 3.769 | 21.2 | 0.56% | 117 | no |
| same4 | 4 | 4 | 1.696 | 1.675 | 20.3 | 1.20% | 260 | no |
| uniform | 16 | 27 | 11.028 | 11.005 | 23.5 | 0.21% | 24 | no |
| zipf | 16 | 21 | 8.869 | 8.849 | 19.7 | 0.22% | 16 | yes |
| same4 | 16 | 4 | 2.092 | 2.066 | 26.1 | 1.25% | 26 | yes |

Spread = p95 − p50 of V0-oracle. The share column is shown for every row, but per the rule
only resolved rows (Δ > spread) count toward the verdict.

- **Why refuted.** Every resolved row at T ≤ 16 has a share below 10%; the largest is 1.25%
  (same4, T = 16).
- **The T = 1 caveat.** The three T = 1 rows are not resolved: their p95 sits ~0.33 ms above
  p50 (CV ≈ 6%), so Δ is inside the spread. Their Δ (19–28 µs) is nevertheless the same as
  in the resolved rows, and an independent measurement agrees: the stage breakdown's
  `routing_visible` stage is 0.011–0.019 ms in V0 against 0.002–0.003 ms in V0-oracle at
  every T and routing. A share near 10% at T = 1 would need Δ ≈ 177 µs, 6–9× the Δ any T = 1
  row shows.
- **Against the prediction.** The prediction was "likely refuted", with the sync in the tens of
  microseconds and a share of about 1–5% at T = 1. Measured: Δ ≈ 20–28 µs, share 1.1–1.6% at
  T = 1, falling as T grows. Both parts held.
- **Where the time is instead.** gemm1 + gemm2 are 93–99% of the summed stage time in every
  row. At T = 1 the layer reads 4 × 99.6 MB of expert weights in 1.77 ms: a derived
  ~225 GB/s, 70% of the T4's 320 GB/s spec (derived from time ÷ bytes, not a hardware counter).
- **Still open.** The plan's second session (another day) has not run yet. Across sessions the
  conclusion is compared, not the timings.

## H2: a sync-free grouped GEMM beats per-expert cuBLAS in the middle range of T

Pre-registered 2026-12-18, at the V1 checkpoint (D-MoE-22), before V1 has run on a GPU.

- **Claim.** V1 (one launch per projection of our own grouped GEMM, reading `offsets` on the
  device, no host sync) is faster than V0 (D2H + sync + one cuBLAS SGEMM per touched expert)
  when T is in the middle range, where every expert gets a small slice of rows.
- **Why it could hold (from session 1, RESULTS.md 1B).** At T = 64 and 256 with uniform or zipf
  routing, V0 issues ~32 small cuBLAS calls of about 8–32 rows each, and is neither weight-bound
  nor compute-bound: at T = 256 it reaches only 138 GB/s and 2.2 TFLOP/s (derived). A single
  launch over all experts keeps every SM busy across experts instead of one expert at a time.
- **Experiment.** `bench_moe_cuda` with V1 added to the interleaved variants: the same grid
  (T ∈ {1, 4, 16, 64, 256, 1024, 4096} × routing ∈ {uniform, zipf s=1.2, same4}), the same
  forced segments, the same non-GEMM kernels, 200 iterations, CUDA-event p50 / p95, L2
  scrubbed. Run only after `moe_cuda_test` passes on the T4 with the V1 checks.
- **Measured quantity.** Speedup = p50(V0) / p50(V1), and Δ = p50(V0) − p50(V1).
- **Decision rule (approved 2026-12-18).**
  - H2 is **supported** if the speedup is ≥ 1.2× for **both** uniform and zipf at **both**
    T = 64 and T = 256, and in each of those four rows Δ is larger than the run-to-run spread
    (the larger of V0's and V1's p95 − p50).
  - It is **refuted** otherwise. A row whose Δ is inside the spread counts as "no resolved
    speedup".
  - The other rows (small T, large T, same4) are reported in full but do not decide H2.
- **My prediction (estimate, made before any data).**
  - **T = 64–256, uniform / zipf: 1.2–1.5×. H2 supported.** This is the weakest point of V0.
  - **T ≤ 16: about 1.0–1.2×.** V0 already streams weights at 59–76% of spec. V1's first tile
    (64×128) gives only ~90–180 active blocks on 40 SMs at T = 1, which may limit the bytes in
    flight; if so, split-K is the next measured step, not part of V1.
  - **T ≥ 1024: V1 slower than V0, perhaps 0.5–0.9×.** cuBLAS runs at 3.1–3.3 TFLOP/s there, and
    a first register-blocked kernel rarely matches it. A loss here is kept as a result: it is the
    case for a shape-based dispatcher (V1 below a crossover T, cuBLAS above it).
  - Session 1 measured V0's host sync at ~20–28 µs, so nearly all of any V1 gain must come
    from the GEMM itself, not from removing the sync.

- **Verdict: refuted** (V1 session 1, 2026-12-19; approved 2026-12-19). V1 is slower than
  V0 in all 21 rows, including the four decision rows, by far more than the run-to-run spread.
  - **Run.** Colab T4 (sm_75, 40 SMs), driver and runtime API 13000 (from the benchmark
    header; the `nvidia-smi` record was not pasted), sha `fc3e223`. Clocks
    before: 1590 MHz SM / 5000 MHz memory, 79 °C, 49.9 W; after: 1590 / 5000 MHz, 76 °C, 47.3 W.
  - **Correctness gate.** `moe_cuda_test` 131 passed, 0 failed at `fc3e223`, including all 39
    V1 checks. The one compute-sanitizer summary that was pasted reports 0 errors; the other
    two tools' summaries were not in the paste.
  - **Decision rows** (speedup = p50(V0) / p50(V1); spread = the larger p95 − p50):

    | Routing | T | V0 p50 (ms) | V1 p50 (ms) | Speedup | Spread (ms) | Needed |
    |---|---|---|---|---|---|---|
    | uniform | 64 | 17.10 | 46.05 | 0.37× | 3.19 | ≥ 1.2× |
    | zipf | 64 | 15.62 | 37.37 | 0.42× | 2.52 | ≥ 1.2× |
    | uniform | 256 | 26.51 | 47.98 | 0.55× | 1.09 | ≥ 1.2× |
    | zipf | 256 | 27.41 | 51.83 | 0.53× | 1.67 | ≥ 1.2× |

  - **Robust to the measurement problem found in this run (D-MoE-23).** With three variants
    interleaved, p50s at T = 16–1024 depend on run order. The back-to-back stage sums give the
    same verdict: 0.71×, 0.54×, 0.76×, 0.70× for the four rows.
  - **Against the prediction.**
    - Middle T, predicted 1.2–1.5×: **wrong**, measured 0.37–0.55× (0.54–0.76× back-to-back).
    - Small T, predicted 1.0–1.2×: **wrong**, measured 0.39–0.46× at T ≤ 16.
    - Large T, predicted slower at 0.5–0.9×: **held**, measured 0.68–0.77×.
  - **Why (derived from stage times and FLOP counts; not profiled).** Two separate causes.
    - **Padded rows.** A 64-row tile runs all 64 rows' multiply-adds even when the expert owns
      one row. For same4 the computed rows stay at 256 from T = 1 to T = 64 (4 to 256 real
      rows), and V1's GEMM time barely moves: 4.47, 4.49, 4.73, 5.40 ms. Over computed rows
      that is 2.4–2.9 TFLOP/s, so the kernel is busy, mostly on zeros. V0's cuBLAS calls are
      weight-read-bound at small T and spend no compute on padding.
    - **A slower inner loop.** Where padding is negligible (T ≥ 256), V1 runs at about
      2.4 TFLOP/s against cuBLAS's 3.0–3.1, about 80%.
  - **What the prediction missed.** It assumed small T would stay weight-read-bound for V1 as it
    is for V0. A fixed 64-row tile turns small per-expert M into a compute problem instead. A
    grouped MoE GEMM needs a small-M path that reads each expert's weights once for its few
    rows; tile size has to follow rows per expert.

## H2b: a small-M path makes V1 faster than V0 at small T

Pre-registered 2026-12-19, at the small-M checkpoint (D-MoE-24), before the small-M kernel has
run on a GPU. Named H2b, not H3, because H3–H5 are reserved for other questions.

- **Claim.** V1 with the small-M path (experts with ≤ 32 rows go to a weight-streaming kernel
  that reads each weight once for all of the expert's rows; larger experts stay on the 64×128
  tiled kernel) is faster than V0 at T ≤ 16.
- **Why it could hold (from H2's run).** The H2 kernel lost at small T because a 64-row tile
  computes padding: same4 V1 GEMM time stayed at 4.5–5.4 ms for T = 1–64. Without padding, the
  GEMMs at small T are weight reads, where V0's cuBLAS calls reach 59–76% of the 320 GB/s spec
  (session 1, derived).
- **Experiment.** `bench_moe_cuda --variants V0,V1` (exactly two variants interleaved, D-MoE-23)
  over the usual grid (T ∈ {1, 4, 16, 64, 256, 1024, 4096} × uniform / zipf s=1.2 / same4),
  200 iterations, CUDA-event p50 / p95, L2 scrubbed, with the stage breakdown. Run only after
  `moe_cuda_test` passes on the T4 with the small-M checks. A second run,
  `--variants V1-tiled,V1`, attributes the change to the small-M path; it does not decide H2b.
- **Measured quantity.** Speedup = p50(V0) / p50(V1).
- **Decision rule (approved 2026-12-19).**
  - H2b is **supported** if the speedup is ≥ 1.1× in **all 9 rows** at T ∈ {1, 4, 16}, and in
    each of them Δ = p50(V0) − p50(V1) is larger than the spread (the larger of the two
    variants' p95 − p50).
  - It is **refuted** otherwise.
  - Rows at T ≥ 64 are reported in full but do not decide H2b. The back-to-back stage sums are
    reported as a cross-check, as in H2.
- **My prediction (estimate, made before any data).**
  - **T ≤ 16: 1.1–1.3×, H2b supported.** Weight reads at ~80–85% of spec against V0's 59–76%.
  - **T = 64, uniform / zipf (~8 rows per expert): 1.1–1.3×.** Same argument.
  - **T = 256 (~32 rows per expert, at the threshold): about 1.0×.**
  - **T ≥ 1024: still slower, ~0.7–0.8×.** Every expert is large and stays on the tiled kernel,
    which ran at ~80% of cuBLAS.
  - **Risk to the prediction.** If the streaming kernel cannot keep enough loads in flight, it
    may reach only V0's 59–76%, and the speedup at T ≤ 16 would be ~1.0×.

- **Verdict: refuted** (small-M session 1, 2026-12-19; approved 2026-12-19). V1 is slower than
  V0 in all 9 decision rows, 0.48–0.94×. In 8 of them V1's extra time is larger than the
  spread; in the ninth (same4, T = 1) it is inside it, because V1's p95 had a tail (2.66 ms).
  - **Run.** Colab T4 (sm_75, 40 SMs), driver 580.82.07, CUDA 13.0 (`nvcc` V13.0.88), sha
    `ab8e374`. Clocks before: 1590 MHz SM / 5000 MHz memory, 77 °C, 42.6 W; after: 1590 /
    5000 MHz, 76 °C, 42.2 W.
  - **Correctness gate.** `moe_cuda_test` 177 passed, 0 failed at `ab8e374`. memcheck,
    racecheck and synccheck each report 0 errors.
  - **Decision rows** (speedup = p50(V0) / p50(V1); spread = the larger p95 − p50):

    | Routing | T | V0 p50 (ms) | V1 p50 (ms) | Speedup | V1 − V0 (ms) | Spread (ms) | Needed |
    |---|---|---|---|---|---|---|---|
    | uniform | 1 | 1.81 | 2.03 | 0.89× | +0.21 | 0.15 | ≥ 1.1× |
    | zipf | 1 | 1.82 | 2.05 | 0.89× | +0.23 | 0.19 | ≥ 1.1× |
    | same4 | 1 | 1.82 | 2.04 | 0.89× | +0.22 | 0.62 | ≥ 1.1× |
    | uniform | 4 | 6.13 | 6.54 | 0.94× | +0.40 | 0.10 | ≥ 1.1× |
    | zipf | 4 | 3.90 | 4.43 | 0.88× | +0.53 | 0.09 | ≥ 1.1× |
    | same4 | 4 | 1.73 | 2.16 | 0.80× | +0.43 | 0.19 | ≥ 1.1× |
    | uniform | 16 | 11.33 | 12.54 | 0.90× | +1.21 | 0.06 | ≥ 1.1× |
    | zipf | 16 | 9.13 | 10.69 | 0.85× | +1.56 | 0.15 | ≥ 1.1× |
    | same4 | 16 | 2.09 | 4.33 | 0.48× | +2.24 | 0.07 | ≥ 1.1× |

  - **Cross-check.** The back-to-back stage sums give 0.81–0.94× in the same rows (0.51× for
    same4, T = 16). At T ≤ 16 each variant's p50 is within about 3% of its stage sum.
  - **Against the prediction.**
    - T ≤ 16, predicted 1.1–1.3×: **wrong**, 0.48–0.94×.
    - T = 64 uniform / zipf, predicted 1.1–1.3×: **wrong**, 0.66× and 0.70×.
    - T = 256, predicted about 1.0×: **wrong**, 0.40–0.66×.
    - T ≥ 1024, predicted 0.7–0.8×: **roughly held**, 0.66–0.76×.
  - **Why (derived from stage times and weight bytes; not profiled).** Two causes.
    - **The named risk happened: the streaming kernel reads weights slower than cuBLAS.** At
      T = 1 each GEMM stage is a read of the 4 touched experts' weights. gemm1 reads 265 MB:
      V0 1.06 ms ≈ 250 GB/s, V1 1.23 ms ≈ 217 GB/s. gemm2 reads 133 MB: V0 0.68 ms ≈ 196 GB/s,
      V1 0.71 ms ≈ 186 GB/s. The padding cost is gone (V1 is 1.8–2.0× faster than V1-tiled in
      8 of the 9 rows at T ≤ 16; same4, T = 16 ties at 0.98×), but what is left is a weight-read
      race, and cuBLAS wins it.
    - **Rows above 8 reread the weights.** The kernel holds 8 rows of accumulators, so an expert
      with m rows reads its weights ⌈m/8⌉ times. same4, T = 16 (16 rows per expert, 2 passes)
      doubles the GEMM time (gemm1 2.58 vs 1.33 ms), and uniform T = 256 (~32 rows, 4 passes) is
      0.40× V0 and 0.67× V1-tiled. The threshold of 32 is too high for this kernel.
  - **What the prediction missed.** It assumed that once padding was gone, a hand-written
    streaming kernel would read weights faster than cuBLAS's small-M kernels (80–85% of spec
    against 59–76%). It reached about 68% on gemm1, below cuBLAS. The sync V1 removes is worth
    ~0.01 ms of GPU time per layer (routing-visible stage 0.013 → 0.002 ms), so at small T a
    sync-free layer wins only if its GEMM is at least as fast as cuBLAS's.

## H2c: lowering the small-M threshold from 32 to 8 helps where experts have 9–32 rows

Pre-registered 2026-12-19, at the threshold-8 checkpoint (D-MoE-26), before the change has run
on a GPU. It tests the change itself, not V1 against V0.

- **Claim.** V1 with threshold 8 (experts with 1–8 rows take the streaming kernel, one pass over
  the weights; larger experts take the tiled kernel) is faster than V1-sm32 (threshold 32, the
  V1 H2b measured) where experts have 9–32 rows, and slower nowhere.
- **Why it could hold (from the H2b session, derived).** The streaming kernel reads each
  expert's weights once per 8 rows. At 16 rows per expert (same4, T = 16) it tied the tiled
  kernel (V1-tiled / V1 = 0.98×); at ~32 rows on average (uniform, T = 256) it lost (0.67×).
- **Experiment.** `bench_moe_cuda --variants V1-sm32,V1 --stages` over the usual grid
  (T ∈ {1, 4, 16, 64, 256, 1024, 4096} × uniform / zipf s=1.2 / same4), 200 iterations,
  CUDA-event p50 / p95, L2 scrubbed. Run only after `moe_cuda_test` passes on the T4 with the
  new checks. The two variants take similar times, which should keep the interleaving order
  effect of D-MoE-23 / D-MoE-25 small; the back-to-back stage sums are reported as a
  cross-check. A second run, `--variants V0,V1`, shows where V1 now stands against V0; it does
  not decide H2c.
- **Measured quantity.** Speedup = p50(V1-sm32) / p50(V1).
- **Decision rule (approved 2026-12-19).**
  - H2c is **supported** if both hold:
    - at uniform, T = 256 the speedup is ≥ 1.2×, and Δ = p50(V1-sm32) − p50(V1) is larger than
      the spread (the larger of the two variants' p95 − p50);
    - in no row of the grid is V1 slower than V1-sm32 by more than that row's spread.
  - It is **refuted** otherwise.
- **My prediction (estimate, made before any data).**
  - **T ≤ 4: 1.0×, identical code paths.** No expert has more than 8 rows (at most T rows).
  - **uniform, T = 256: about 1.5×.** V1 becomes V1-tiled for nearly every expert (34.5 vs
    51.6 ms in the H2b session's attribution run).
  - **zipf, T = 256: about 1.05–1.1×** (attribution run: V1-tiled / V1 = 0.93×).
  - **same4 T = 16, and T = 64 uniform / zipf: about 1.0–1.1×.** 9–16 rows tie either way.
  - **T ≥ 1024: 1.0×.** Every expert has more than 32 rows.
  - **Not predicted:** V1 beating V0 anywhere. The weight-read gap at T ≤ 4 (D-MoE-25) is
    untouched by this change.
  - **Caveat on the value 8.** It comes from two measured points (16 rows tie, ~32 lose), not a
    sweep; 8 is the one-pass point, and anything from 8 to 16 should perform about the same.

- **Verdict: refuted** (threshold-8 session 1, 2026-12-21; approved 2026-12-21). The speedup at
  uniform T = 256 is real, but two rows are slower by more than their spread.
  - **Run.** Colab T4 (sm_75, 40 SMs), driver 580.82.07, CUDA 13.0, sha `e1fce85`. Clocks before:
    1590 MHz SM / 5000 MHz memory, 76 °C, 41.7 W; after: 1590 / 5000 MHz, 76 °C, 42.2 W.
  - **Correctness gate.** `moe_cuda_test` 213 passed, 0 failed. memcheck, racecheck and synccheck
    each report 0 errors.
  - **Rows that settle it** (speedup = p50(V1-sm32) / p50(V1)):

    | Routing | T | V1-sm32 p50 (ms) | V1 p50 (ms) | Speedup | Spread (ms) | Back-to-back | Condition |
    |---|---|---|---|---|---|---|---|
    | uniform | 256 | 52.79 | 34.91 | 1.51× | 0.76 | 1.32× | ≥ 1.2×: met |
    | zipf | 16 | 10.79 | 11.44 | 0.94× | 0.19 | 0.97× | not slower: **failed** |
    | uniform | 64 | 21.97 | 22.68 | 0.97× | 0.25 | 0.93× | not slower: **failed** |

    The other 18 rows are faster or within their spread.
  - **Against the prediction.**
    - T ≤ 4, predicted 1.0×: **held**.
    - uniform T = 256, predicted about 1.5×: **held** interleaved (1.51×), 1.32× back-to-back.
    - zipf T = 256, predicted 1.05–1.1×: slightly better, 1.15× (1.06× back-to-back).
    - same4 T = 16 and T = 64 uniform / zipf, predicted 1.0–1.1×: same4 (1.01×) and zipf (1.10×)
      **held**, uniform T = 64 (0.97×) was **wrong**.
    - T ≥ 1024, predicted 1.0×: **held**, except zipf T = 1024 at 1.04×, where some experts
      evidently still have 9–32 rows.
    - zipf T = 16 had no prediction. It should have had one.
  - **What the prediction missed.** I generalized a tie at exactly 16 rows (same4, T = 16) to all of
    9–16. The tiled kernel costs the same for any expert with 1–64 rows, and so do two streaming
    passes for 9–16 rows, but the tie was within noise and hid a small streaming advantage. At
    uniform T = 64 the only experts moved have 9–12 rows, and the row got slower.
  - **What it suggests.** A threshold of 16 should remove both slowdowns and keep most of the
    T = 256 gain. Untested; it needs its own hypothesis.

## H2d: threshold 16 keeps threshold 8's gain without its slowdowns

Pre-registered 2026-12-21, at the threshold-16 checkpoint (D-MoE-28), before the change has run
on a GPU. It compares V1 with its own earlier thresholds, not with V0.

- **Claim.** V1 with threshold 16 (experts with 1–16 rows take the streaming kernel, at most two
  passes; larger experts take the tiled kernel) keeps the uniform T = 256 gain over threshold 32,
  and removes the slowdowns H2c found at zipf T = 16 and uniform T = 64.
- **Why it could hold (from the H2c session).** Moving experts with 9–12 rows to the tiled kernel
  slowed uniform T = 64; moving larger ones sped up T = 256.
- **Experiment.** Two runs over the usual grid (T ∈ {1, 4, 16, 64, 256, 1024, 4096} × uniform /
  zipf s=1.2 / same4), 200 iterations, CUDA-event p50 / p95, L2 scrubbed, one pair of variants
  per run: `--variants V1-sm32,V1 --stages` and `--variants V1-sm8,V1 --stages`. Run only after
  `moe_cuda_test` passes on the T4 with the new checks.
- **Measured quantity.** Speedup = p50(other) / p50(V1), interleaved. The back-to-back stage sums
  are reported as a cross-check and do not decide.
- **Decision rule (approved 2026-12-21).** Spread = the larger of the two variants' p95 − p50.
  - H2d is **supported** if all of these hold:
    - vs V1-sm32: at uniform T = 256 the speedup is ≥ 1.2× and larger than the spread;
    - vs V1-sm8: uniform T = 64 and zipf T = 16 are both faster by more than their spread;
    - in both runs, V1 is slower by more than the spread in no row.
  - It is **refuted** otherwise.
- **My prediction (estimate, made before any data): supported.**

  | Row | vs threshold 32 | vs threshold 8 | Why |
  |---|---|---|---|
  | T ≤ 4 | 1.0× | 1.0× | at most 4 rows per expert: same code path |
  | zipf T = 16 | 1.0× | about 1.06× | at most 16 rows per expert: same path as 32 |
  | same4 T = 16 | 1.0× | about 1.0× | exactly 16 rows per expert |
  | uniform T = 64 | 1.0× | about 1.03× | largest expert has 12 rows: same path as 32 |
  | uniform T = 256 | about 1.5× | 1.0× | every expert has > 16 rows: same path as 8 |
  | zipf T = 64, 256 | 1.05–1.2× | 1.0–1.05× | a mix of expert sizes |
  | same4 T ≥ 64 | 1.0× | 1.0× | at least 64 rows per expert: tiled in all three |
  | T ≥ 1024 | 1.0–1.05× | 1.0× | almost every expert is large |

  - **Main risk: same4 T = 16 vs threshold 8.** In the H2c run streaming was 0.06 ms slower there,
    against a spread of 0.07 ms. It could fail the no-slower condition narrowly.
- **This is the last threshold test, whatever the result.** The remaining gap to V0 at small T is
  weight-read speed (D-MoE-25), which a threshold cannot change.

- **Verdict: refuted** (threshold-16 session 1, 2026-12-21; approved 2026-12-21). Every condition
  is met except one: at zipf T = 64, V1 is slower than V1-sm8 by more than the spread.
  - **Run.** Colab T4 (sm_75, 40 SMs), driver 580.82.07, CUDA 13.0, sha `02bf243`. Clocks before
    and after both runs: 1590 MHz SM / 5000 MHz memory, 76 °C, 45.2–45.8 W.
  - **Correctness gate.** `moe_cuda_test` 253 passed, 0 failed. memcheck, racecheck and synccheck
    each report 0 errors.
  - **Rows that settle it** (speedup = p50(other) / p50(V1)):

    | Compared with | Routing | T | Other p50 (ms) | V1 p50 (ms) | Speedup | Spread (ms) | Back-to-back | Condition |
    |---|---|---|---|---|---|---|---|---|
    | V1-sm32 | uniform | 256 | 57.33 | 40.25 | 1.42× | 0.79 | 1.34× | ≥ 1.2×: met |
    | V1-sm8 | uniform | 64 | 23.02 | 22.15 | 1.04× | 0.24 | 1.06× | faster: met |
    | V1-sm8 | zipf | 16 | 11.96 | 11.19 | 1.07× | 0.08 | 1.05× | faster: met |
    | V1-sm8 | zipf | 64 | 18.96 | 19.52 | 0.97× | 0.42 | 1.01× | not slower: **failed** |

    V1 is slower by more than the spread in none of the other 41 rows.
  - **Against the prediction.** I predicted supported; that was **wrong**. By row:
    - zipf T = 64 vs 8, predicted 1.0–1.05×: **wrong**, 0.97×.
    - uniform T = 256 vs 32, predicted about 1.5×: slightly lower, 1.42×.
    - Every other predicted row **held**, including the one flagged as the main risk (same4
      T = 16 vs 8: 0.999×).
    - uniform T = 16 had no prediction. It should have had one; it was 1.00× in both runs.
  - **What is not explained.** The failing row is slower interleaved (0.97×) but not back-to-back
    (1.01×), unlike the three gains, which show up both ways. This may be the interleaving order
    effect of D-MoE-25 / D-MoE-27 and not a kernel cost, but it was not tested. The rule makes
    interleaved p50 decide, so the verdict stands.
  - **What follows.** 16 stays the default (D-MoE-29), and there are no more threshold tests.

## H2e: V1's small-M kernel is limited by too few weight reads in flight

Pre-registered 2026-12-21, at the weight-read diagnosis checkpoint (D-MoE-30), before the
benchmark has run on a GPU. It asks why V1 loses to V0 at small T. It changes nothing in V1.

- **Claim.** With one row per expert, the streaming kernel is held back by how many weight reads
  an SM has in flight, not by the memory itself and not by its arithmetic.
- **Why it could hold.**
  - From the code: a block uses 40 KB of shared memory (8 KB of A rows, 32 KB for the final sum),
    and the T4 allows 64 KB per SM. So one block runs per SM: 8 warps of a possible 32.
  - From the H2d session at T = 1 (derived): gemm1 has 180 working blocks and gemm2 92, on 40 SMs,
    so 5 and 3 rounds. Both take about 0.25 ms per round (1.25 / 5 and 0.73 / 3), as if each
    block ran at a fixed speed. At T = 4 the fit is looser (0.26–0.27 ms). A hint, not evidence.
- **Experiment.** `bench_weight_read`: seven kernels read the same weights, one row per expert.
  200 iterations in a freshly shuffled order, CUDA-event p50 / p95, L2 scrubbed.

  | Kernel | What it is |
  |---|---|
  | A | read only, 4 blocks per SM: the fastest read we can write |
  | B | V1's path, unchanged |
  | B-copy | a copy of B's kernel inside the benchmark (control) |
  | C | B-copy without the math: same loads, staging and barriers |
  | D2, D4 | C with less shared memory, so 2 or 4 blocks fit per SM |
  | E | cuBLAS, one SGEMM per expert, as in V0 |

- **Decision rule (approved 2026-12-21).** Only gemm1 with 4 experts decides (T = 1, same4). H2e is
  **supported** if all three hold on interleaved p50, and **refuted** otherwise:
  1. B / A ≥ 1.10×: there is room to improve.
  2. C / D ≥ 1.10×, by more than the spread (the larger of the two p95 − p50): more reads in
     flight help.
  3. B / C < 1.10×: the math is not the main cost.
- **Details fixed after approval, before any data.**
  - D is the faster of D2 and D4 by p50.
  - The run is **inconclusive**, not a verdict, if B and B-copy differ by more than 5% (C and D
    would then say nothing about B), or if the CUDA runtime does not report 1 / 1 / 2 / 4 blocks
    per SM for B-copy / C / D2 / D4.
  - If E is faster than A, A is not a ceiling. Rule 1 still applies as written, and the write-up
    says so.
- **Known weakness of the deciding row.** 180 blocks over 80 or 160 slots still leave a last round
  of 20 blocks, which hides part of any gain from D. The same kernels also run with all 32 experts
  (1440 blocks), where that tail is negligible. Those rows and gemm2 are reported and do not
  decide.
- **Profiler.** If Colab allows hardware counters, Nsight Compute adds DRAM bytes and bandwidth, warp
  stall reasons and the SM balance for V1's and cuBLAS's kernels. It explains; it does not decide.
- **My prediction (estimate, made before any data): supported, with moderate confidence.**

  | Ratio | gemm1, 4 experts (decides) | gemm1, 32 experts |
  |---|---|---|
  | B / B-copy (control) | 1.0× | 1.0× |
  | B / A | 1.2–1.35× | 1.2–1.35× |
  | C / best D | 1.10–1.2× | 1.2–1.3× |
  | B / C | 1.0–1.05× | 1.0–1.05× |
  | B / E | about 1.18× (217 vs 251 GB/s in the H2c session) | about 1.15× |

  - **Main risk:** rule 2, because of the 20-block tail.
- **What each result leads to** (each would be its own plan and commit).
  - Supported: shrink the kernel's shared memory so more blocks fit per SM.
  - Refuted by rule 2, with D helping at 32 experts: balance the work over the SMs first.
  - Refuted by rule 3: rework the inner loop.
  - Refuted by rule 1: the kernel is near what this T4 can read. Stop, and write up why V1 cannot
    win at small T.

- **Verdict: refuted** (weight-read session 1, two runs, 2026-12-21 / 22; approved 2026-12-22). Rule 2
  fails in both runs: letting more blocks fit per SM makes the deciding row 1.04× faster, and the
  rule needed 1.10×. Rules 1 and 3 hold.
  - **Run.** Colab T4 (sm_75, 40 SMs), CUDA 13.0, sha `af07fe7`. The benchmark and the profiler
    commands ran twice. The pre-registration did not plan a repeat; run 1 is taken as the
    deciding one, and run 2 gives the same answer on every rule.
  - **Validity.** B and B-copy differ by 0.7% / 0.8% (limit 5%). Blocks per SM were 1 / 1 / 2 / 4, as
    designed. A is faster than E in every row, so A stands as the ceiling.
  - **Correctness gate.** The benchmark times a shape only after its own checks on that shape pass
    (exact weight sums, B-copy bitwise equal to B, B vs E ≤ 1e-5), and both runs timed all four
    cases. The printed output has **not been received**: the `--check` count, memcheck and
    racecheck results, clocks and ECC mode are still to be added.
  - **The rules, on gemm1 with 4 experts:**

    | Rule | Needed | Run 1 | Run 2 | Result |
    |---|---|---|---|---|
    | 1. B / A | ≥ 1.10× | 1.18× | 1.20× | met |
    | 2. C / best D (D2) | ≥ 1.10×, beyond the spread | 1.04× | 1.04× | **failed** |
    | 3. B / C | < 1.10× | 1.06× | 1.07× | met |

    In rule 2 the gain is real but small: 0.042 / 0.045 ms, against a spread of 0.012 / 0.004 ms.
  - **Why it failed (profiler).** On gemm1 with one block per SM, C already uses 90% of peak DRAM
    bandwidth. D2 and D4 reach 93% and A 98%. The memory was nearly full already, so more reads in
    flight had little left to win.
  - **Against the prediction.** I predicted supported; that was **wrong**.
    - C / D, predicted 1.10–1.2× (4 experts) and 1.2–1.3× (32): **wrong**, 1.04× and 1.06×.
    - The 20-block tail I flagged as the main risk is **not** the reason: with 32 experts the tail is
      negligible and D still gains only 1.06×.
    - B / A, predicted 1.2–1.35×: slightly lower, 1.18 / 1.20× (4 experts) and 1.12 / 1.14× (32).
    - B / C, predicted 1.0–1.05×: slightly higher with 4 experts (1.06 / 1.07×), about as
      predicted with 32 (1.04 / 1.05×).
    - B / E, predicted about 1.18× and 1.15×: lower, 1.12 / 1.13× and 1.06 / 1.07×.
  - **What is not explained.** Of the 0.18 ms between B and A (run 1), 37% is math (B − C), 24% is
    blocks per SM (C − D2), and 39% is left over (D2 − A). Uneven work across SMs is the likely main
    part of the 39%: D2's average SM is busy 89% as long as its busiest one, A's 98%. That was not
    tested on its own.
  - **What follows.** D2 and D4 also help with 32 experts, so the pre-registered next step is to
    balance the work over the SMs (D-MoE-31).

## H2f: narrower blocks speed up V1 at T = 1 by keeping the SMs busy

Pre-registered 2026-12-22, at the balancing checkpoint (D-MoE-32), before the change has run on a
GPU. It compares V1 with its own earlier version, not with V0.

- **Claim.** Cutting the streaming kernel's work into 64-column blocks instead of 128 at T ≤ 4 makes
  V1's two expert GEMMs at least 1.05× faster at T = 1, and makes the layer slower nowhere at T ≤ 4.
- **Why it could hold.**
  - From the code: with 4 experts, gemm2 has 92 working blocks for 40 SMs, one block per SM. That is
    two full rounds and a third in which only 12 SMs have work.
  - From the H2e session: on gemm2 the average SM is busy 81% as long as the busiest one.
  - A small scheduling model explains the timings. It has two numbers, both fitted on gemm1: what all
    SMs can read together, and what one SM can read alone. It then predicts gemm2's times within
    about 2% (4 and 32 experts, both runs).
- **Experiment.** Two measurements, 200 iterations each, CUDA-event p50 / p95, L2 scrubbed. Run only
  after `moe_cuda_test` and `bench_weight_read --check` pass on the T4.
  - `bench_weight_read`: B (128 columns) against the new kernel N (64 columns), shuffled order.
  - `bench_moe_cuda --variants V1-wide,V1 --T 1,4,16 --stages`: the whole layer, old width against
    new.
- **Decision rule (approved 2026-12-22).** H2f is **supported** if both hold, and **refuted**
  otherwise:
  1. `bench_weight_read`, 4 experts: p50(B) / p50(N) ≥ 1.05× on the sum of gemm1 and gemm2, and the
     difference is larger than the two rows' spreads added together (spread = the larger p95 − p50 of
     B and N).
  2. `bench_moe_cuda`, T = 1 and 4, all three routings: V1 is slower than V1-wide by more than that
     row's spread in none of the six rows.
- **Why the layer does not decide the gain.** At T = 1 the layer's spread was 0.09–1.0 ms in the last
  sessions, larger than the gain expected here. So rule 2 would also miss a slowdown smaller than
  that at T = 1; rule 1 covers that case.
- **Details fixed after approval, before any data.**
  - The run is **inconclusive**, not a verdict, if B and B-copy differ by more than 5% on gemm1 with
    4 experts.
  - If a measurement is run more than once, the first complete run decides.
  - B and V1-wide also have the other half of the change, fewer launches for unused experts
    (D-MoE-32). So the ratio measures the narrower blocks alone. B-copy is the old kernel unchanged,
    and the write-up will compare with it too.
- **Reported, not deciding.** V0 against V1; T = 16, where V1 and V1-wide run identical code, so any
  difference is noise; N with 32 experts, where V1 would not use it; and the profiler's SM balance.
- **My prediction (estimate, made before any data): supported, with moderate confidence.** The ranges
  assume each block has a fixed cost of 0–5 µs, which has not been measured.

  | Quantity | Predicted |
  |---|---|
  | B / N, 4 experts, gemm1 + gemm2 (decides) | 1.06–1.10× |
  | B / N, 4 experts, gemm1 | 1.03–1.07× |
  | B / N, 4 experts, gemm2 | 1.12–1.17× |
  | B / N, 32 experts | 0.97–1.02× |
  | N against cuBLAS (E / N), 4 experts, sum | 0.96–1.01× |
  | V1-wide / V1, T = 1 | 1.05–1.09× |
  | V1-wide / V1, T = 4: uniform / zipf / same4 | 0.99–1.03× / 1.00–1.04× / 1.03–1.08× |
  | V0 / V1, T = 1 (0.90× in the H2c session) | 0.94–0.98× |
  | SM balance on gemm2, average / busiest | about 90% (was 81%) |

  - **Not predicted:** V1 beating V0 at T = 1.
  - **Main risk, rule 1:** a fixed cost per block above about 5 µs.
  - **Main risk, rule 2:** uniform T = 4. With 14 experts in use the SMs are already busy, and the
    model's range includes a small slowdown.
- **What each result leads to** (each would be its own plan and commit).
  - Supported: V1 keeps 64 columns at T ≤ 4.
  - Refuted by rule 2 only: limit 64 columns to T = 1.
  - Refuted by rule 1: go back to 128 columns.

- **Verdict: refuted** (H2f session 1, one run, 2026-12-22; approved 2026-12-22). Both rules fail. The SMs
  are better balanced, as intended, but the narrower blocks cost more, which uses up most of the gain.
  - **Run.** Colab T4 (sm_75, 40 SMs), CUDA 13.0, ECC on, sha `90ed9f7`.
  - **Validity.** B and B-copy differ by 0.01% on gemm1 with 4 experts (limit 5%).
  - **Correctness gate.** 375 / 375 and 32 / 32 checks pass. All five sanitizer runs report 0 errors.
  - **The rules:**

    | Rule | Needed | Measured | Result |
    |---|---|---|---|
    | 1. B / N, 4 experts, gemm1 + gemm2 | ≥ 1.05×, beyond both spreads added | 1.037× (0.069 ms, spreads 0.017 ms) | **failed** |
    | 2. Layer rows at T ≤ 4 where V1 is slower than V1-wide beyond the spread | 0 of 6 | 1 of 6: uniform T = 4, +0.130 ms (spread 0.050 ms) | **failed** |

    The rule 1 gain is real but too small. Against the old kernel (B-copy) it is 1.036×.
  - **Why it failed (profiler).** The average SM is now busy 91% as long as the busiest one on gemm2 (was
    81%) and 98% on gemm1 (was 91%). But 64-column blocks read 1.08× as many DRAM bytes on gemm1 and
    1.05× on gemm2 for the same weights. gemm2 with 4 experts was the most uneven, so it still gains
    1.10×; gemm1 breaks even. With more experts in use the SMs were already busy, and only the
    extra cost is left.
  - **Against the prediction.** I predicted supported; that was **wrong**. Two ranges held.

    | Quantity | Predicted | Measured | |
    |---|---|---|---|
    | B / N, 4 experts, gemm1 + gemm2 | 1.06–1.10× | 1.037× | too optimistic |
    | B / N, 4 experts, gemm1 | 1.03–1.07× | 1.001× | too optimistic |
    | B / N, 4 experts, gemm2 | 1.12–1.17× | 1.104× | slightly too optimistic |
    | B / N, 32 experts | 0.97–1.02× | 0.966× (gemm1 0.953×, gemm2 0.991×) | slightly too optimistic |
    | E / N, 4 experts, sum | 0.96–1.01× | 0.929× | too optimistic |
    | V1-wide / V1, T = 1 | 1.05–1.09× | 1.035–1.036× | too optimistic |
    | V1-wide / V1, T = 4: uniform | 0.99–1.03× | 0.980× | slightly too optimistic |
    | V1-wide / V1, T = 4: zipf | 1.00–1.04× | 0.995× | slightly too optimistic |
    | V1-wide / V1, T = 4: same4 | 1.03–1.08× | 1.036× | held |
    | V0 / V1, T = 1 | 0.94–0.98× | 0.935–0.936× | slightly too optimistic |
    | SM balance on gemm2 | about 90% | 91% | held |

    Both risks I flagged showed up: uniform T = 4, and an extra cost per block of about the size I
    named, though it may not be a fixed one (next point).
  - **What is not explained.** This uses the scheduling model, refitted to this session's B on gemm1. It was
    done after seeing the data, so it is an explanation, not a test. A fixed cost of about 7 µs per
    64-column block matches N in all four cases within 1.5%. So does reading 1.05× the data. The
    profiler's own factors (1.08× and 1.05×), with nothing fitted to N, come within 3.5%. So the
    timings cannot separate a fixed cost from the extra reads. Why narrower blocks read more from
    DRAM was not tested.
  - **What follows.** Rule 1 failed, so the pre-registered next step is to go back to 128 columns
    (D-MoE-33).

## H3–H5

These are pre-registered at their own variant checkpoints, before the variants they test exist.
