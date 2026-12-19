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

## H3–H5

These are pre-registered at their own variant checkpoints, before the variants they test exist.
