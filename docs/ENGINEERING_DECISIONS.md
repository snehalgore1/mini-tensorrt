# Engineering decisions log: MoE track

Each entry records the problem, the options considered, the choice, its cost, and how it is
verified.
- Architectural decisions for the base runtime stay in [DESIGN.md](DESIGN.md).
- The MoE semantics are in [moe/SEMANTICS.md](moe/SEMANTICS.md).
- The CPU op design is in [moe/CPU_DESIGN.md](moe/CPU_DESIGN.md).

Numbers quoted here are measured unless marked *derived* (computed from a measured time and a
formula).

---

## Milestone 1A: CPU correctness and runtime integration

### D-MoE-1 · The MoE block is six stage ops plus reused MatMul/Add, not one monolithic op
- **Problem.** The runtime needs a graph form for a layer whose per-expert row counts depend
  on the data.
- **Options.**
  - (A) One `MoE` op.
  - (B) Stage ops.
  - (C) Per-expert `MatMul` nodes.
- **Choice: B.**
  - Graph: `RMSNorm`, `MatMul`+`Add` (router), `MoETopK`, `MoEDispatch`,
    `MoEGroupedMatMul` ×2, `SwiGLUInterleaved`, `MoECombine`, `Add` (residual).
  - Each stage has its own golden test.
  - The profiler gives per-stage time, which H5/Amdahl needs.
  - The stages map 1:1 onto the GPU kernels in 1B.
- **Why not C.** Per-expert nodes are impossible under static shapes. How many rows an
  expert gets is known only at run time, so exactly one op has to read `offsets` and loop.
- **Cost.** Ten nodes instead of one, plus the `h` and `a` intermediates (sized below).
- **Verified by:** `tests/moe_test.cpp`, which runs 7 tests per golden case × 5 cases.

### D-MoE-2 · SwiGLU stays unfused in the baseline
- **Choice.** Fusing SwiGLU into GEMM1's epilogue would remove `h[T·k, 2I]`, the largest
  intermediate. That is a separate, measured optimization commit.
- **Cost.** Extra memory traffic for `h`. The planner frees `h` after SwiGLU.

### D-MoE-3 · Expert and router weights are transposed once, at export
- **Problem.** The checkpoint stores weights `[out, in]`. The tuned `cpu::gemm_auto` wants a
  row-major `B[K = in, N = out]`.
- **Options.**
  - (A) Store `w1t[E,H,2I]`, `w2t[E,I,H]`, `gate_wT[H,E]`.
  - (B) Write a transposed-B GEMM.
- **Choice: A.** The tuned, threaded GEMM is reused unchanged, at zero runtime cost.
- **Cost.** The on-disk layout differs from the checkpoint. `python/moe_cases.py` asserts
  the transpose is exact.
- **Why the SwiGLU interleave survives.** Column `j` of `h` is still row `j` of the original
  `W1[e]`.

### D-MoE-4 · Dispatch layout: contiguous rows sorted by expert
- **Buffers.** `t_sorted[T·k,H]` + `offsets[E+1]` + `src[T·k]` + `inv[T·k]`, all `int32`
  for the index tensors.
- **Rejected options.**
  - Capacity buffers `[E,C,H]`: these drop tokens or waste E·T·H memory, which changes
    GPT-OSS semantics.
  - Gather-inside-the-GEMM: needs a new kernel. It is kept as a 1B candidate.
- **Invariants.** `offsets` is non-decreasing, `offsets[E] = T·k`, `src` is a permutation,
  `inv[src[j]] = j`, the order inside each expert is stable, and every token appears exactly
  k times.
- **Verified by:**
  - Every golden case.
  - 500 random routings in C++ (`MoE.DispatchInvariantsRandomRoutings`).
  - 41,888 routings in `python/verify_counting_sort.py`: 39,588 exhaustive plus 2,000
    random, plus 300 compared against `moe_ref.dispatch`.

### D-MoE-5 · The counting sort uses `offsets` as its own cursor, so it needs no scratch
- **Problem.** `run()` may not allocate, but a counting sort normally needs `cursor[E]`.
- **Algorithm.**
  1. Histogram into `off[e+1]`.
  2. Prefix sum.
  3. Scatter with ascending `a`. Afterwards `off[e]` is the **end** of segment e.
  4. Shift right by one, **downward**, so each slot is read before it is overwritten.
- **Why nothing is overwritten.** During step 3, `off[e]` only moves through
  `[start_e, end_e)`. Those intervals are disjoint and together cover `[0, T·k)`. So each
  slot is written exactly once. The Python checker instruments the write count of every
  slot.
- **Empty experts.** `start_e = end_e`, so the cursor never moves. After the shift,
  `off[e] = off[e+1]`.
- **Cost.** O(T·k + E) with no comparisons. The row gather is fused into the scatter loop.

### D-MoE-6 · Top-k is one pass with strict `>` insertion
- **Choice.** k ≤ 8 candidates live in a stack array. A logit is inserted only where it is
  strictly greater than an entry.
- **Why it implements the tie rule.** Experts are visited in ascending order, so equal
  logits keep the lower index first.
- **Cost.** O(E·k) per token, with no sort and no allocation.
- **Verified by:** `MoE.TopKTiesPreferLowerIndex`, which covers a three-way tie and an
  all-equal row.

### D-MoE-7 · Combine gathers through `inv`; the residual is a separate `Add`
- **Why.** Each output row has a single writer, summing in a fixed slot order. There are no
  atomics, and runs are bitwise reproducible.
- **Later option.** Folding `+x` into `MoECombine` saves one [T,H] pass. That would be a
  measured change.

### D-MoE-8 · The naive baseline is a benchmark function, not a registered op
- **What it is.** `benchmarks/bench_moe.cpp` loops over (token, slot) and calls the **same**
  `gemm_auto` with M = 1.
- **What the ablation measures.** Grouped vs naive changes exactly one variable: batching an
  expert's rows into one GEMM.
- **Why not an op.** Registering it as an op would break the rule "narrow beats broad".

### D-MoE-9 · Experts run serially; parallelism lives inside `gemm_auto`
- **Known weakness.** Small T gives a few rows per expert. That is below `gemm_auto`'s
  threading threshold (M ≥ 32), and an M = 1 call still packs the whole weight panel.
- **Measured consequence.** See D-MoE-14.

### D-MoE-10 · Tolerance: combined abs + rel, reported separately, near-zero handled
- **Rule.** `|got − ref| ≤ atol + rtol·mag`, with the repo standard
  `rtol = 1e-5, atol = 1e-6`.
- **Reported separately:**
  - max abs error
  - max rel error, only over `|ref| ≥ atol/rtol = 0.1`
  - how many elements are near zero
  - the fraction of the tolerance used
- **Per-stage checks** use `mag = |ref|`.
- **Whole-layer checks** use `mag` = the summed term magnitude
  `|x| + Σ_s w·(|a|·|W2| + |b2|)`.
  - **Why.** FP32 summation error grows with Σ|term|, not with |result|.
  - **Measured.** In the clamp golden case, element 237 is 6.07 but its terms sum to 585 in
    magnitude. The error of 8.2e-4 is 1.4e-6 of that, about 12 FP32 ulps. A `|ref|`-relative
    gate calls that an 8.2× violation; the term-magnitude gate uses 11.7% of its budget.
  - The same effect appears at real 20B dims in the Python oracle: 2.17× vs 1.4%.
- **Does this hide bugs?** A wrong expert or a wrong column produces errors on the order of
  `mag`, about 10⁵× the tolerance.
- **Where.** `tests/support/golden.h` (`close_stats`) and `python/check_official_moe.py`
  (`close_stats`, `term_scale`).

### D-MoE-11 · GEMM scratch for every worker thread is created when the pool is created
- **Audit of `backends/cpu/gemm.cpp`.**
  - Inputs are row-major and contiguous, with leading dimensions K (A) and N (B and C).
    There are no stride parameters, which is why each expert segment must be contiguous.
  - No alignment is required. NEON `vld1q_f32` is unaligned-safe on arm64. Loads come from
    the packed panels, and all edges are zero-padded.
  - C is **overwritten**: it is zeroed, then accumulated.
  - Threading splits **output rows** across the pool, `parallel_for(M)`, and `gemm_auto`
    threads only when M ≥ 32 and 2MNK ≥ 2²¹.
  - Scratch is `static thread_local` grow-only `packA` and `packB`. They are sized by the
    cache-block constants (MC×KC and KC×NC), not by M, N or K, so each thread allocates them
    once, on its first GEMM.
- **The gap this exposed.** Workers claim ranges dynamically. Which workers have touched
  their scratch therefore depends on scheduling and on the largest M seen so far. In MoE,
  segment sizes change with the routing between runs, so a cold worker could allocate
  inside a later `run()`. The `ranges_` vector also grew lazily, up to the thread count.
- **Reproduced.** `alloc_invariant_test gemm-first-touch` runs one M = 1 GEMM, then an
  M = 256 threaded GEMM: **17 heap allocations**. That is 7 cold workers × 2 panels, plus 3
  growth steps of `ranges_`.
- **Fix.**
  - `ThreadPool` reserves `ranges_` to its thread count in the constructor. `parallel_for`
    never makes more ranges than threads.
  - `gemm_auto`'s shared pool is created by `shared_warm_pool()`. It runs one tiny GEMM on
    the calling thread, then `size()` ranges that each wait at a barrier until all of them
    are claimed. That forces one range onto each distinct worker, and each worker runs a
    tiny GEMM.
- **Result.** **0 allocations**, measured 3 times out of 3. The MoE check, warm-up on
  1-row segments then measurement on 8-row segments, allows 3 allocations; all 3 are for
  the returned outputs, the same as the dense graph.
- **Cost.** About 1.25 MB of scratch per thread is created up front, on the first GEMM call,
  instead of lazily. It is the same memory, just allocated earlier.

### D-MoE-12 · The arena hands out typed views (the int32 index intermediates)
- **Bug found by the Debug build.** `Arena::view_at` returned views typed as the f32 buffer
  and asserted "FP32 only". MoE's `idx`, `src`, `inv` and `offsets` are the first non-f32
  **intermediates**.
  - In Release they were silently tagged `kF32`. They worked only because both types are 4
    bytes.
  - In Debug, every planned MoE run aborted.
- **Fix.** `Tensor::view_bytes(dtype, shape, byte_offset)` returns an explicit, non-allocating
  view that reinterprets bytes. `Arena::view_at` uses it and asserts the view is in bounds.
  The planner already aligns every tensor to 16 bytes.
- **Verified by:** `Arena.TypedViewsCarryTheirDtype`. The MoE kernels now Debug-assert `kI32`
  on every index tensor.

### D-MoE-13 · RMSNorm accumulates the sum of squares in double
- **Why.** Over H = 2880 terms, a running fp32 sum adds about sqrt(H)·eps32 of relative error
  to every output. A double accumulator costs H multiply-adds per token, which is
  negligible. The rest of the formula follows the official operation order,
  `(x·inv)·scale`.

### D-MoE-14 · Measured: what limits the CPU MoE layer (from `bench_moe`, RESULTS.md MoE section)
- **The expert GEMMs are the layer.** `MoEGroupedMatMul` is ≥ 96% of the time at every T.
- **Time follows experts touched (U), not tokens.**
  - Uniform routing: T = 16 → 64 is 4× more tokens and FLOPs, but the time goes from
    701 → 752 ms, with U going from 30 → 32.
  - Same4 routing at T = 64 (U = 4) takes 142 ms, against 752 ms for uniform (U = 32).
  - This is the CPU preview of H3 (weight-bound at small T) and H4 (skew changes the cost).
- **Small-M GEMMs are far below memory bandwidth.**
  - At T = 1 the derived weight stream is 5.6 GB/s (4 experts, 71 ms). The M1 Pro's memory
    bandwidth spec is about 200 GB/s.
  - **Likely cause, read from the code and not yet profiled:** `gemm_auto` with M = 1 takes
    the single-threaded packed NEON path (M < 32). It packs every weight panel and runs 8-row
    micro-tiles for one real row.
  - **Candidate fix:** a small-M / GEMV path that streams the weights once, threaded over N,
    or threading across experts (D-MoE-9).
  - This is not implemented. It needs a profile first and lands as its own measured commit.
- **Batching is the whole win of dispatch.**
  - Grouped vs naive is 1.0× at T = 1, where there is nothing to batch.
  - It rises to 18.6× (uniform, about 32 rows per expert) and 79× (same4, 256 rows per
    expert) at T = 256.
  - The two paths are bitwise identical.

---

## Milestone 1B: GPU study (T4: Colab or Kaggle)

### D-MoE-15 · Router logits must be finite (a precondition)
- **Problem.** With a NaN logit, the CPU top-k's strict `>` comparisons all return false, so
  the result depends on where the NaN sits. `torch.topk` instead ranks NaN first.
- **Decision.** Approved at Checkpoint 3. Finite logits are a precondition of the MoE layer.
  - The CPU kernel Debug-asserts `std::isfinite`.
  - GPU behaviour on NaN is documented as unspecified.
- **Rejected.** Inventing a third NaN rule, or defining NaN = −∞ on both sides.

### D-MoE-16 · GPU dispatch: rank by counting, one block per expert
Approved at Checkpoint 3 ([moe/GPU_DISPATCH_DESIGN.md](moe/GPU_DISPATCH_DESIGN.md)).
- **How it works.** Block e computes `offsets[e] = #{a : idx[a] < e}`, then runs a stable ballot
  compaction to fill `src`/`inv`.
- **Properties.** One launch, no atomics, no workspace, no inter-block communication. Each block
  writes a disjoint set of slots.
- **Why the CPU is an exact oracle.** A stable sort has a unique output, so the CPU kernel's
  results can be compared with `==`.
- **Cost.** O(E·Tk), tiny for E = 32.
- **Fallback.** CUB radix sort produces identical output.
- **Verified by:** `python/sim_gpu_dispatch.py` (warp-level simulation, 26,568 routings), and on
  the GPU by `moe_cuda_test`, which checks exactly against the CPU kernel on 48 random routings
  with poisoned outputs.

### D-MoE-17 · Sync audit of the V0 / V0-oracle run path (`MoELayerCuda::enqueue`)
- **V0.** Kernel launches and cuBLAS calls are async on one non-blocking stream. There is
  exactly **one** `cudaMemcpyAsync` D2H (`offsets`, 132 B, into pinned memory) and **one**
  `cudaStreamSynchronize`.
- **V0-oracle.** Kernel launches and cuBLAS calls only. No copy, no sync.
- **Neither path contains:**
  - `cudaMalloc`/`cudaFree`
  - a synchronous `cudaMemcpy`
  - legacy-default-stream work: the stream is created with `cudaStreamNonBlocking`, and cuBLAS
    is bound to it with `cublasSetStream`
  - cuBLAS allocation: it gets a fixed 32 MB `cublasSetWorkspace` at setup
- **Evidence level.** Code audit only so far. nsys may add to it if the platform allows profiling.
  `cudaStreamQuery` is not used as evidence.

### D-MoE-18 · How V0-oracle and forced routing are defined
- **V0-oracle.** It reuses V0's offsets, copied by `prepare_oracle()` **outside** the timed
  region. The kernels and the cuBLAS calls are identical, in the same order.
  - Δ = V0 − V0-oracle is therefore the cost of making the routing host-visible: the D2H copy,
    the sync, and the GPU idling until the host issues the next GEMM.
  - It is a measuring device, not a deployable path. It aborts if used after the routing
    changed.
- **Forced routing.** Synthetic `(idx, w)` from one generator (uniform / Zipf s=1.2 / same4) is
  uploaded once.
  - **The router and top-k still run every iteration**, so their cost stays in the
    measurement.
  - Only dispatch, bias and combine read the forced buffers.
  - Every variant therefore sees identical expert segments.
- **Checked by:** `moe_cuda_test` asserts that forced routing equal to the golden routing
  reproduces the golden output.

### D-MoE-19 · CUDA code is type-checked locally and built/run only on the GPU machine
- **Constraint.** There is no `nvcc` on the development Mac.
- **Tool.** `tools/cuda_syntax_check/check.sh` runs clang's CUDA frontend (host pass, plus a
  device pass for sm_75) against minimal stub headers.
  - It catches syntax, type, overload and undeclared-name errors.
  - It was checked against two planted errors, both caught.
- **Limits.** It proves nothing about runtime behaviour. Correctness comes from `moe_cuda_test`
  on the T4, and timing from `bench_moe_cuda`, both run from `colab/README.md` ("MoE study") or `kaggle/README.md`.

### D-MoE-20 · Colab is an equivalent T4 platform for the study
- **What changed.** The plan named a Kaggle T4 ×2, using GPU 0 only. Colab gives one T4
  (sm_75) per VM, which is the same GPU model.
- **Why it doesn't change the study.** It uses a single GPU anyway, and every comparison
  (V0 vs V0-oracle, later V1 vs V2) is made **within one session**. A different VM host only
  shifts absolute numbers between sessions, which the plan already handles by comparing
  conclusions, not timings, across sessions.
- **What gets recorded.** Each pasted run records the platform, driver, CUDA version and the
  observed clocks.
- **Colab-specific limits.** Free-tier host RAM is about 12–13 GB, and the benchmark peaks at
  about 6.5 GB on the host. The CPU cross-check is slower (2 x86 cores). Sessions can
  disconnect.

### D-MoE-21 · First T4 test run: a stream-ordering race in the test, and the GEMM-stage gate
- **What happened.** The first real run of `moe_cuda_test` (Colab T4, CUDA 13.0, sha 18f24a9)
  reported 90 passed, 2 failed. Under each compute-sanitizer tool it reported 91 passed,
  1 failed, with 0 sanitizer errors. Neither failure is in a kernel the layer uses.
- **Failure 1: `topk idx == CPU kernel (tie-heavy)`, 512 of 2048 rows bad.**
  - **Cause: a race in the test harness.** `dnew` poisons outputs with `cudaMemset`, and `up`
    uploads with a pageable `cudaMemcpy`. Both are ordered on the legacy default stream, which
    the test's `cudaStreamNonBlocking` stream does not wait for. `cudaMemset` is asynchronous,
    so the poison could land after the kernel wrote its result.
  - **Evidence.** 512 bad rows is exactly one whole output buffer (T = 512). A lane-by-lane
    host emulation of `topk_softmax_k` on the same inputs (same `mt19937` seed) matches the
    CPU kernel on all 2048 rows. The check passed under the sanitizers, which serialize work
    and so remove the race.
  - **Fix.** `up` and `dnew` wait with `cudaDeviceSynchronize()` before returning.
    `MoELayerCuda::set_input` and `set_forced_routing` had the same latent pattern (pageable
    `cudaMemcpy`, then work on the non-blocking stream). They now use `cudaMemcpyAsync` on the
    layer's stream plus one `cudaStreamSynchronize`. Both are setup calls, outside every timed
    region, so the timed path and its sync audit (D-MoE-17) are unchanged.
- **Failure 2: `clamp: gemm2+bias y_sorted`, `tol_used` = 1.104.**
  - **Cause: the gate, not the GEMM.** max abs 1.2e-4 on a stage whose terms are ~585 is FP32
    summation-order noise between cuBLAS and PyTorch. The per-stage checks used `mag = |ref|`,
    which D-MoE-10 already showed misreports exactly this case. The whole-layer clamp check,
    which uses the term-magnitude gate, passes.
  - **Decision.** The two expert GEMM stages (gemm1+bias, gemm2+bias) now use the
    term-magnitude gate: `mag[r,c] = |b[e,c]| + Σ_i |in[r,i]|·|W[e,i,c]|`
    (`expert_gemm_term_magnitude` in `tests/support/moe_tolerance.h`). `rtol` and `atol` are
    unchanged. Every other per-stage check keeps `mag = |ref|`.
  - **Why this does not hide bugs.** A wrong expert or a wrong column gives errors on the order
    of `mag` itself, ~10⁵× the budget, the same argument as D-MoE-10.
- **Effect on timing.** None. The benchmark binary's kernels and timed path are unchanged, and
  its own checks passed at 20B dims (V0 == V0-oracle bitwise, CPU cross-check up to T = 64).
  The timing results still count only after `moe_cuda_test` passes on the T4 with these fixes.
- **Confirmed on the T4** (Colab, `ee4b9c4`): 92 passed, 0 failed. The tie-heavy top-k check
  reports 0 bad rows, and clamp gemm2 uses 0.019 of its budget (was 1.104 under `|ref|`).

### D-MoE-22 · V1: a sync-free grouped GEMM, our own kernel (Checkpoint 4 for V1)
- **Approved 2026-12-18.** The alternative was CUTLASS's grouped GEMM, which also reads problem
  sizes on the device and carries less risk at large T. Our own kernel was chosen for what it
  shows: the tile scheduler, the register blocking and the measured crossover against cuBLAS.
- **Why not cuBLAS.** No cuBLAS entry point runs a grouped GEMM whose sizes exist only on the
  device. `cublasSgemmGroupedBatched` takes m, n, k as host arrays (that needs V0's sync), and
  padding every expert to the worst case for `cublasSgemmStridedBatched` multiplies the work by
  up to E.
- **What V1 changes, and only that.** The two expert GEMMs. Router, top-k, dispatch, gather,
  bias, SwiGLU, combine and residual are V0's kernels, so V1 vs V0 isolates the GEMM. Fusing
  bias or the gather into the GEMM is a later, separately measured change.
- **Kernel (`moe::grouped_gemm`, `backends/cuda/moe.cu`).**
  - One launch per projection. Grid = ⌈N/128⌉ column tiles × (⌈Tk/64⌉ + min(E, Tk)) row-tile
    slots; that is an upper bound on Σ_e ⌈m_e/64⌉, so no host knowledge of the routing is
    needed.
  - Each block copies `offsets` into shared memory and maps its slot to (expert, first row).
    Slots past the real tile count exit at once; empty experts own no slots.
  - Tile 64×128×8, 256 threads, 4×8 outputs per thread (register blocking), float4 global
    loads, A stored transposed and padded in shared memory (conflict-free), shared memory
    double-buffered through a register prefetch.
  - Each output has one writer and a fixed k order, so runs are bitwise repeatable. It is not
    bitwise equal to cuBLAS (different summation order), so it is checked with the
    term-magnitude gate (D-MoE-21).
  - Limits, checked by the launcher: K and N multiples of 4 (float4), E ≤ 128. GPT-OSS dims
    (K, N ∈ {2880, 5760}) and every golden case satisfy them.
- **Sync audit of the V1 path.** Kernel launches only, plus cuBLAS for the router GEMM. No D2H
  copy, no synchronize, no allocation, no legacy-default-stream work. The `routing_visible`
  stage event is still recorded (empty) so stage tables line up across variants.
- **Tests (before any timing).** Grouped GEMM vs a host double-precision reference on random
  segmentations: empty experts, segments crossing tile boundaries, K with a tail (K mod 8 ≠ 0),
  partial column tiles, Tk = 1, E = 128, and the GPT-OSS T = 1 shapes; output poisoned before
  each launch; two runs bitwise equal. On the goldens: the grouped GEMM on each case's golden
  stage inputs, and the whole layer in V1 (out, forced routing, 10 repeated runs bitwise).
- **Hypothesis.** H2 in `docs/moe/HYPOTHESES.md`, pre-registered before any V1 data.

### D-MoE-23 · V1 measured: padded tiles, and three-way interleaving is order-sensitive
- **Result.** H2 refuted (HYPOTHESES.md, RESULTS.md "V1 vs V0"). V1 is 0.37–0.77× V0.
- **Cause 1: the 64-row tile computes padding.** At small per-expert M the kernel does
  64 / m_e times the necessary multiply-adds. It is compute-bound on zeros where cuBLAS is
  weight-read-bound. Evidence: same4 V1 GEMM time is flat (4.5–5.4 ms) while computed rows are
  constant (256) and real rows grow 64×. Derived from stage times, not profiled.
- **Cause 2: the inner loop reaches ~80% of cuBLAS** at large M (2.4 vs 3.0–3.1 TFLOP/s).
- **Measurement finding.** With V0, V0-oracle and V1 interleaved, p50 and the back-to-back
  stage sums disagree by up to 31% at T = 16–1024 (V0 faster interleaved, V1 slower), and
  V0-oracle comes out slower than V0. The two-variant H1 run agreed within 2%. The cause is
  not established; the likeliest candidates are clock or power-state carry-over between
  variants of very different length on the power-capped T4. Consequences:
  - The H2 verdict is reported under both methods; it holds under both.
  - This run is not used for H1.
  - **Proposed for later comparisons:** interleave exactly two variants per run (V0 vs the
    candidate), and keep reporting the back-to-back stage sums as a cross-check. That needs a
    `--variants` option in `bench_moe_cuda`; not implemented yet.
- **Next step (proposed, not started).** A small-M path for V1: for experts with few rows, a
  kernel that streams each weight column slab once and applies it to all of the expert's rows,
  instead of a 64-row tile. It must keep V1's properties (offsets read on the device, no sync,
  bitwise repeatable) and gets its own hypothesis before it runs.

### D-MoE-24 · V1 small-M path: weight streaming for experts with few rows (approved 2026-12-19)
- **Why.** H2 showed the 64-row tile computes padding at small per-expert M (D-MoE-23).
- **What changes.** V1's expert GEMM becomes two launches on the layer stream, still with no
  host sync:
  - `moe::small_m_gemm`: one block per (expert, 128-column slab). Blocks whose expert has 0 or
    more than `kSmallM` = 32 rows exit at once. Each warp reads its own 32-row eighth of
    every 256-wide K tile; each lane reads 4 columns of W as one float4 and keeps 8 rows × 4
    columns of accumulators, so each weight is read once per 8 rows (at most 4 passes). A rows
    are staged in shared memory per K tile. The 8 warps' partial sums are added in shared
    memory in a fixed order, so results are bitwise repeatable.
  - `moe::grouped_gemm` (the H2 tiled kernel) with a skip threshold: experts with ≤ 32 rows own
    no tiles. Its grid bound is unchanged.
  - Each block decides from `offsets` on the device which kernel serves its expert.
- **The threshold (32) is an estimate.** At m = 16 the tiled kernel does 4× the necessary
  multiply-adds, while the streaming kernel stays weight-read-bound; the modelled crossover is
  24–32 rows. Sweeping it is a later, separately measured commit.
- **Ablation variant.** `V1-tiled` keeps the H2 kernel for every expert, so
  `--variants V1-tiled,V1` isolates the small-M path.
- **Benchmark.** `bench_moe_cuda --variants` interleaves exactly the named variants (D-MoE-23).
  The default is `V0,V0-oracle`, the H1 protocol, so H1's second session runs with the same
  command as its first.
- **Tests.** Threshold edges (m = 1, 8, 9, 32, 33), small and large experts in one call, K
  tails, partial column slabs, GPT-OSS shapes; output poisoned before each launch; two runs
  bitwise equal; both V1 variants on the goldens and as whole layers.
- **Hypothesis.** H2b in `docs/moe/HYPOTHESES.md`, pre-registered before any data.

### D-MoE-25 · Small-M path measured: padding fixed, weight-read speed and the threshold are not
- **Result.** H2b refuted (HYPOTHESES.md, RESULTS.md "V1 with the small-M path vs V0"). V1 is
  0.48–0.94× V0 at T ≤ 16 and slower at every T. Tests 177/177; all three sanitizers clean.
- **What the small-M path fixed.** The padded-tile cost of D-MoE-23: V1 is 1.8–2.0× faster than
  V1-tiled in 8 of the 9 rows at T ≤ 16 (attribution run, `--variants V1-tiled,V1`). The ninth,
  same4 T = 16, ties at 0.98×: 16 rows per expert need two passes over the weights.
- **Remaining cause 1: weight-read speed.** At T = 1 the streaming kernel reads at ≈ 217 GB/s on
  gemm1 against cuBLAS's ≈ 250 GB/s (derived, bytes ÷ stage time). Because the sync V1 removes
  is worth ~0.01 ms of GPU time, a sync-free layer cannot win at small T unless its GEMM is at
  least as fast as cuBLAS's. This is the decisive constraint on V1, and the claim an interview
  answer should lead with.
- **Remaining cause 2: the threshold of 32 is too high.** The kernel keeps 8 rows of
  accumulators and rereads the weights for every 8 rows. Experts with 16 rows already tie the
  tiled kernel; at ~32 rows per expert on average (uniform, T = 256) it is 0.67× of it. Measured cutoff for this kernel: about 8–16 rows.
- **Measurement finding.** Interleaving exactly two variants (the D-MoE-23 fix) still leaves an
  order effect at T = 64–1024 when the two variants differ in length: V0's p50 is 6–20% below
  its back-to-back stage sum and V1's 4–11% above. At T ≤ 16 and T = 4096 the two methods agree
  within about 3%. The cause is not established. Consequence: claims at T = 64–1024 are reported
  under both methods, and the H2b verdict rests on T ≤ 16 only.
- **Next steps (proposed, not started; each would be its own measured commit and hypothesis).**
  - Threshold 32 → 8, measured with `--variants V1-tiled,V1` and `V0,V1`.
  - Raise the streaming kernel's read rate at T ≤ 4: more independent loads in flight per thread,
    and better SM balance (gemm2 at T = 1 has 92 working blocks on 40 SMs, 2.3 waves). A
    profiler run (Nsight Compute: achieved DRAM bandwidth, stall reasons) should come before
    either change, per the profile-before-optimizing rule.

### D-MoE-26 · Small-M threshold 32 → 8, with V1-sm32 kept as the ablation (approved 2026-12-19)
- **Why.** D-MoE-25 measured that the streaming kernel rereads the weights for every 8 rows:
  16 rows per expert tie the tiled kernel, ~32 lose to it (0.67×). 8 rows is one pass.
- **What changes.**
  - `small_m_gemm_k` takes its threshold as an argument; `moe::grouped_gemm_hybrid` takes
    `small_m_max` (default `kSmallMDefault` = 8, allowed 1–32, aborts otherwise) and passes the
    same value to the tiled kernel's `skip_m`, so every expert is still served exactly once.
  - `V1` uses 8. New ablation variant `V1-sm32` uses 32, the V1 that H2b measured, so the change
    is measured against the old behaviour in one session (`--variants V1-sm32,V1`).
  - Nothing else in either kernel changes.
- **Tests.** Every grouped case now runs three kernels: tiled, hybrid at 8 and hybrid at 32. The
  threshold-edge case (m = 1, 8, 9, 32, 33) covers both thresholds. New case: GPT-OSS dims with
  8 rows (small-M) next to 9 rows (tiled). Whole-layer checks for V1-sm32 (golden output,
  bitwise repeat). Local checks: the clang CUDA type-check is clean; the host emulator of the
  hybrid passes its named and 300 random cases at thresholds 8, 32 and 1 (each row written
  exactly once, no out-of-bounds access).
- **Hypothesis.** H2c in `docs/moe/HYPOTHESES.md`, pre-registered before any data.
- **Not in this change.** The weight-read speed of the streaming kernel at T ≤ 4 (D-MoE-25), which
  needs a profile first.

### D-MoE-27 · Threshold 8 measured: too low; 9–16 rows belong on the streaming kernel
- **Result.** H2c refuted (HYPOTHESES.md, RESULTS.md "small-M threshold 8 vs 32"). Against
  threshold 32, threshold 8 is 1.51× faster at uniform T = 256 (1.32× back-to-back), but slower
  beyond the spread at zipf T = 16 (0.94×) and uniform T = 64 (0.97×). Tests 213/213; all three
  sanitizers clean.
- **Correction to H2c's caveat.** It said any cutoff from 8 to 16 should perform about the same.
  That is wrong: moving experts with 9–12 rows to the tiled kernel made uniform T = 64 slower.
- **Measurement finding.** The order effect also appears between two V1 variants when their times
  differ: up to 8% between p50 and the stage sum at T = 16–256. Both methods stay in the tables.
- **State of the code.** The default stays 8 (`kSmallMDefault`) until 16 is measured. No timing
  claim is made for 16.
- **Next step (proposed, not started).** Threshold 16 as H2d. It needs comparisons against both 8
  and 32, one pair per run. V1 is still slower than V0 in every row, so this tunes V1; it does not
  close the weight-read gap of D-MoE-25.

### D-MoE-28 · Small-M threshold 8 → 16, with V1-sm8 kept as an ablation (approved 2026-12-21)
- **Why.** H2c measured 8 as too low and 32 as too high (D-MoE-27). 16 rows is two passes of the
  streaming kernel.
- **What changes.** `kSmallMDefault` = 16, so `V1` uses 16. New ablation variant `V1-sm8`;
  `V1-sm32` stays. No change to either kernel's logic.
- **Tests.** Every grouped case runs four ways: tiled, and the hybrid at 16, 8 and 32. The
  threshold-edge case adds 16 and 17 rows, and a new GPT-OSS-size case puts 16 rows next to 17.
  Whole-layer checks added for V1-sm8. Local checks: the clang CUDA type-check is clean; the host
  emulator passes its named cases (with the 16 / 17 edges) and 300 random ones at thresholds 8,
  16 and 32.
- **Hypothesis.** H2d in `docs/moe/HYPOTHESES.md`, pre-registered before any data. It is the last
  threshold test; profiling the streaming kernel's weight reads comes next.

### D-MoE-29 · Threshold 16 measured: it stays the default, and threshold tuning ends (approved 2026-12-21)
- **Result.** H2d refuted by one row (HYPOTHESES.md, RESULTS.md "small-M threshold 16 vs 8 and
  32"). 16 keeps the uniform T = 256 gain over 32 (1.42×) and removes both slowdowns of 8 (zipf
  T = 16 1.07×, uniform T = 64 1.04×), but is 0.97× against 8 at zipf T = 64. Tests 253/253; all
  three sanitizers clean.
- **Decision.** `kSmallMDefault` stays 16. Beyond the spread it is slower than 32 in no row; against
  8 it is faster in two rows (4–7%) and slower in one (3%).
- **Why ship a refuted hypothesis's setting.** H2d claimed a gain with no slowdown anywhere, which
  is stricter than "the best of the three values tested". The first is false, the second is what
  the data shows.
- **Why not try 12.** H2d was declared the last threshold test before its data existed. 8 and 16
  differ by only 3–7%, about the size of the unexplained order effect: the failing row is 0.97×
  interleaved and 1.01× back-to-back.
- **Measurement finding.** V1's own p50 moved up to 11% between the session's two runs, with the
  same code. Only ratios within one interleaved run are used.
- **Next step (proposed, not started).** Profile the streaming kernel's weight reads. That is the
  gap to V0 at small T (D-MoE-25), and no threshold changes it.

### D-MoE-30 · Weight-read diagnosis before touching the streaming kernel (approved 2026-12-21)
- **Why.** At small T, V1 loses to V0 on weight-read speed (D-MoE-25), and threshold tuning is over
  (D-MoE-29). The profile-before-optimizing rule asks for a cause before a kernel change.
- **What is added.** `backends/cuda/bench_weight_read.cu`, a measurement tool. V1, V0 and
  `moe.cu` are unchanged. It times V1's path, cuBLAS, a read-only ceiling, and copies of V1's kernel
  that change one thing at a time: the math, or how many blocks fit on an SM.
- **Why a timing benchmark and not only a profiler.** Nsight Compute needs permission to read
  hardware counters, and we could not confirm that Colab grants it. The benchmark decides H2e; the
  profiler explains it if it runs.
- **Profiler clocks.** `ncu` locks the GPU to its base clocks by default. The commands use
  `--clock-control none`, so its numbers are taken at the same clocks as every other benchmark here.
- **B-copy is a control.** V1's kernel is private to `moe.cu`, so the variants start from a copy. The
  copy must match V1 bitwise, and within 5% in time, or the run is inconclusive.
- **Order.** Seven kernels per iteration breaks the two-variants rule of D-MoE-23. Each iteration
  shuffles the order instead, so no kernel always follows the same one, and `--b2b` times each
  kernel alone as a cross-check.
- **Checks.** The read-only kernels return integer sums of the weight bits that must equal the
  host's, so a skipped or repeated weight fails the run before any timing.
  Local: the clang CUDA type-check is clean. The same source, with only the launch syntax
  rewritten, also runs under a 256-thread host emulator: 24/24 checks pass, no shared-memory
  overrun, and four seeded bugs (skipped weight, double-counted weight, dropped read, short A
  staging) are all caught. Not run on a GPU yet.
- **Hypothesis.** H2e in `docs/moe/HYPOTHESES.md`, pre-registered before any data.

### D-MoE-31 · Weight-read diagnosis: keep the kernel's shared memory, balance the work next (approved 2026-12-22)
- **Result.** H2e refuted (HYPOTHESES.md, RESULTS.md "weight-read diagnosis"). Fitting more blocks per
  SM speeds up the deciding row by 1.04×, against the 1.10× the rule needed, in both runs. With one
  block per SM the read-only kernel already uses 90% of peak DRAM bandwidth.
- **Decision.** Do not shrink the streaming kernel's shared memory as the next change. V1 is unchanged.
- **It would also be capped.** V1's kernel uses 90 registers per thread, which limits it to 2 blocks per
  SM even with no shared memory. D4's 4 blocks are only possible because it does no math.
- **Next step (proposed, not started).** Balance the work across SMs, as pre-registered for this
  result. The clearest target is gemm2 at T = 1, where the average SM is busy 81% as long as the
  busiest one.
- **What to expect from it (estimate, not a measurement).** If every SM took the average time, V1's
  two GEMMs would drop from 1.86 to about 1.62 ms, against 1.70 for cuBLAS. V1's whole layer at
  T = 1 was 2.00 ms and V0's 1.80 in the H2c session, so the best case there is roughly a tie.
- **Why the ceiling matters.** At T = 1 the fastest read takes 1.50 ms and cuBLAS 1.70, so no kernel can
  win by much more than 1.14× on these GEMMs. Memory bandwidth caps V0 and V1 alike there.
- **Open question from D-MoE-30, answered.** Colab does allow the hardware counters: Nsight Compute ran
  in both runs.

### D-MoE-32 · 64-column blocks for the streaming kernel at T ≤ 4, to balance the SMs (approved 2026-12-22)
- **Why.** With 4 experts in use, V1's 128-column blocks do not divide evenly over 40 SMs: gemm2 has
  92 working blocks, so in the last round 28 SMs have nothing to do (D-MoE-31).
- **What changes, in the streaming kernel only.**
  - **Block width.** 64 columns when the layer has at most 16 routed rows (T ≤ 4), 128 otherwise. The
    host knows the row count, so choosing needs no sync.
  - **Fewer launches for unused experts at T ≤ 4.** The kernel used to launch blocks for all 32
    experts, and the unused ones exited at once. Now there are min(E, rows) slots, and each block
    finds its expert on the device. At T = 1 the streaming launches drop from 2176 blocks to 540, all
    of them working. At T = 4 there are 16 slots, so some stay empty when experts share rows.
- **Why the second part is needed.** An empty block is not free. H2e's data puts one at 1.0–1.4 µs of
  SM time for the tiled kernel (B − B-copy). For this kernel there is only a weak hint, 0.5–1.2 µs,
  mostly within the noise of the H2b attribution run. Assuming 0.5–1.5 µs, the scheduling model
  (HYPOTHESES.md, H2f) saves 95–168 µs at T = 1 with this part and 17–137 µs without it.
- **Why only T ≤ 4.** From T = 16 on, enough experts are in use to keep the SMs busy. The model puts
  64 columns between +190 and −350 µs there, depending on the unmeasured fixed cost per block.
- **Why not another width.** 32 columns adds at most about 40 µs and loses it if a block has a few µs
  of fixed cost. 96 divides evenly here only because this GPU has 40 SMs.
- **Inside the 64-column block.** Each warp is split into two halves that take the even and the odd k,
  so it still reads 512 bytes per step, and their A values never sit in the same shared-memory bank.
  The K tile doubles to 512 so barriers stay as rare per byte. That takes 48 KB of shared memory, the
  most the T4 allows per block.
- **Numerics.** The two widths add in different orders, so V1's output at T ≤ 4 changes in the last
  bits. It is still bitwise repeatable and within the same tolerance.
- **New names.** `V1-wide` is V1 with 128 columns at every T. `V1-sm8` and `V1-sm32` keep 128 columns,
  as when they were measured. `bench_weight_read` gains kernel N (64 columns), and B stays at 128, so
  H2e can still be reproduced.
- **Tests.** Every grouped case now also runs with each width forced and checks which width V1 chose.
  New cases: 16 rows in all (the last 64-column size), 128 experts with only 6 or 5 in use, and a K
  tail for the 64-column block. Expected on the T4: 375 checks in `moe_cuda_test`, 32 in
  `bench_weight_read --check`.
- **Local checks (no GPU).** The clang CUDA type-check is clean. On a host emulator that runs the real
  sources, with the GPT-OSS-size GEMM cases shrunk and the untouched dispatch and top-k sweeps left
  out, `moe_cuda_test` passes 373 / 373. The 128-column path is bitwise equal to the previous commit's
  in 59 / 59 cases. Twelve seeded bugs are all caught, one of them (extra work on large experts) only
  by a separate check, because the tiled kernel overwrites the result. **Not run on a GPU yet.**
- **Left out.** At T ≤ 4 V1 still launches the tiled kernel with nothing to do, about 13–15 µs at
  T = 1. That is a separate change.
- **Hypothesis.** H2f in `docs/moe/HYPOTHESES.md`, pre-registered before any data.

### D-MoE-33 · 64-column blocks measured: go back to 128 columns (approved 2026-12-22)
- **Result.** H2f refuted by both rules (HYPOTHESES.md, RESULTS.md "64-column blocks"). The two GEMMs get
  1.037× faster with 4 experts, against the 1.05× needed, and the layer gets 0.130 ms slower at uniform
  T = 4 (spread 0.050 ms).
- **Decision.** V1 goes back to 128-column blocks at every T, as pre-registered for this result. It is its
  own plan and commit: D-MoE-34.
- **What we learned.** The change roughly halved the imbalance on gemm2: the average SM went from 81% to 91%
  as busy as the busiest one. But narrower blocks read 5–8% more from DRAM for
  the same weights, and this kernel is limited mostly by memory bandwidth.
- **Why not keep 64 columns for gemm2 only.** It should avoid the T = 4 slowdown, which is all in gemm1. But
  with 4 experts the two GEMMs would still gain only about 1.036× (B's gemm1 plus N's gemm2, not
  measured together). That is about 0.07 ms, and V1 is 0.13 ms behind V0 at T = 1 with that gain included.
- **The other half of D-MoE-32, fewer launches for unused experts, was not tested on its own.** The only
  evidence is across sessions. With 4 experts, B took 13–15 µs longer than B-copy in H2e, when both
  launched those blocks, and 1 µs longer now that only B-copy does. That suggests 12–14 µs saved, about
  0.3 µs per empty block, less than the 0.5–1.5 µs assumed in D-MoE-32. It is within the spread.
- **Where V1 stands.** At T = 1, with 64 columns, it takes 1.95 ms and V0 1.82 ms. All of that gap is in
  gemm1 (1.22 against 1.06 ms); on gemm2 V1 is slightly faster (0.65 against 0.68 ms). Going back to
  128 columns gives up that gemm2 lead, about 0.07 ms.

### D-MoE-34 · V1 back to 128-column blocks at every T (approved 2026-12-22)
- **Why.** H2f was refuted by rule 1, and the consequence fixed in advance was to go back (D-MoE-33).
- **What changes.** The automatic width choice is gone: the streaming kernel uses 128 columns unless a
  caller asks for 64. V1 keeps the fewer launches for unused experts from D-MoE-32.
- **What it costs, from the H2f session's V1 and V1-wide rows.** V1 gets slower where 64 columns helped:
  about 0.07 ms at T = 1, all routings, and at same4 T = 4. It gets 0.13 ms faster at uniform T = 4.
- **Names.** `V1-wide` is removed, because it would be the same as V1. `V1-narrow` is new and is exactly the
  V1 that H2f measured: 64 columns up to 16 routed rows, 128 above. In the H2f data, `V1-wide` is
  today's V1 and `V1` is today's `V1-narrow`.
- **Why keep the 64-column kernel.** H2f could not be reproduced without it.
- **Tests.** The width check now calls the kernel with its default arguments, as V1 does, and requires 128
  columns at every size. On the previous kernel it fails in exactly the six cases with at most 16
  rows. Expected on the T4: 375 checks in `moe_cuda_test` and 32 in `bench_weight_read --check`, as
  before.
- **Local checks (no GPU).** The clang CUDA type-check is clean and the CPU tests pass. On the host emulator,
  with the same reductions as in D-MoE-32, `moe_cuda_test` passes 373 / 373 and
  `bench_weight_read --check` 32 / 32. Over 12 whole-layer cases (T = 1 to 64), V1 equals the previous
  commit's V1-wide and V1-narrow its V1, in output bits and in blocks launched; V0 and the other V1
  ablations are unchanged.
- **Seeded bugs.** Bringing the narrow width back into V1's kernel path is caught, in the kernel and as the
  default. Passing the wrong width in `moe_layer.cpp` is not caught by the test file, only by that
  whole-layer comparison, which is not part of the repo. (Caught since D-MoE-35.)
- **Measurement (proposed, no hypothesis).** V0 against V1 at all seven T. The last full table used
  threshold 8 (H2c). The current V1 has only been compared with V0 at T = 16, in the H2f session.
- **What I expect (estimate, made before the run).** V1 slower than V0 in all 21 rows, about 0.90–0.92× at
  T = 1.
- **Result (2026-12-24, RESULTS.md "current V1 vs V0").** Correctness passed on the T4, 375 / 375 and 32 / 32. V1 is
  slower in all 21 rows, 0.48–0.87×, as expected. The T = 1 estimate was wrong: 0.86×.

### D-MoE-35 · The accuracy checks fail on NaN, and each V1 variant's settings are tested (2026-12-23)
- **The bug.** `AllClose` (the golden tests) passed an output of all NaN, and `close_stats` (the MoE tests)
  noticed a NaN only in the last element. The benchmarks' error columns showed 0 for it. The cause is the same
  everywhere: a comparison with NaN is false, so "is the error too big?" never fires.
- **The fix.** One helper, `keep_max` in `tests/support/close_stats.h`, keeps a NaN once seen. The tests and
  the GPU and MoE benchmarks use it, and the tolerance checks now ask whether the error is small enough.
- **Were earlier results affected?** No sign of it. The fixed checks pass on the unchanged kernels (CPU tests,
  and the GPU tests on the host emulator). On the T4, `moe_cuda_test` also compares repeated V1 runs with
  `==`, which fails on NaN, and those checks passed. V0 and the current V1 were rerun with the fixed
  benchmark: all 168 accuracy values are unchanged and none is NaN. One claim rested on a difference of 0,
  V1 equal to V0 bitwise at same4, T = 4096 (RESULTS.md), and it holds.
- **Variant settings.** Every V1 variant is within tolerance of the goldens, so a wrong threshold or width in
  `moe_layer.cpp` went unnoticed. `variant_settings` checks which variants match V1 bitwise at 4 to 33 rows per
  expert. It catches 12 of 12 seeded mistakes; no other check caught any. That makes 383 checks (was 375).
- **Benchmark options.** `bench_moe_cuda` now stops on an unknown option, a missing value or a CSV file it cannot
  open. Before, a typo ran the default variants, and a bad path saved nothing.
- **Run on the T4 (2026-12-24, sha `30da6e9`).** `moe_cuda_test` 383 / 383, `bench_weight_read --check` 32 / 32,
  0 errors in five sanitizer runs.
