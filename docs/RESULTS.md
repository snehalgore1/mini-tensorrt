# Results

**Measured numbers only.** Nothing in this file may be an estimate, a projection, or a
target. If a measurement has not been taken, the cell stays `TBD`.

Machine, compiler, and flags are recorded with every table because numbers without them
are not reproducible.

---

## Headline results

The full detail (methodology, caveats, reproduce commands) is in the sections below; these
are the results worth opening the repo for — all measured on the hardware in **Environment**,
all reproducible:

| Result | Measured | |
|---|---|---|
| Real GPT-2 124M vs HuggingFace | **0 / 64** next-token mismatches, max logit err 4.3e-4 | [details](#real-gpt-2-124m--end-to-end-real-workload-2) |
| GEMM ladder (FP32, M1 Pro) | **1.7 → 310 GFLOP/s (~180×)**, ~87% of 1-core NEON peak; Accelerate gap is the AMX ceiling | [details](#gemm-optimization-ladder-week-5) |
| GPT-2 block, full ladder | **56× faster, 12.5× smaller** vs naive (2281 → 40.7 ms; 28 → 2.25 MB) | [details](#full-benchmark-matrix-week-8) |
| INT8 quantization of GPT-2 | **per-channel recovers it — 8.8× lower error than per-tensor** at 4× weight compression | [details](#int8-weight-quantization-5) |
| Real GPT-2 on a Tesla T4 (GPU) | **~22 ms** end to end; FP16 tensor cores ~8× over FP32 | [details](#gpu-backend--real-gpt-2-on-a-cuda-gpu-1) |

---

## Environment

| Field | Value |
|---|---|
| Machine | MacBook (arm64), macOS 26.6.2 |
| CPU | Apple M1 Pro |
| Compiler | Apple clang 21.0.0 (clang-2100.1.1.101) |
| Flags | -O3 -DNDEBUG |
| Build type | Release |

---

## Correctness

| Model | Reference | Max abs error | Max rel error | Tolerance | Pass |
|---|---|---|---|---|---|
| MLP | PyTorch eager | 2.98e-08 | 1.16e-07 | rtol 1e-5, atol 1e-5 | yes |
| MLP (loaded from `.onnx`) | ONNX Runtime CPU | 0 | 0 | rtol 1e-5, atol 1e-5 | yes |

Measured by the `Model.MlpMatchesPyTorch` and `OnnxFrontend.MatchesOnnxRuntime` golden
tests (Release build, environment above). The MLP ends in Softmax, so atol is 1e-5 per
CLAUDE.md; the PyTorch error is at float32 rounding level. The ONNX row is now measured:
the *same* `models/mlp.onnx` runs in both ONNX Runtime and MiniTensorRT (via the new ONNX
frontend) and the outputs are **bit-identical** (max abs err 0) — see the ONNX frontend
section below.

---

## Real GPT-2 124M — end-to-end real workload (#2)

The runtime loads **real GPT-2-small (124M)** weights exported from HuggingFace
(12 layers, 12 heads, d=768, vocab 50257; ~622 MB FP32; 365-node graph) and both
reproduces its logits and generates identical text.

| Check | Result |
|---|---|
| Logit parity vs HuggingFace (seq_len 64) | **0 / 64** next-token argmax mismatches; max abs logit err **4.3e-4** |
| Greedy generation vs HF `generate(do_sample=False)` | **identical token ids** |

Example (`python/gpt2_generate.py --prompt "The quick brown fox" --max-new 20 --check`):

> The quick brown foxes are a great way to get a little bit of a kick out of your dog.

matches HuggingFace greedy decoding exactly. Measured by `Gpt2Real.LogitsMatchHuggingFace`
(logit parity) and the `--check` path of `python/gpt2_generate.py` (generation parity).
The runtime does the full inference; only tokenization/detokenization is Python. Weights
are regenerated (`python/export_gpt2_hf.py`), not committed; the C++ test skips when absent.

Generation uses a fixed-max-context static graph (fill positions 0..t, read `logits[t]`;
causal masking makes later positions irrelevant), recomputing the graph per token —
respecting the static-shape invariant.

**KV-cache (N3).** A dedicated incremental-decode path caches each layer's K/V for past
positions, so per token it computes Q/K/V only for the new token and attends over the
cache (O(t) work) instead of recomputing the whole graph (O(S)):

| Decode path | 20 tokens (prompt 4) | Output |
|---|---|---|
| Full-recompute static graph (N2) | 5415 ms | — |
| KV-cache incremental (N3) | 2890 ms | **byte-identical ids** |

**1.87× faster, identical tokens** (`run_gpt2 --mode bench` asserts id-for-id equality).
This is a deliberate, bounded extension of the static-shape model — K/V buffers are
pre-allocated to a fixed max context and a runtime position tracks the valid length. The
speedup understates the asymptotic win: the recompute baseline does O(S) work per token
regardless of position, so the gap widens with context length. Measured on Apple M1 Pro,
Release; the incremental path reuses the tuned GEMM (`gemm_auto`) for its matvecs.

---

## GPU backend — real GPT-2 on a CUDA GPU (#1)

The runtime has a CUDA backend that runs a whole model on the GPU: weights uploaded
once, one device buffer per tensor, each graph node dispatched to a CUDA kernel
(elementwise/LayerNorm/CausalSoftmax/Transpose/Gather hand-written; MatMul and
BatchedMatMul via cuBLAS). It reuses the frontend-agnostic `Graph` IR unchanged — the
*same* graph runs on CPU or GPU. All CUDA is gated behind `-DMTRT_CUDA=ON`; the
macOS/CPU build is untouched.

| Check (Tesla T4, Colab, CUDA 12.8) | Result |
|---|---|
| Per-op golden tests on GPU (11 ops vs PyTorch) | all PASS (max err ≤ 4.8e-7) |
| Tiny transformer block: GPU vs CPU | PASS (max err 7.2e-7) |
| **Real GPT-2 124M: GPU vs CPU oracle** | **PASS — 0 argmax mismatches, max logit err 3.97e-4** |

So real GPT-2 produces the same next-token predictions on the GPU as on the CPU (which
matches HuggingFace). Reproduce on Colab: see `colab/README.md`.

### GPU GEMM roofline (own kernel vs cuBLAS, Tesla T4)

The GPU analogue of the CPU NEON ladder: a naive one-thread-per-output kernel, a
shared-memory tiled kernel, and cuBLAS, in GFLOP/s (FP32, square).

| N | naive | tiled | cuBLAS | tiled / cuBLAS |
|---|---|---|---|---|
| 512 | 365 | 598 | 3209 | 18.6% |
| 1024 | 384 | 898 | 5763 | 15.6% |
| 2048 | 450 | 896 | 5948 | 15.1% |

Shared-memory tiling gives **~2.3× over naive** (each global element is reused `TILE`
times); the tiled kernel then reaches **~15% of cuBLAS / ~11% of the T4's ~8.1 TFLOP/s FP32
peak**, correct to 1.6e-4 vs cuBLAS. The remaining gap is the honest one: cuBLAS adds
register/warp blocking, vectorized loads, and double-buffering that a single 32×32
one-element-per-thread tile does not — the same "textbook kernel vs tuned library" story as
NEON vs Accelerate. `bench_gemm_cuda`.

### CPU vs GPU, whole model

| System (same Colab host) | GPT-2 124M forward, S=64 |
|---|---|
| CPU executor | 1499.8 ms |
| CUDA executor (T4) | **21.7 ms** |

Real GPT-2 runs in **~22 ms on the T4**, a **~60–70×** speedup here. Honest caveat: the CPU
baseline is Colab's x86 CPU running the *portable scalar-fallback* GEMM — the tuned NEON
path is arm64-only — so this ratio flatters the GPU; on an arm64 SIMD CPU the gap narrows.
The GPU latency itself is the headline number. Measured by `cuda_model_test`.

### GPU memory arena

The device analogue of the CPU memory planner: instead of one `cudaMalloc` per
intermediate, the `CudaExecutor` packs all intermediates into a single device arena at
planned offsets, reusing space between tensors with disjoint lifetimes (safe — kernels run
in topo order on one stream).

| Configuration (real GPT-2 124M, S=64) | Peak intermediate mem | Allocations |
|---|---|---|
| Naive (one `cudaMalloc` per intermediate) | 88.5 MB | 364 |
| Greedy device arena | **1.7 MB** | **1** |

**86.8 MB reused, a 98% reduction** — and the whole model still produces identical tokens
(`argmax_mism=0`), so the reuse preserves numerics on the GPU. Measured by `cuda_model_test`.

### GPU FlashAttention (F-GPU) — measured on a Colab T4

**F-GPU — CUDA FlashAttention** (`backends/cuda/flash_attention.cu`): the online-softmax fused
causal attention kernel, a GPU port of the CPU kernel — one thread per (head, query), O(d)
register scratch, no `[H,S,S]` materialization. Correctness is a real test: `cuda_test` runs it
against the *same* PyTorch golden as the CPU kernel (`op_flashattn_*`).

| Check (Tesla T4, CUDA 12.8) | Result |
|---|---|
| FlashAttn GPU vs PyTorch golden (`op_flashattn_*`) | **PASS**, max abs err **1.19e-07** |

So the fused online-softmax attention produces the same result on the GPU as PyTorch's
reference, at float32 rounding level. Measured by `./build/backends/cuda/cuda_test`.

### FP16 tensor cores (H) — measured on a Colab T4

**H — FP16 tensor-core GEMM** (`backends/cuda/gemm_fp16.cu`): a hand-written WMMA (16³) kernel
with FP32 accumulate, plus a cuBLAS FP16 tensor-op reference — the FP16 analogue of the FP32 GPU
roofline above. GFLOP/s, FP16 in / FP32 accumulate, square, row-major (Tesla T4, CUDA 12.8):

| N | wmma-f16 | cuBLAS-f16 | cuBLAS-f32 | wmma / cuBLAS-f16 | err vs f32 |
|---|---|---|---|---|---|
| 512  | 1807 | 12096 | 3369 | 14.9% | 9.5e-3 |
| 1024 | 2135 | 23853 | 4294 |  9.0% | 1.5e-2 |
| 2048 | 2725 | 34131 | 4156 |  8.0% | 2.1e-2 |

**Correctness first:** our WMMA output matches cuBLAS FP16 to **0–3.8e-5** (bit-identical at
N≥1024), and the FP16-vs-FP32 gap is **~0.01–0.02** — genuine reduced-mantissa rounding, tiny
next to the output magnitudes (sums of thousands of terms). So the kernel is correct; the
interesting story is the performance.

**The tensor-core win, and why our kernel doesn't capture it.** cuBLAS FP16 reaches **34.1
TFLOP/s ≈ 52% of the T4's ~65 TFLOP/s tensor-core peak — up to 8.2× over cuBLAS FP32** (34131 vs
4156 at N=2048), which is the whole reason FP16 tensor cores are the GPU-inference fast path. Our
WMMA kernel reaches only **~2.7 TFLOP/s (~8% of cuBLAS FP16)** — and, tellingly, **below cuBLAS
FP32 (4.2 TFLOP/s)**. That is the honest and instructive result: a naive one-warp-per-16×16-tile
WMMA kernel with **no shared-memory staging and no double-buffering** re-streams A/B tiles from
global memory every K-step, so it is **memory-bandwidth bound — the tensor cores starve waiting
for data**. Faster math makes the memory bottleneck bite *harder*, which is exactly why our WMMA
captures a *smaller* fraction of its library (8%) than the FP32 tiled kernel did of cuBLAS FP32
(~15%): the same "textbook kernel vs tuned library" gap as NEON-vs-Accelerate, amplified. The
lesson — tensor cores are useless without feeding them (shared-memory tiling + double-buffering)
— is the point of the experiment. Reproduce: `bench_gemm_fp16 --sizes 512,1024,2048` (build with
`-DCMAKE_CUDA_ARCHITECTURES=75`; on the wrong arch the `__CUDA_ARCH__>=700` WMMA path stubs out).

A full FP16 *model* path (running GPT-2 end to end in half precision through the executor) is the
larger next step beyond this GEMM-level study.

---

## GEMM optimization ladder (Week 5)

Problem size: **N = 1024** (square, FP32). Measured ceilings on this machine
(`bench_gemm`): peak 1-core NEON FMA ≈ **98 GFLOP/s**, 8 P-cores ≈ **786 GFLOP/s**,
triad memory bandwidth ≈ **67 GB/s**. (Peaks vary ±~15% run to run from thermal
throttling on a fanless-class laptop; values below are one representative run.)

| Step | Description | GFLOP/s | Speedup vs naive | % of NEON peak |
|---|---|---|---|---|
| 0 | Naive triple loop (ijk) | 1.7 | 1.0x | 2% (1-core) |
| 1 | Loop reorder (ikj) | 25.8 | 15x | 26% (1-core) |
| 2 | Register blocking (4x4) | 25.5 | 15x | 26% (1-core) |
| 3 | Cache tiling (M/N/K) | 26.8 | 16x | 27% (1-core) |
| 4 | Panel packing | 26.2 | 15x | 27% (1-core) |
| 5 | NEON microkernel (8x8) | 77.7 | 46x | **79% (1-core)** |
| 6 | Multithreaded (8 cores) | 310.4 | 183x | **39% (8-core)** |
| ref | Apple Accelerate (cblas_sgemm) | 2319.4 | 1364x | 295% of 8-core NEON |

**Per-step attribution.** The two dominant wins are (1) **naive → reorder, ~15x**:
switching `ijk` to `ikj` makes the inner loop unit-stride over B and C, which fixes the
cache behavior and lets Apple Clang auto-vectorize it. (2) **packed → NEON, ~3x**: an
explicit 8x8 microkernel (16 `float32x4` accumulators) exposes enough independent FMA
chains to saturate the four NEON pipes — the compiler's auto-vectorization of the scalar
loop only reached ~26 GFLOP/s. The scalar register/tiling/packing steps land near the
auto-vectorized reorder on this compiler; their real payoff shows at **N=2048, where
register blocking alone collapses to ~10 GFLOP/s (B no longer fits cache) while cache
tiling holds at ~26** — i.e. tiling earns its keep exactly when the working set stops
fitting. Threading adds ~4x over single-core NEON (not 8x — see below).

**These per-step numbers are compiler-specific, and that is itself the point.** The scalar
register/tiling/packing steps depend entirely on what the compiler auto-vectorizes. On
GCC 13 / x86 the same ladder measures reorder ~9.6, register **~2.2**, tiled ~5.5 GFLOP/s —
steps 2–4 go *backwards*, because the hand-written 4x4 scalar microkernel actively **defeats
the auto-vectorization that the plain `ikj` reorder enables**. That is the real lesson of the
scalar tier: a "smarter" scalar kernel can lose to a naive loop the compiler vectorizes for
free, and the only portable way to guarantee the SIMD win is to write the vector kernel
explicitly (the NEON step), which is compiler-independent. (Numbers above are Apple Clang /
M1 Pro; the ladder is regenerated per machine.)

**Remaining gap to Accelerate, explained.** Threaded reaches ~310 GFLOP/s vs Accelerate's
~2319 — about **13% of Accelerate**. The dominant reason is **AMX**: Accelerate dispatches
to Apple's on-die matrix coprocessor, which is not a public instruction set and is
unreachable from portable NEON. Accelerate's 2319 GFLOP/s is **~3x above the entire 8-core
NEON roofline (786)** — no NEON kernel, however tuned, can match it. Measured against the
ceiling we *can* target: single-core NEON hits **79% of the 1-core peak** (packing +
8x8 microkernel are near-optimal for NEON); multicore reaches only 39% of the 8-core peak
because GEMM at this size becomes **memory-bandwidth-bound** (67 GB/s triad) and the P-cores
share L2/bandwidth and thermal headroom, so throughput scales ~4x rather than 8x. Secondary
gaps: no software prefetch, a fixed (untuned) block size, and no packing of the C tile.

Reproduce: `./build/benchmarks/bench_gemm --sizes 256,512,1024,2048 && python python/plot_gemm.py`.

### Cache-block autotuning (depth over novelty)

Rather than assert the block sizes, sweep them: `bench_autotune` measures the NEON kernel
across **36 (MC, NC, KC) configurations** (MC∈{64,128,256}, NC∈{64,128,256,512},
KC∈{128,256,512}) at N=1024.

| Configuration | GFLOP/s |
|---|---|
| Worst in sweep | 65.9 |
| Ladder default (128 / 128 / 256) | 75.5 |
| **Autotuned optimum (128 / 512 / 512)** | **~85** |

**~12% over the hand-picked default**, and a 66→85 spread across the grid. The optimum has
*larger* N and K blocks: the packed B panel (NC×KC×4 ≈ 1 MB) fits comfortably in the M1
Pro's large L2, so bigger panels amortize packing and B-reload without spilling cache —
the kernel is compute-bound, not L2-capacity-bound, at these sizes. Applying 128/512/512 to
`gemm_neon` lifts single-core NEON to **~85 GFLOP/s ≈ 87% of the 1-core peak** (from ~79%),
the one honest lever over the AMX-bound Accelerate gap. Reproduce: `./build/benchmarks/bench_autotune`.

---

## GEMM in the model + per-op profile (Week 4/5 tie-in)

The Week-5 GEMM ladder was previously reachable only from `bench_gemm`; the model
executor's `MatMul` ran the naive triple loop. Wiring the tuned ladder
(`gemm_auto`: packed 8x8 NEON microkernel, multithreaded above a size threshold)
into the `MatMul` (and fused) kernels makes it accelerate a real model.
`MTRT_MATMUL=naive|neon|threaded` overrides the dispatch (naive = the ablation
baseline).

| GPT-2 block, MatMul path | p50 latency (unfused) | Speedup |
|---|---|---|
| `MTRT_MATMUL=naive` (triple loop) | ~2,289 ms | 1.0x |
| default (NEON microkernel + threaded) | ~73.3 ms | **~31x** |

**Profile-driven step: tuning `BatchedMatMul`.** With `MatMul` tuned, the profiler
flagged attention's `BatchedMatMul` (QKᵀ and attn·V) as the single hottest op --
it was still the naive triple loop. Routing each batch slice through the same
`gemm_auto` (both attention products are plain `[M,K]@[K,N]` per head, since the
operand is pre-transposed) collapses it. Before/after, same machine, one
representative run each (`bench_model --model models/gpt2_block.json --warmup 20
--iters 200 --trace`):

| Op | Before (naive BMM) | After (tuned BMM) |
|---|---|---|
| BatchedMatMul | 33.7 ms (47.5%) | **3.9 ms (9.8%)** — ~8.6× |
| MatMul | 29.1 ms (41.0%) | 27.3 ms (**69.0%**) |
| Transpose | 2.9 ms (4.0%) | 2.8 ms (7.1%) |
| GeluTanh | 2.5 ms (3.4%) | 2.7 ms (6.8%) |
| Softmax / LayerNorm / Add / Reshape / Scale | <1.3 ms each | <1.3 ms each |
| **Whole block, p50 (unfused)** | **70.3 ms** | **40.7 ms** |

**Reading (profile before optimizing).** The profiler predicted this would "roughly
halve the remaining runtime," and it did: the block drops **70.3 → 40.7 ms p50
(1.73×)** off a single op change, because `BatchedMatMul` itself goes **8.6× faster**
(33.7 → 3.9 ms). The bottleneck then shifts back to `MatMul` (now 69% — projections +
FFN, the largest FLOP contributor), which is the expected steady state: the two dense
matmul families dominate, and both now run the tuned NEON ladder. Whole-model
correctness is unchanged — `Gpt2Real.LogitsMatchHuggingFace` still passes (0 argmax
mismatches vs HuggingFace), so the reassociation from the blocked kernel stays within
tolerance. `MTRT_MATMUL=naive` still forces both back to the triple loop for the ablation.

Per-operator flame chart: generate with `bench_model --model
models/gpt2_block.json --trace gpt2.trace.json` and open in chrome://tracing or
Perfetto (trace files are gitignored, regenerable).

---

## Full benchmark matrix (Week 8)

The cumulative optimization ladder on the **GPT-2-small block** (2 layers, S=128, D=768,
H=12, FFN=3072 — the same model as the memory/fusion tables above), plus the PyTorch-eager
reference. Each MiniTensorRT row adds **one** optimization to the row above it. Latency is
p50/p95 wall time per forward (`bench_model --model models/gpt2_block.json`, warm, steady
state, setup/parse excluded); the GEMM variant is selected with `MTRT_MATMUL`.

| System | p50 (ms) | p95 (ms) | Peak mem | What changed |
|---|---|---|---|---|
| PyTorch eager (Accelerate, 6 thr) | **6.7** | 7.8 | — (framework allocator) | high-level reference |
| ONNX Runtime CPU (MLAS) | **11.9** | 12.5 | — (framework allocator) | optimized graph-opt reference |
| MiniTensorRT naive | 2281 | 2343 | 28.1 MB | triple-loop GEMM, naive per-op allocator |
| + memory planner | 2281 | 2343 | **3.4 MB** | greedy arena — memory only, latency unchanged |
| + fusion | 2229 | 2292 | **2.25 MB** | FFN MatMul+Bias+GeluTanh fused (memory again) |
| + SIMD GEMM (NEON 8×8) | **63.8** | 66.9 | 2.25 MB | packed NEON microkernel — **36× latency** |
| + threading (8 cores) | **40.9** | 45.2 | 2.25 MB | multithreaded over tiles — 1.6× more |

The `MiniTensorRT naive` and `+ memory planner` rows show identical latency **by
construction, not coincidence**: the arena planner changes only *where* intermediates live,
never the compute path, so both rows run the same kernels — only peak memory differs. (The
executor is also allocation-free in that compute path; a warm `run()` heap-allocates only the
returned output vector, enforced by the `AllocInvariant` test.)

**Reading.** The ladder isolates each optimization on the axis it actually moves: the
memory planner and fusion cut peak memory **28.1 → 3.4 → 2.25 MB (12.5×)** with latency flat
(they are memory/IR-rewrite wins — see the Fusion section), while the NEON microkernel
and threading cut latency **2281 → 40.9 ms (56×)** with memory flat. End to end MiniTensorRT
goes from a correctness baseline to **56× faster and 12.5× smaller**. Both production runtimes
still win: PyTorch eager by **~6×** (6.7 ms) and ONNX Runtime by **~3.4×** (11.9 ms). This is
the same AMX story as the GEMM ladder — PyTorch dispatches to Accelerate, which uses Apple's
on-die matrix coprocessor (~3× above the entire NEON roofline, unreachable from portable NEON);
ORT's MLAS CPU kernels don't hit AMX, so it lands between PyTorch and us, its edge coming from
graph-level fusion and hand-tuned kernels. The gap we *can* close, we did; the rest is AMX and
years of kernel engineering.

All latencies measured after warm-up, steady state, setup and parse time excluded.
Reproduce: PyTorch row `python python/bench_torch_block.py`; ONNX Runtime row `python
python/bench_ort_block.py`; MiniTensorRT rows `MTRT_MATMUL={naive,neon,threaded}
./build/benchmarks/bench_model --model models/gpt2_block.json` (naive-allocator peak from
`MemoryPlanner.ReportStatsGpt2`). ORT and PyTorch time the *same* block; ORT via a
torch.onnx export, run through ONNX Runtime (a reference baseline — distinct from
MiniTensorRT's own ONNX frontend, proven on the MLP in the ONNX frontend section).

---

## INT8 weight quantization (#5)

Symmetric INT8 quantization of the matmul weight matrices (`Wq/Wk/Wv/Wo/Wfc/Wproj` +
tied `lm_head`); embeddings, LayerNorm, and biases stay FP32. The runtime's `MatMulQ`
kernel dequantizes the int8 weight in the inner loop (f32 accumulate) — golden-tested
(`Golden.MatMulQ`).

| | Size |
|---|---|
| Quantized weights (FP32 → INT8) | 494 MB → **124 MB** (4.0×) |
| Full model | 652 MB → 282 MB (2.31×) |

**Per-tensor vs per-channel** (max abs logit error vs FP32, real GPT-2 124M):

| Scheme | mean logit err | max logit err |
|---|---|---|
| Per-tensor (one scale per matrix) | 8.98 | 22.3 |
| **Per-channel (one scale per output column)** | **0.59** | **2.53** |

The headline finding: **per-tensor INT8 wrecks GPT-2** (max logit error 22) because a single
per-matrix scale is dominated by weight outliers, quantizing everything else near zero.
**Per-channel scaling recovers it — 8.8× lower error** at the *same* 4× compression — which is
why production transformer quantization is per-channel. Weight-only INT8 still perturbs logits
(residual ~0.6 mean), motivating calibration / mixed precision / GPTQ as next steps. This is
the accuracy/size half; a *speed* win needs INT8 SIMD (NEON `SDOT`) with activation
quantization — future work. Reproduce: `python python/quantize_gpt2.py`.

---

## FlashAttention — fused attention with online softmax (F)

A single fused kernel computes `softmax(scale·QKᵀ + causal_mask)·V` with **online
(streaming) softmax**, never materializing the `[H,S,S]` score matrix — it keeps a running
max, denominator, and weighted output per query, rescaling on the fly. It replaces the
BatchedMatMul → Scale → CausalSoftmax → BatchedMatMul chain (and the K transpose) with one
op. Golden-tested against PyTorch `scaled_dot_product_attention` (`Golden.FlashAttention`).

On real GPT-2 the fused model produces **identical tokens** (argmax matches the standard
model at every position, max logit diff ~1e-3 from online-softmax reassociation). The memory
win is O(S²) scratch removed, so it **grows with sequence length**:

| Seq len S | standard peak | FlashAttention peak | reduction |
|---|---|---|---|
| 64 | 1.69 MB | 1.69 MB | 0% |
| 256 | 7.5 MB | 6.75 MB | 10% |
| 512 | 27 MB | **13.5 MB** | **50%** |

The honest reading: at short S the `[S,3072]` FFN activations set the peak, so removing the
smaller `[H,S,S]` attention scratch changes nothing; once S is large enough that the O(S²)
scratch dominates (long context), FlashAttention roughly halves peak memory — which is
exactly the regime it exists for. Enable with `export_gpt2_hf.py --flash`; measured by
`Gpt2Real.FlashAttentionMatchesAndSavesMemory`. A GPU FlashAttention kernel is the next step.

---

## Throughput — prefill vs decode (T)

Latency (per `run()`) is only half the picture; the number an inference runtime is judged
on is **tokens/second**. LLM serving reports it in two regimes, and this runtime already
has both as distinct execution paths:

- **Prefill** — the static graph processes **all S positions in one forward**, so the
  position dimension folds into the batched GEMMs (the tuned NEON ladder). S tokens land
  per forward.
- **Decode** — the KV-cache steps **one token at a time**; each step is O(context) work
  but reloads the full weight set.

Real GPT-2 124M, Apple M1 Pro, Release, S=64 (median of 10 warm forwards for prefill; KV
decode steady-state; `run_gpt2 --mode throughput`):

| Regime | Throughput | Per-token cost |
|---|---|---|
| **Prefill** (static graph, 64 positions/forward) | **287 tok/s** | 3.5 ms/token (222.7 ms ÷ 64) |
| **Decode** (KV-cache, 1 token/step) | **8.8 tok/s** | 113.6 ms/token |

**Prefill is ~32× the decode throughput per token** — the defining asymmetry of LLM
inference, and the numbers show exactly why. Decode is **memory-bandwidth bound**: to
produce one token it must stream all ~622 MB of weights through the ALUs for a single row
of work (arithmetic intensity ≈ 1), so per-token time is set by DRAM bandwidth, not FLOPs.
Prefill is **compute bound**: the same weight load is amortized across 64 positions in one
batched GEMM (intensity ≈ 64×), so it runs near the tuned-GEMM roofline. This is why
production stacks batch aggressively and why decode, not prefill, is the serving
bottleneck. Both paths here run **batch=1** — the executor is single-input by design
(static shapes, one sequence); batching independent sequences to raise decode utilization
is the natural next step and would need a batch dimension threaded through the executor.
The prefill path benefits directly from the tuned `MatMul`/`BatchedMatMul` above.

---

## Memory planning (Week 3)

| Model | Configuration | Peak intermediate bytes | Alloc count | Bytes reused | Reduction |
|---|---|---|---|---|---|
| MLP | Naive per-op allocator | 224 | 5 | 0 | — |
| MLP | Greedy arena planner | 128 | 1 | 96 | 43% |
| GPT-2 block (2 layers) | Naive per-op allocator | 29,491,200 (28.1 MB) | 51 | 0 | — |
| GPT-2 block (2 layers) | Greedy arena planner | 3,538,944 (3.4 MB) | 1 | 25,952,256 (24.8 MB) | **88%** |

MLP intermediates (t0..t4): three [1,16] (64 B) and two [1,4] (16 B). The naive
allocator gives each its own buffer (224 B, 5 allocations). The greedy-by-size
planner reuses space between tensors whose lifetimes don't overlap, packing them
into a single 128 B arena (1 allocation) -- a 43% reduction, 96 B reused.

**The MLP is too small for the absolute numbers to mean anything (96 B).** The
GPT-2-small block (S=128, D=768, H=12, FFN=3072, 2 layers) is where the planner
earns its keep: 51 intermediates totalling **28.1 MB** under the naive allocator
collapse into a single **3.4 MB** arena -- an **88% reduction, 24.8 MB reused**.
The deeper win vs the MLP is structural: a transformer is a long chain of
mostly single-consumer intermediates (projections, attention scratch, the
[128,3072] FFN activations), so most lifetimes are disjoint and the arena packs
them tightly. Measured by `MemoryPlanner.ReportStats` / `ReportStatsGpt2`
(16-byte aligned slots). Outputs, inputs, and weights are excluded (identical
under both allocators). The GPT-2 model is regenerated, not committed
(`python/export_models.py`); the test skips when it is absent.

---

## Fusion (Week 4)

| Model | Configuration | p50 latency | p95 latency | Peak intermediate bytes |
|---|---|---|---|---|
| MLP | Unfused | ~330 ns | ~375 ns | 128 |
| MLP | MatMul+Bias+Gelu fused | ~290 ns | ~334 ns | 80 |
| GPT-2 block | Unfused | ~73.3 ms | ~77.9 ms | 3,538,944 (3.4 MB) |
| GPT-2 block | +FFN fused (MatMul+Bias+GeluTanh) | ~72.0 ms | ~75.3 ms | 2,359,296 (2.25 MB) |

MLP measured by `bench_model --iters 5000`; GPT-2 by `bench_model --model
models/gpt2_block.json --warmup 20 --iters 200` (Release, Apple M1 Pro), median of
several runs. **Honest reading:** fusion's win here is **memory, not latency**, at
both sizes. On the MLP it cuts planned peak 128 B -> 80 B (37.5%); on the GPT-2
block the per-layer FFN Linear->Bias->GeluTanh collapses into one node, cutting
peak intermediate memory **3.4 MB -> 2.25 MB (33%)**. The latency delta is small
and near the noise floor (MLP: ~15% of nanoseconds; GPT-2: ~1-2% of ~73 ms) and
the fused path is never slower. This is expected once the MatMul runs on the tuned
GEMM (below): the fused epilogue saves an intermediate write/read of the FFN
activation, but the matmul FLOPs dominate, so the memory saving shows up far more
clearly than the latency one. Fusion is validated primarily as a *memory and
IR-rewrite* win. (The GPT-2 FFN uses tanh-approx GELU, GPT-2's "gelu_new", hence
the `FusedMatMulBiasGeluTanh` variant.)

---

## ONNX frontend — a second real frontend (Week 6)

The runtime now has a **second frontend** that ingests real `.onnx` files, alongside the
JSON loader. This is the payoff of DESIGN D3: the internal IR was built frontend-agnostic,
and a second real frontend *proves* it rather than asserting it. The ONNX loader parses the
protobuf (vendored `onnx.proto` → `protoc`, gated behind `-DMTRT_ONNX=ON` so the core build
needs no protobuf) into the exact same `Graph`/`Tensor` IR; nothing ONNX-specific escapes
`onnx_loader.cpp`, and the *same* `Executor` and kernels run the result.

| Check (`models/mlp.onnx`, MLP) | Result |
|---|---|
| MiniTensorRT (loaded from `.onnx`) vs **ONNX Runtime CPU** | **bit-identical**, max abs err **0** |
| ONNX-loaded graph vs JSON-loaded graph, same executor | identical output (frontend-agnostic) |
| Topology recovered from `.onnx` | 11 tensors, 6 nodes, 4 weights — matches the JSON MLP |

The ONNX graph is emitted (`python/export_onnx.py`) with ops that map 1:1 onto our kernels
(`MatMul`, `Add`, `Gelu`, `Softmax`), from the *same* seeded weights as the JSON export, so
`mlp.onnx` and `mlp.json` are the identical function — which is why the two frontends produce
identical output. The loader is a **strict subset**: an unmapped op or a dynamic/symbolic
dimension throws with a clear message rather than silently misbehaving (shapes come from the
file's `value_info`, populated by `onnx.shape_inference.infer_shapes` at export, honoring the
static-shape invariant). Measured by `OnnxFrontend.*` (built only when `MTRT_ONNX=ON`).
Conv/pooling operators and a CNN remain out of scope — the frontend-agnostic claim is proven
without them.

---

## GPT-OSS MoE layer on CPU (MoE track, Milestone 1A)

- **What was run.** One GPT-OSS MoE layer at real gpt-oss-20b MoE dims (H = I = 2880, E = 32,
  k = 4), FP32, Release build, on the machine above (M1 Pro: 6 performance + 2 efficiency
  cores, 16 GB).
- **Command.** `./build/benchmarks/bench_moe --routing both --csv docs/moe/data/bench_moe_cpu.csv`
- **Iterations.** 20 / 10 / 5 timed iterations for T ≤ 16 / 64 / 256, after 2 warm-up runs.
- **Weights.** Random (fan-in scaled). Speed does not depend on the values, and correctness is
  covered by `tests/moe_test.cpp`.
- **Repeats.** One session. Re-run before quoting tight differences; for example, uniform T = 16
  has p95 1076 ms against p50 682 ms.

**Grouped vs naive expert section** (same inputs, same `gemm_auto`; the only difference is
whether an expert's rows are batched into one GEMM). U = distinct experts touched.

| Routing | T | U | Layer p50 (ms) | Grouped p50 (ms) | Naive p50 (ms) | Speedup | Derived GFLOP/s (grouped) | Derived weight GB/s |
|---|---|---|---|---|---|---|---|---|
| uniform | 1 | 4 | 71.1 | 71.1 | 71.4 | 1.00× | 2.8 | 5.6 |
| uniform | 4 | 13 | 248.4 | 257.9 | 311.3 | 1.21× | 3.1 | 5.0 |
| uniform | 16 | 30 | 682.5 | 701.3 | 1410.8 | 2.01× | 4.5 | 4.3 |
| uniform | 64 | 32 | 716.1 | 752.5 | 5213.0 | 6.93× | 16.9 | 4.2 |
| uniform | 256 | 32 | 1048.7 | 1162.9 | 21572.1 | 18.55× | 43.8 | 2.7 |
| same4 | 1 | 4 | 78.5 | 79.9 | 79.9 | 1.00× | 2.5 | 5.0 |
| same4 | 4 | 4 | 77.7 | 78.8 | 312.1 | 3.96× | 10.1 | 5.1 |
| same4 | 16 | 4 | 101.5 | 101.6 | 1265.2 | 12.46× | 31.4 | 3.9 |
| same4 | 64 | 4 | 146.8 | 141.8 | 5035.7 | 35.52× | 89.9 | 2.8 |
| same4 | 256 | 4 | 231.2 | 252.0 | 19933.6 | 79.09× | 202.2 | 1.6 |

- **Derived columns.** These are measured times divided by formula quantities:
  - FLOPs = 6·T·k·H·I.
  - Weight bytes = U × 99.6 MB.
  - The weight-bandwidth number assumes each touched weight is read once. It is not a
    hardware-counter measurement.
- **Accuracy.** Grouped and naive outputs are **bitwise identical** in every row
  (max abs error 0).
- **Per-op profile.** `MoEGroupedMatMul` is ≥ 96% of layer time at every point. Everything else
  (RMSNorm, router, top-k, dispatch, SwiGLU, combine) totals < 10 ms even at T = 256.

**Memory planning** (from `Executor::memory_stats()`, the same for both routings):

| T | Sum of intermediates (MB) | Planned arena (MB) | Saved |
|---|---|---|---|
| 1 | 0.25 | 0.14 | 46% |
| 16 | 4.06 | 2.21 | 46% |
| 64 | 16.24 | 8.85 | 46% |
| 256 | 64.96 | 35.40 | 46% |

The arena peak equals `h[T·k, 2I] + a[T·k, I]`, the two tensors live together at SwiGLU:
23.6 + 11.8 = 35.4 MB at T = 256. The 3.19 GB of weights are bindings, not intermediates.

---

## GPT-OSS MoE layer on GPU (MoE track, Milestone 1B): V0 vs V0-oracle, H1

- **What was run.** The same GPT-OSS MoE layer as 1A (H = I = 2880, E = 32, k = 4, FP32,
  random fan-in-scaled weights) on the GPU, in two variants that differ only in when the host
  learns the routing:
  - **V0:** copies the expert offsets to the host and syncs the stream, then issues one cuBLAS
    SGEMM per touched expert.
  - **V0-oracle:** the identical kernels and cuBLAS calls, with the offsets captured before the
    timed region (D-MoE-18).
- **Machine.** Colab, Tesla T4 (sm_75, 40 SMs, 320 GB/s spec), driver 580.82.07, CUDA 13.0,
  2 vCPUs, ~12 GB host RAM. Clocks are not lockable on Colab. Observed before the sweep:
  idle, 300 MHz SM / 405 MHz memory, 35 °C. After: 1590 MHz SM / 5000 MHz memory, 76 °C,
  44.6 W.
- **Command.** `bench_moe_cuda --stages --sha 18f24a9 --csv bench_moe_cuda_v0.csv`
  (`colab/README.md`, "MoE study").
  - CUDA-event p50 / p95 over 200 interleaved iterations after 20 warm-up runs, L2 scrubbed
    before each iteration.
  - Forced routing (uniform, Zipf s = 1.2, same4); the router and top-k still run every
    iteration.
- **Correctness gate.** `moe_cuda_test` 92/92 on the T4 at `ee4b9c4`. The first run (at
  `18f24a9`) failed 2 checks, both test-side, fixed and documented in D-MoE-21; the kernels
  and the timed path did not change. compute-sanitizer memcheck / racecheck / synccheck
  reported 0 errors (run at `18f24a9`).
- **Repeats.** One session (session 1 of the planned 2). Compare timings only within it.
- **Raw data.** `docs/moe/data/bench_moe_cuda_v0_s1.csv` and
  `docs/moe/data/bench_moe_cuda_v0_s1_stdout.txt` (with the per-stage breakdown).

| Routing | T | U | V0 p50 (ms) | V0-oracle p50 (ms) | Δ (µs) | Δ vs spread | GEMM share of stages | Derived weight GB/s | Derived GFLOP/s | Host enqueue p50, V0 / oracle (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 1 | 4 | 1.770 | 1.747 | 22.9 | not resolved | 94.9% | 225 | 112 | 0.43 / 0.13 |
| zipf | 1 | 4 | 1.768 | 1.749 | 19.2 | not resolved | 95.0% | 225 | 113 | 0.41 / 0.11 |
| same4 | 1 | 4 | 1.777 | 1.749 | 28.1 | not resolved | 94.9% | 224 | 112 | 0.44 / 0.16 |
| uniform | 4 | 14 | 5.923 | 5.902 | 20.5 | resolved | 98.3% | 235 | 134 | 0.57 / 0.27 |
| zipf | 4 | 9 | 3.791 | 3.769 | 21.2 | not resolved | 97.3% | 236 | 210 | 0.53 / 0.25 |
| same4 | 4 | 4 | 1.696 | 1.675 | 20.3 | not resolved | 94.1% | 235 | 469 | 0.40 / 0.10 |
| uniform | 16 | 27 | 11.028 | 11.005 | 23.5 | not resolved | 99.0% | 244 | 289 | 0.77 / 0.49 |
| zipf | 16 | 21 | 8.869 | 8.849 | 19.7 | resolved | 98.7% | 236 | 359 | 0.68 / 0.38 |
| same4 | 16 | 4 | 2.092 | 2.066 | 26.1 | resolved | 94.0% | 190 | 1522 | 0.47 / 0.16 |
| uniform | 64 | 32 | 15.159 | 15.134 | 25.4 | not resolved | 98.4% | 210 | 840 | 0.91 / 0.59 |
| zipf | 64 | 31 | 14.328 | 14.306 | 22.5 | not resolved | 98.4% | 215 | 889 | 0.88 / 0.57 |
| same4 | 64 | 4 | 3.780 | 3.758 | 22.0 | not resolved | 93.3% | 105 | 3370 | 0.45 / 0.12 |
| uniform | 256 | 32 | 23.053 | 23.026 | 27.1 | not resolved | 96.7% | 138 | 2211 | 1.06 / 0.61 |
| zipf | 256 | 32 | 25.565 | 25.504 | 61.5 | not resolved | 97.0% | 125 | 1993 | 1.06 / 0.61 |
| same4 | 256 | 4 | 14.709 | 14.685 | 23.3 | not resolved | 94.4% | 27 | 3465 | 0.59 / 0.13 |
| uniform | 1024 | 32 | 76.433 | 76.061 | 372.4 | not resolved | 96.3% | 42 | 2667 | 1.60 / 0.66 |
| zipf | 1024 | 32 | 75.915 | 75.294 | 621.2 | not resolved | 96.0% | 42 | 2685 | 1.60 / 0.65 |
| same4 | 1024 | 4 | 64.249 | 64.218 | 31.4 | not resolved | 95.4% | 6 | 3173 | 1.11 / 0.15 |
| uniform | 4096 | 32 | 249.452 | 249.439 | 13.5 | not resolved | 95.4% | 13 | 3269 | 3.66 / 0.74 |
| zipf | 4096 | 32 | 266.775 | 267.037 | −262.4 | not resolved | 95.7% | 12 | 3056 | 3.72 / 0.78 |
| same4 | 4096 | 4 | 259.405 | 259.355 | 50.5 | not resolved | 95.5% | 2 | 3143 | 3.14 / 0.19 |

- **Columns.**
  - U = distinct experts touched. Δ = p50(V0) − p50(V0-oracle). "Resolved" means Δ is larger
    than V0-oracle's p95 − p50 (the H1 rule).
  - GEMM share = (gemm1 + gemm2) ÷ the sum of all stage medians, V0.
  - The derived columns are V0 p50 divided by formula quantities, as in 1A: weight bytes =
    U × 99.6 MB (each touched weight read once), FLOPs = 6·T·k·H·I. Neither is a
    hardware-counter measurement.
  - Host enqueue = host wall time to issue one iteration. It overlaps GPU work, so it is not
    part of the p50.
- **H1: refuted** (`docs/moe/HYPOTHESES.md`). Making the routing host-visible costs about
  20–28 µs for T ≤ 256. The largest share in a resolved row at T ≤ 16 is 1.25%, against the
  10% threshold. The stage breakdown agrees independently: `routing_visible` is
  0.011–0.019 ms in V0 against 0.002–0.003 ms in V0-oracle. From T = 1024 on, Δ is lost in
  run-to-run spread (it is even negative for zipf, T = 4096).
- **Where the time goes.** The expert GEMMs are 93–99% of stage time in every row.
  - **Small T is weight-streaming.** At T ≤ 16 the derived weight bandwidth is 190–244 GB/s,
    59–76% of the 320 GB/s spec, while derived compute is ≤ 1.52 TFLOP/s.
  - **Large T is compute.** At T = 4096 the layer runs at a derived 3.1–3.3 TFLOP/s, and the
    routing skew matters little: same4 touches 4 experts and uniform 32, yet their times are
    within 4% of each other, and all three routings are within 7%.
- **Accuracy.** V0 and V0-oracle are bitwise identical in every row. Against the CPU layer
  (T ≤ 64; larger T is not cross-checked by design): max abs ≤ 2.0e-6, normwise rel ≤ 5.4e-7.
- **Timing spread.** CV 0.1–12.6%. The widest rows are the 4-expert ones at small T
  (same4 T = 16: CV 12.6%, p95 0.38 ms above p50).
- **What this means for V1 / V2.** Removing the host sync alone can recover at most the
  ~20–28 µs measured here. Any real speedup has to come from the expert GEMMs.

## GPT-OSS MoE layer on GPU (MoE track, Milestone 1B): V1 vs V0, H2

- **What was run.** The same layer and grid as the H1 run, with a third variant:
  - **V1:** the expert GEMMs are one launch per projection of our own grouped GEMM, which reads
    the expert offsets on the device (no D2H copy, no sync). Every other kernel is V0's
    (D-MoE-22).
- **Machine.** Colab, Tesla T4 (sm_75, 40 SMs, 320 GB/s spec), driver / runtime API 13000.
  Clocks not lockable. Observed before the sweep: 1590 MHz SM / 5000 MHz memory, 79 °C,
  49.9 W. After: 1590 / 5000 MHz, 76 °C, 47.3 W.
- **Command.** `bench_moe_cuda --stages --sha fc3e223 --csv bench_moe_cuda_v1.csv`
  (`colab/README.md`, "MoE study, V1"). V0, V0-oracle and V1 interleaved, 200 iterations after
  20 warm-up, L2 scrubbed. The stage breakdown runs each variant back-to-back (30 runs, median
  of the last 25 per stage).
- **Correctness gate.** `moe_cuda_test` 131/131 at `fc3e223` (the 92 earlier checks plus 39 V1
  checks). The one compute-sanitizer summary pasted reports 0 errors; the other two were not
  pasted.
- **Repeats.** One session. Compare timings only within it.
- **Raw data.** `docs/moe/data/bench_moe_cuda_v1_s1.csv` and
  `docs/moe/data/bench_moe_cuda_v1_s1_stdout.txt`.

| Routing | T | U | V0 p50 (ms) | V1 p50 (ms) | V0 / V1, interleaved | Spread (ms) | V0 / V1, back-to-back stage sums | V1 GEMM ms (V0 GEMM ms) |
|---|---|---|---|---|---|---|---|---|
| uniform | 1 | 4 | 1.89 | 4.44 | 0.43× | 0.13 | 0.42× | 4.41 (1.79) |
| zipf | 1 | 4 | 1.90 | 4.44 | 0.43× | 0.13 | 0.42× | 4.46 (1.80) |
| same4 | 1 | 4 | 1.90 | 4.55 | 0.42× | 0.03 | 0.42× | 4.47 (1.80) |
| uniform | 4 | 14 | 6.41 | 15.20 | 0.42× | 0.42 | 0.42× | 15.28 (6.28) |
| zipf | 4 | 9 | 4.04 | 10.11 | 0.40× | 0.18 | 0.41× | 9.87 (3.92) |
| same4 | 4 | 4 | 1.77 | 4.59 | 0.39× | 0.14 | 0.39× | 4.49 (1.67) |
| uniform | 16 | 27 | 11.59 | 27.98 | 0.41× | 0.34 | 0.41× | 28.17 (11.47) |
| zipf | 16 | 21 | 9.48 | 22.38 | 0.42× | 0.54 | 0.43× | 22.35 (9.56) |
| same4 | 16 | 4 | 2.39 | 5.20 | 0.46× | 0.28 | 0.58× | 4.73 (2.68) |
| **uniform** | **64** | 32 | 17.10 | 46.05 | **0.37×** | 3.19 | 0.71× | 34.93 (24.49) |
| **zipf** | **64** | 31 | 15.62 | 37.37 | **0.42×** | 2.52 | 0.54× | 33.19 (17.89) |
| same4 | 64 | 4 | 4.37 | 6.65 | 0.66× | 0.40 | 0.89× | 5.40 (4.72) |
| **uniform** | **256** | 32 | 26.51 | 47.98 | **0.55×** | 1.09 | 0.76× | 39.64 (29.95) |
| **zipf** | **256** | 32 | 27.41 | 51.83 | **0.53×** | 1.67 | 0.70× | 44.33 (30.68) |
| same4 | 256 | 4 | 15.98 | 25.03 | 0.64× | 0.72 | 0.80× | 21.02 (16.50) |
| uniform | 1024 | 32 | 81.71 | 109.02 | 0.75× | 1.00 | 0.84× | 99.25 (83.10) |
| zipf | 1024 | 32 | 76.47 | 108.73 | 0.70× | 1.64 | 0.77× | 101.21 (77.22) |
| same4 | 1024 | 4 | 64.46 | 95.45 | 0.68× | 0.99 | 0.82× | 84.70 (68.50) |
| uniform | 4096 | 32 | 271.22 | 383.18 | 0.71× | 2.88 | 0.73× | 367.40 (263.55) |
| zipf | 4096 | 32 | 287.93 | 380.26 | 0.76× | 4.04 | 0.78× | 367.43 (282.44) |
| same4 | 4096 | 4 | 276.72 | 359.57 | 0.77× | 3.17 | 0.81× | 338.06 (270.50) |

- **Columns.** Bold rows decide H2. Spread = the larger of V0's and V1's p95 − p50.
  "Back-to-back" = V0 stage sum ÷ V1 stage sum, from the stage runs, where each variant runs
  alone. GEMM ms = gemm1 + gemm2 stage medians.
- **H2 is refuted.** V1 is slower in every row: 0.37–0.77× interleaved, 0.39–0.89×
  back-to-back. See `docs/moe/HYPOTHESES.md` H2.
- **V1's time follows padded tiles, not rows** (derived, not profiled). The kernel computes
  every row of a 64-row tile. For same4, computed rows stay at 256 from T = 1 to T = 64, and
  V1's GEMM time stays at 4.5–5.4 ms while V0's grows from 1.8 to 4.7 ms. Over computed rows V1
  runs at 2.4–2.9 TFLOP/s; over real rows at T = 1 that is 0.04 TFLOP/s.
- **Without padding, V1 is ~80% of cuBLAS.** same4 at T ≥ 256: 2.4 TFLOP/s against
  3.0–3.1 TFLOP/s for V0's cuBLAS calls (derived, 6·rows·H·I ÷ GEMM stage time).
- **Accuracy.** V1 vs the CPU layer (T ≤ 64): max abs ≤ 5.7e-6, normwise rel ≤ 1.6e-6 (V0:
  ≤ 2.0e-6 and ≤ 5.3e-7). V1 vs V0 normwise rel ≤ 1.7e-6 at every T. V1's sequential FMA order
  differs from cuBLAS's, as expected. In one row (same4, T = 4096) V1 equals V0 bitwise; the
  likeliest reason is that cuBLAS picks a kernel with the same per-output order there. Not
  verified.
- **Measurement caveat (D-MoE-23).** Interleaving three variants made p50s order-sensitive at
  T = 16–1024: V0's p50 is up to 31% below its back-to-back stage sum, V1's up to 31% above,
  and V0-oracle is slower than V0 by up to 7.9 ms. At T ≤ 4 and T = 4096 the two methods agree
  within 3%. In the H1 run (two variants) they agreed within 2% everywhere. The H2 verdict holds
  under both methods. The V0-oracle numbers here are not a second H1 session.
- **What this means next.** V1 needs a small-M path that reads each expert's weights once for
  its few rows, before any further tuning of the large-M tile.


## GPT-OSS MoE layer on GPU (MoE track, Milestone 1B): V1 with the small-M path vs V0, H2b

- **What was run.** The same layer and grid as the H1 and H2 runs, with V1 now the hybrid of
  D-MoE-24: experts with 1–32 rows go to a weight-streaming kernel (`small_m_gemm`), larger
  experts to the H2 tiled kernel. A second run compares V1 with `V1-tiled` (the H2 kernel for
  every expert) to isolate the small-M path.
- **Machine.** Colab, Tesla T4 (sm_75, 40 SMs, 320 GB/s spec), driver 580.82.07, CUDA 13.0.
  Clocks not lockable. Observed before the sweep: 1590 MHz SM / 5000 MHz memory, 77 °C,
  42.6 W. After: 1590 / 5000 MHz, 76 °C, 42.2 W.
- **Commands** (`colab/README.md`, "MoE study, V1 small-M path (H2b)"), both at sha `ab8e374`,
  200 iterations after 20 warm-up, L2 scrubbed, exactly two variants interleaved (D-MoE-23):
  - `bench_moe_cuda --variants V0,V1 --stages` decides H2b.
  - `bench_moe_cuda --variants V1-tiled,V1 --stages` is the attribution run (only its CSV was
    kept).
- **Correctness gate.** `moe_cuda_test` 177/177 at `ab8e374`. memcheck, racecheck and synccheck
  each report 0 errors.
- **Repeats.** One session. Compare timings only within it.
- **Raw data.** `docs/moe/data/bench_moe_cuda_v1sm_s1.csv`,
  `docs/moe/data/bench_moe_cuda_v1sm_s1_stdout.txt` and
  `docs/moe/data/bench_moe_cuda_v1sm_attr_s1.csv`.

| Routing | T | U | V0 p50 (ms) | V1 p50 (ms) | V0 / V1, interleaved | V1 − V0 (ms) | Spread (ms) | V0 / V1, back-to-back stage sums | V1 GEMM ms (V0 GEMM ms) | V1-tiled / V1 (attribution run) |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | **1** | 4 | 1.81 | 2.03 | **0.89×** | +0.21 | 0.15 | 0.91× | 1.94 (1.74) | 1.82× |
| zipf | **1** | 4 | 1.82 | 2.05 | **0.89×** | +0.23 | 0.19 | 0.89× | 1.96 (1.73) | 1.82× |
| same4 | **1** | 4 | 1.82 | 2.04 | **0.89×** | +0.22 | 0.62 | 0.90× | 1.95 (1.73) | 1.85× |
| uniform | **4** | 14 | 6.13 | 6.54 | **0.94×** | +0.40 | 0.10 | 0.94× | 6.43 (6.05) | 1.93× |
| zipf | **4** | 9 | 3.90 | 4.43 | **0.88×** | +0.53 | 0.09 | 0.89× | 4.35 (3.83) | 1.93× |
| same4 | **4** | 4 | 1.73 | 2.16 | **0.80×** | +0.43 | 0.19 | 0.81× | 2.06 (1.65) | 1.85× |
| uniform | **16** | 27 | 11.33 | 12.54 | **0.90×** | +1.21 | 0.06 | 0.91× | 12.32 (11.23) | 2.00× |
| zipf | **16** | 21 | 9.13 | 10.69 | **0.85×** | +1.56 | 0.15 | 0.87× | 10.46 (9.10) | 1.84× |
| same4 | **16** | 4 | 2.09 | 4.33 | **0.48×** | +2.24 | 0.07 | 0.51× | 4.11 (2.02) | 0.98× |
| uniform | 64 | 32 | 15.28 | 23.25 | 0.66× | +7.97 | 0.48 | 0.91× | 20.91 (18.85) | 1.40× |
| zipf | 64 | 31 | 14.49 | 20.84 | 0.70× | +6.35 | 0.52 | 0.77× | 19.72 (15.20) | 1.42× |
| same4 | 64 | 4 | 3.72 | 5.73 | 0.65× | +2.00 | 0.10 | 0.85× | 5.08 (4.25) | 0.99× |
| uniform | 256 | 32 | 22.00 | 55.05 | 0.40× | +33.05 | 0.86 | 0.55× | 49.08 (26.82) | 0.67× |
| zipf | 256 | 32 | 24.36 | 45.75 | 0.53× | +21.40 | 0.99 | 0.66× | 41.26 (27.12) | 0.93× |
| same4 | 256 | 4 | 13.95 | 21.02 | 0.66× | +7.07 | 0.90 | 0.78× | 18.85 (14.50) | 1.00× |
| uniform | 1024 | 32 | 70.70 | 96.19 | 0.74× | +25.48 | 1.71 | 0.83× | 88.17 (72.82) | 1.01× |
| zipf | 1024 | 32 | 67.45 | 100.50 | 0.67× | +33.05 | 1.22 | 0.75× | 93.14 (68.88) | 0.96× |
| same4 | 1024 | 4 | 56.45 | 86.09 | 0.66× | +29.63 | 1.14 | 0.81× | 75.44 (60.12) | 1.00× |
| uniform | 4096 | 32 | 239.41 | 340.36 | 0.70× | +100.95 | 2.27 | 0.72× | 326.18 (230.89) | 1.00× |
| zipf | 4096 | 32 | 254.31 | 338.89 | 0.75× | +84.58 | 2.76 | 0.78× | 321.49 (246.91) | 1.00× |
| same4 | 4096 | 4 | 243.09 | 319.02 | 0.76× | +75.93 | 3.18 | 0.79× | 303.11 (236.16) | 1.00× |

- **Columns.** Bold rows decide H2b. Spread = the larger of V0's and V1's p95 − p50.
  "Back-to-back" = V0 stage sum ÷ V1 stage sum. GEMM ms = gemm1 + gemm2 stage medians. The last
  column is p50(V1-tiled) ÷ p50(V1) from the second run; above 1 means the small-M path helped.
- **H2b is refuted.** V1 is slower than V0 in all 9 decision rows (0.48–0.94×) and in every
  other row. See `docs/moe/HYPOTHESES.md` H2b.
- **The small-M path removed the padding cost.** Against V1-tiled it is 1.8–2.0× faster at
  T ≤ 16 wherever experts have ≤ 8 rows, and 1.4× at T = 64 uniform / zipf (~8 rows per
  expert). Rows with > 32 rows per expert run the same tiled kernel, and the two variants tie
  (0.96–1.01×).
- **What remains is weight-read speed** (derived: bytes ÷ stage time, not profiled). At T = 1:

  | Stage | Weights read (4 experts) | V0, cuBLAS | V1, small-M kernel |
  |---|---|---|---|
  | gemm1 | 265 MB | 1.06 ms ≈ 250 GB/s (78% of spec) | 1.23 ms ≈ 217 GB/s (68%) |
  | gemm2 | 133 MB | 0.68 ms ≈ 196 GB/s (61%) | 0.71 ms ≈ 186 GB/s (58%) |

  The sync V1 removes is small on the GPU: the routing-visible stage drops from 0.013 to
  0.002 ms. Host enqueue drops from 0.42 to 0.06 ms at T = 1, but that is CPU time the GPU
  work hides.
- **Experts with 9–32 rows reread the weights** (derived). The kernel keeps 8 rows of
  accumulators, so an expert with m rows reads its weights ⌈m/8⌉ times:
  - same4, T = 16 (16 rows per expert, 2 passes): V1's GEMM time is 2.0× V0's and ties
    V1-tiled (0.98×).
  - uniform, T = 256 (~32 rows per expert, up to 4 passes): 0.40× V0, and 0.67× V1-tiled.
  - So the threshold of 32 (an estimate in D-MoE-24) is too high for this kernel.
- **Accuracy.** V1 vs the CPU layer (T ≤ 64): max abs ≤ 4.9e-6, normwise rel ≤ 1.4e-6 (V0:
  ≤ 2.0e-6 and ≤ 5.3e-7). V1 vs V0 normwise rel ≤ 1.7e-6 at every T. At same4, T = 4096,
  V1 equals V0 bitwise again.
- **Measurement finding: two variants do not remove the order effect.** D-MoE-23 proposed
  interleaving exactly two variants. At T ≤ 16 and T = 4096 each variant's p50 is within about 3% of
  its back-to-back stage sum. At T = 64–1024, V0's p50 is 6–20% below its stage sum and V1's
  is 4–11% above, so the interleaved V0 / V1 ratio is lower than the back-to-back one
  (e.g. uniform T = 64: 0.66× vs 0.91×). V0 comes out faster when it alternates with a slower
  variant; the H1 run, whose two variants had nearly equal length, agreed within 2%. The cause
  is not established. The H2b verdict uses only T ≤ 16, where the two methods agree.
- **What this means next.** Two separate, measurable steps, neither started:
  - Lower the small-M threshold to 8 (one pass over the weights); the same4 T = 16 and
    T = 256 rows say rows 9–32 belong on the tiled kernel or on a wider small-M kernel.
  - Make the streaming kernel read weights at least as fast as cuBLAS at T ≤ 4 (more loads in
    flight per thread; better SM balance: gemm2 at T = 1 is 92 working blocks on 40 SMs). Without
    that, V1 cannot beat V0 at small T, because the sync it removes is worth ~0.01 ms.

## GPT-OSS MoE layer on GPU (MoE track, Milestone 1B): small-M threshold 8 vs 32, H2c

- **What was run.** The same layer and grid as the H2b run, at sha `e1fce85`. `V1` now sends
  experts with 1–8 rows to the streaming kernel; `V1-sm32` is the previous V1, threshold 32
  (D-MoE-26). Everything else is identical.
- **Machine.** Colab, Tesla T4 (sm_75, 40 SMs, 320 GB/s spec), driver 580.82.07, CUDA 13.0.
  Clocks not lockable. Before the H2c run: 1590 MHz SM / 5000 MHz memory, 76 °C, 41.7 W. After
  it: 76 °C, 42.2 W. After the V0 run: 75 °C, 42.9 W, same clocks.
- **Commands** (`colab/README.md`, "MoE study, small-M threshold 8 (H2c)"), 200 iterations after
  20 warm-up, L2 scrubbed:
  - `bench_moe_cuda --variants V1-sm32,V1 --stages` decides H2c.
  - `bench_moe_cuda --variants V0,V1 --stages` shows where V1 stands against V0.
- **Correctness gate.** `moe_cuda_test` 213/213 at `e1fce85`. memcheck, racecheck and synccheck
  each report 0 errors.
- **Repeats.** One session. Compare timings only within it.
- **Raw data.** `docs/moe/data/bench_moe_cuda_sm8_s1.csv`, `bench_moe_cuda_sm8_v0_s1.csv`, and
  the matching `_stdout.txt` files.

**V1-sm32 vs V1 (decides H2c).** Above 1 means threshold 8 is faster.

| Routing | T | U | V1-sm32 p50 (ms) | V1 p50 (ms) | V1-sm32 / V1, interleaved | V1 − V1-sm32 (ms) | Spread (ms) | Back-to-back stage sums | V1 GEMM ms (V1-sm32) |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 1 | 4 | 2.02 | 2.02 | 1.00× | +0.00 | 0.99 | 1.01× | 1.94 (1.96) |
| zipf | 1 | 4 | 2.02 | 2.02 | 1.00× | -0.00 | 0.99 | 1.00× | 1.95 (1.95) |
| same4 | 1 | 4 | 2.02 | 2.02 | 1.00× | +0.00 | 0.97 | 1.00× | 1.95 (1.94) |
| uniform | 4 | 14 | 6.57 | 6.57 | 1.00× | -0.00 | 0.03 | 1.00× | 6.49 (6.49) |
| zipf | 4 | 9 | 4.39 | 4.39 | 1.00× | +0.00 | 0.30 | 1.00× | 4.32 (4.33) |
| same4 | 4 | 4 | 2.10 | 2.10 | 1.00× | -0.00 | 0.97 | 1.00× | 2.03 (2.02) |
| uniform | 16 | 27 | 12.72 | 12.72 | 1.00× | +0.00 | 0.19 | 1.00× | 12.78 (12.78) |
| zipf | 16 | 21 | 10.79 | 11.44 | **0.94×** | +0.65 | 0.19 | 0.97× | 11.17 (10.81) |
| same4 | 16 | 4 | 4.36 | 4.30 | 1.01× | -0.06 | 0.07 | 0.95× | 4.34 (4.13) |
| uniform | 64 | 32 | 21.97 | 22.68 | **0.97×** | +0.71 | 0.25 | 0.93× | 22.97 (21.35) |
| zipf | 64 | 31 | 20.70 | 18.76 | 1.10× | -1.93 | 0.41 | 1.03× | 19.39 (19.92) |
| same4 | 64 | 4 | 5.19 | 5.19 | 1.00× | +0.00 | 0.08 | 1.00× | 4.99 (4.99) |
| uniform | 256 | 32 | 52.79 | 34.91 | **1.51×** | -17.88 | 0.76 | 1.32× | 37.34 (49.61) |
| zipf | 256 | 32 | 44.31 | 38.60 | 1.15× | -5.71 | 0.71 | 1.06× | 39.43 (41.75) |
| same4 | 256 | 4 | 19.91 | 19.91 | 1.00× | -0.00 | 0.23 | 0.99× | 18.97 (18.86) |
| uniform | 1024 | 32 | 95.19 | 95.20 | 1.00× | +0.01 | 0.74 | 1.00× | 92.89 (92.97) |
| zipf | 1024 | 32 | 101.01 | 97.08 | 1.04× | -3.93 | 1.01 | 1.03× | 94.60 (97.67) |
| same4 | 1024 | 4 | 82.38 | 82.27 | 1.00× | -0.11 | 0.52 | 1.00× | 79.58 (79.71) |
| uniform | 4096 | 32 | 355.45 | 355.46 | 1.00× | +0.00 | 1.16 | 1.00× | 344.03 (343.69) |
| zipf | 4096 | 32 | 351.30 | 352.24 | 1.00× | +0.93 | 2.12 | 1.00× | 340.33 (340.15) |
| same4 | 4096 | 4 | 328.59 | 328.58 | 1.00× | -0.01 | 1.12 | 1.00× | 316.55 (316.73) |

- **Columns.** Spread = the larger of the two variants' p95 − p50. Bold rows settle the verdict.
- **H2c is refuted.** uniform T = 256 passes (1.51×, needed 1.2×), but zipf T = 16 (0.94×) and
  uniform T = 64 (0.97×) are slower by more than their spread, and the rule allowed no such
  row. The back-to-back sums agree on all three: 1.32×, 0.97×, 0.93×.
- **For 9–16 rows per expert, two streaming passes match or beat the tiled kernel.** In the
  uniform T = 64 routing (rebuilt on the host from the benchmark's generator and seed), 14 of 32
  experts have 9–12 rows and none has more, so those are the only experts the change moved. At
  exactly 16 rows (same4, T = 16) the interleaved p50s tie (1.01×, inside the spread) and the
  stage sums favour streaming (0.95×).
- **Above that, the tiled kernel wins**, which is where the T = 256 gain comes from.
- **Order effect.** It is smaller than against V0 but not gone: at T = 16–256, where the
  variants differ, V1's p50 is up to 8% below its stage sum and V1-sm32's up to 5% above. The
  uniform T = 256 speedup is therefore 1.3–1.5×, not a settled 1.5×.

**V0 vs V1 (reported, does not decide H2c).** Above 1 would mean V1 is faster.

| Routing | T | U | V0 p50 (ms) | V1 p50 (ms) | V0 / V1, interleaved | V1 − V0 (ms) | Spread (ms) | Back-to-back stage sums | V1 GEMM ms (V0) |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 1 | 4 | 1.80 | 2.00 | 0.90× | +0.20 | 1.01 | 0.90× | 1.94 (1.73) |
| zipf | 1 | 4 | 1.80 | 2.01 | 0.90× | +0.20 | 0.92 | 0.90× | 1.93 (1.73) |
| same4 | 1 | 4 | 1.81 | 1.99 | 0.91× | +0.19 | 0.63 | 0.91× | 1.91 (1.73) |
| uniform | 4 | 14 | 6.09 | 6.44 | 0.95× | +0.35 | 0.02 | 0.94× | 6.37 (6.00) |
| zipf | 4 | 9 | 3.88 | 4.35 | 0.89× | +0.47 | 0.02 | 0.90× | 4.25 (3.81) |
| same4 | 4 | 4 | 1.72 | 2.12 | 0.81× | +0.40 | 0.95 | 0.81× | 2.05 (1.64) |
| uniform | 16 | 27 | 11.33 | 12.52 | 0.90× | +1.19 | 0.15 | 0.91× | 12.42 (11.27) |
| zipf | 16 | 21 | 9.20 | 11.61 | 0.79× | +2.41 | 0.24 | 0.82× | 11.32 (9.23) |
| same4 | 16 | 4 | 2.20 | 4.71 | 0.47× | +2.51 | 0.51 | 0.54× | 4.45 (2.31) |
| uniform | 64 | 32 | 16.63 | 28.31 | 0.59× | +11.68 | 1.54 | 0.98× | 23.79 (23.20) |
| zipf | 64 | 31 | 15.16 | 21.09 | 0.72× | +5.92 | 1.10 | 0.87× | 19.48 (16.93) |
| same4 | 64 | 4 | 3.73 | 5.75 | 0.65× | +2.01 | 0.19 | 0.85× | 5.07 (4.23) |
| uniform | 256 | 32 | 24.28 | 41.69 | 0.58× | +17.41 | 1.04 | 0.76× | 36.34 (27.27) |
| zipf | 256 | 32 | 25.96 | 44.15 | 0.59× | +18.19 | 0.84 | 0.74× | 39.13 (28.84) |
| same4 | 256 | 4 | 14.71 | 22.19 | 0.66× | +7.48 | 0.74 | 0.81× | 19.17 (15.42) |
| uniform | 1024 | 32 | 74.55 | 101.36 | 0.74× | +26.81 | 1.51 | 0.85× | 92.51 (77.94) |
| zipf | 1024 | 32 | 71.27 | 102.09 | 0.70× | +30.82 | 1.71 | 0.77× | 94.52 (71.96) |
| same4 | 1024 | 4 | 59.73 | 90.04 | 0.66× | +30.30 | 1.00 | 0.81× | 79.16 (63.16) |
| uniform | 4096 | 32 | 251.45 | 357.04 | 0.70× | +105.59 | 1.88 | 0.72× | 343.33 (243.50) |
| zipf | 4096 | 32 | 268.43 | 355.96 | 0.75× | +87.53 | 1.39 | 0.77× | 340.54 (259.83) |
| same4 | 4096 | 4 | 256.46 | 336.37 | 0.76× | +79.92 | 1.42 | 0.80× | 316.22 (251.60) |

- **V1 is still slower than V0 in all 21 rows**, by both methods: 0.47–0.95× interleaved,
  0.54–0.98× back-to-back.
- **The two methods disagree most at uniform T = 64** (0.59× vs 0.98×): V0's p50 is 29% below
  its stage sum and V1's 18% above. The cause is still not established (D-MoE-25), so ratios
  against V0 at T = 64–1024 need both columns.
- **Accuracy.** V1 vs the CPU layer (T ≤ 64): max abs ≤ 5.1e-6, normwise rel ≤ 1.4e-6. V1 vs V0
  normwise rel ≤ 1.8e-6 at every T.

## GPT-OSS MoE layer on GPU (MoE track, Milestone 1B): small-M threshold 16 vs 8 and 32, H2d

- **What was run.** The same layer and grid as the H2c run, at sha `02bf243`. `V1` now sends
  experts with 1–16 rows to the streaming kernel; `V1-sm8` and `V1-sm32` are V1 at thresholds 8
  and 32 (D-MoE-28). Everything else is identical.
- **Machine.** Colab, Tesla T4 (sm_75, 40 SMs, 320 GB/s spec), driver 580.82.07, CUDA 13.0.
  Clocks not lockable. Before and after both runs: 1590 MHz SM / 5000 MHz memory, 76 °C,
  45.2–45.8 W.
- **Commands** (`colab/README.md`, "MoE study, small-M threshold 16 (H2d)"), 200 iterations after
  20 warm-up, L2 scrubbed. Both decide H2d:
  - `bench_moe_cuda --variants V1-sm32,V1 --stages`
  - `bench_moe_cuda --variants V1-sm8,V1 --stages`
- **Correctness gate.** `moe_cuda_test` 253/253 at `02bf243`. memcheck, racecheck and synccheck
  each report 0 errors.
- **Repeats.** One session. Compare timings only within one run (see "Run-to-run" below).
- **Raw data.** `docs/moe/data/bench_moe_cuda_sm16_vs32_s1.csv`, `bench_moe_cuda_sm16_vs8_s1.csv`,
  and the matching `_stdout.txt` files.

**V1-sm32 vs V1.** Above 1 means threshold 16 is faster than 32.

| Routing | T | U | V1-sm32 p50 (ms) | V1 p50 (ms) | V1-sm32 / V1, interleaved | V1 − V1-sm32 (ms) | Spread (ms) | Back-to-back stage sums | V1 GEMM ms (V1-sm32) |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 1 | 4 | 2.10 | 2.10 | 1.00× | -0.00 | 0.50 | 1.01× | 2.03 (2.05) |
| zipf | 1 | 4 | 2.12 | 2.12 | 1.00× | -0.00 | 0.54 | 1.01× | 2.03 (2.06) |
| same4 | 1 | 4 | 2.12 | 2.12 | 1.00× | -0.00 | 0.88 | 0.99× | 2.05 (2.02) |
| uniform | 4 | 14 | 6.90 | 6.90 | 1.00× | +0.00 | 0.07 | 1.00× | 6.85 (6.87) |
| zipf | 4 | 9 | 4.62 | 4.62 | 1.00× | -0.00 | 0.11 | 1.00× | 4.54 (4.54) |
| same4 | 4 | 4 | 2.20 | 2.20 | 1.00× | +0.00 | 0.88 | 1.00× | 2.11 (2.12) |
| uniform | 16 | 27 | 13.38 | 13.38 | 1.00× | +0.00 | 0.09 | 1.00× | 13.12 (13.13) |
| zipf | 16 | 21 | 11.22 | 11.21 | 1.00× | -0.01 | 0.13 | 1.00× | 11.13 (11.11) |
| same4 | 16 | 4 | 4.37 | 4.37 | 1.00× | -0.00 | 0.06 | 1.01× | 4.23 (4.28) |
| uniform | 64 | 32 | 22.63 | 22.66 | 1.00× | +0.03 | 0.23 | 1.00× | 22.61 (22.51) |
| zipf | 64 | 31 | 21.05 | 19.96 | 1.05× | -1.10 | 0.25 | 1.05× | 19.85 (20.82) |
| same4 | 64 | 4 | 5.73 | 5.73 | 1.00× | +0.00 | 0.10 | 1.00× | 5.52 (5.52) |
| uniform | 256 | 32 | 57.33 | 40.25 | **1.42×** | -17.08 | 0.79 | 1.34× | 40.27 (54.27) |
| zipf | 256 | 32 | 47.51 | 42.01 | 1.13× | -5.51 | 0.65 | 1.09× | 41.44 (45.35) |
| same4 | 256 | 4 | 22.37 | 22.20 | 1.01× | -0.18 | 0.43 | 1.00× | 21.43 (21.39) |
| uniform | 1024 | 32 | 103.38 | 103.38 | 1.00× | +0.00 | 0.82 | 1.00× | 100.52 (100.50) |
| zipf | 1024 | 32 | 109.44 | 105.25 | 1.04× | -4.19 | 1.57 | 1.03× | 103.83 (106.52) |
| same4 | 1024 | 4 | 89.22 | 89.23 | 1.00× | +0.01 | 0.97 | 1.00× | 85.74 (85.70) |
| uniform | 4096 | 32 | 385.22 | 385.27 | 1.00× | +0.05 | 1.76 | 1.00× | 374.46 (374.68) |
| zipf | 4096 | 32 | 381.72 | 381.70 | 1.00× | -0.02 | 2.62 | 1.00× | 369.08 (367.59) |
| same4 | 4096 | 4 | 356.30 | 356.46 | 1.00× | +0.16 | 2.72 | 1.00× | 344.04 (343.44) |

**V1-sm8 vs V1.** Above 1 means threshold 16 is faster than 8.

| Routing | T | U | V1-sm8 p50 (ms) | V1 p50 (ms) | V1-sm8 / V1, interleaved | V1 − V1-sm8 (ms) | Spread (ms) | Back-to-back stage sums | V1 GEMM ms (V1-sm8) |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 1 | 4 | 2.05 | 2.05 | 1.00× | +0.00 | 0.27 | 1.00× | 1.99 (1.98) |
| zipf | 1 | 4 | 2.05 | 2.05 | 1.00× | +0.00 | 0.20 | 1.00× | 1.98 (1.97) |
| same4 | 1 | 4 | 2.06 | 2.06 | 1.00× | -0.00 | 0.09 | 1.00× | 1.98 (1.98) |
| uniform | 4 | 14 | 6.65 | 6.66 | 1.00× | +0.01 | 0.06 | 1.00× | 6.62 (6.62) |
| zipf | 4 | 9 | 4.49 | 4.49 | 1.00× | +0.00 | 0.06 | 1.00× | 4.40 (4.42) |
| same4 | 4 | 4 | 2.16 | 2.16 | 1.00× | -0.00 | 0.92 | 0.97× | 2.09 (2.03) |
| uniform | 16 | 27 | 13.04 | 13.04 | 1.00× | +0.00 | 0.17 | 1.00× | 13.02 (13.04) |
| zipf | 16 | 21 | 11.96 | 11.19 | **1.07×** | -0.77 | 0.08 | 1.05× | 11.10 (11.67) |
| same4 | 16 | 4 | 4.44 | 4.45 | 1.00× | +0.01 | 0.21 | 1.04× | 4.24 (4.42) |
| uniform | 64 | 32 | 23.02 | 22.15 | **1.04×** | -0.88 | 0.24 | 1.06× | 21.56 (22.91) |
| zipf | 64 | 31 | 18.96 | 19.52 | **0.97×** | +0.56 | 0.42 | 1.01× | 19.02 (19.17) |
| same4 | 64 | 4 | 5.12 | 5.15 | 0.99× | +0.03 | 0.07 | 1.00× | 4.91 (4.92) |
| uniform | 256 | 32 | 37.44 | 37.43 | 1.00× | -0.02 | 1.01 | 0.99× | 37.66 (37.44) |
| zipf | 256 | 32 | 41.67 | 41.04 | 1.02× | -0.63 | 0.92 | 1.05× | 39.68 (41.63) |
| same4 | 256 | 4 | 21.83 | 21.78 | 1.00× | -0.04 | 0.42 | 1.00× | 20.95 (20.93) |
| uniform | 1024 | 32 | 100.31 | 100.30 | 1.00× | -0.00 | 0.36 | 1.00× | 98.57 (98.55) |
| zipf | 1024 | 32 | 105.06 | 105.08 | 1.00× | +0.02 | 0.53 | 1.00× | 100.99 (101.07) |
| same4 | 1024 | 4 | 87.51 | 87.53 | 1.00× | +0.02 | 0.57 | 1.00× | 85.04 (85.23) |
| uniform | 4096 | 32 | 379.22 | 379.14 | 1.00× | -0.08 | 3.14 | 1.00× | 369.17 (370.55) |
| zipf | 4096 | 32 | 378.25 | 378.26 | 1.00× | +0.01 | 3.03 | 1.00× | 368.67 (368.73) |
| same4 | 4096 | 4 | 353.79 | 353.69 | 1.00× | -0.10 | 1.63 | 1.00× | 342.24 (342.63) |

- **Columns.** Spread = the larger of the two variants' p95 − p50. Bold rows settle the verdict.
- **H2d is refuted, by one row.** Threshold 16 keeps the uniform T = 256 gain over 32 (1.42×,
  needed 1.2×) and is faster than 8 at zipf T = 16 (1.07×) and uniform T = 64 (1.04×). But at zipf
  T = 64 it is 0.56 ms slower than 8 (0.97×), beyond the 0.42 ms spread, and the rule allowed no
  such row.
- **The two methods disagree on that row.** The three gains show up in both columns; the zipf
  T = 64 loss does not (0.97× interleaved, 1.01× back-to-back). So it may come from interleaving
  and not from the kernels, but the cause is not established, and interleaved p50 decides.
- **Threshold 16 is the best of the three tested.** Beyond the spread, it is slower than 32 in no
  row and faster in 4; against 8 it is faster in 2 rows (4–7%) and slower in 1 (3%).
- **Run-to-run.** V1 itself, same code and same session, has p50s up to 11% higher in the first
  run than in the second (same4 T = 64: 5.73 vs 5.15 ms; uniform T = 256: 40.25 vs 37.43 ms).
  Ratios across the two runs would be misleading.
- **No V0 in this session.** The last comparison with V0 is the H2c session's, at threshold 8: V1
  slower in all 21 rows.
- **Accuracy.** V1 vs the CPU layer (T ≤ 64): max abs ≤ 4.9e-6, normwise rel ≤ 1.4e-6. V1 vs
  V1-sm8 and V1-sm32: normwise rel ≤ 1.5e-6 at every T.

## GPT-OSS MoE layer on GPU (MoE track, Milestone 1B): weight-read diagnosis, H2e

- **What was run.** `bench_weight_read` at sha `af07fe7`: seven kernels that read the same expert
  weights, with one row per expert (the T = 1 case). It explains V1's small-M kernel and changes
  nothing in it. gemm1 weights are 66.4 MB per expert, gemm2 33.2 MB.
- **Machine.** Colab, Tesla T4 (sm_75, 40 SMs, 320 GB/s spec), CUDA 13.0. Clocks not lockable.
- **Commands** (`colab/README.md`, "MoE study, weight-read diagnosis (H2e)"). 200 iterations after 20
  warm-up, kernel order shuffled every iteration, L2 scrubbed. Then Nsight Compute 2025.3.1 with
  `--clock-control none`.
- **Correctness gate.** The benchmark times a shape only after its own checks on that shape pass, and
  all four cases were timed in both runs. **Not received yet:** the printed `--check` count,
  memcheck and racecheck results, the clocks before and after, and the ECC mode.
- **Repeats.** Two runs of the same commands. Run 1 decides; run 2 agrees on every rule.
- **Raw data.** `docs/moe/data/`: `bench_weight_read_s1_run1.csv`, `ncu_v0_s1_run1.txt`,
  `ncu_v1_s1_run1.txt`, `ncu_wr_s1_run1.txt`, and the same four for `run2`.

**All timings, run 1**, with run 2's p50 in the last column.

| Shape | Experts | Kernel | Blocks per SM | Shared memory (KB) | p50 (ms) | Spread (ms) | Weights read (GB/s) | Back-to-back p50 (ms) | Run 2 p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| gemm1 | 4 | A, read only | 4 | 0 | 0.991 | 0.002 | 268 | 0.992 | 0.992 |
| gemm1 | 4 | B, V1 | 1 | 40 | 1.171 | 0.027 | 227 | 1.180 | 1.187 |
| gemm1 | 4 | B-copy | 1 | 40 | 1.163 | 0.025 | 228 | 1.169 | 1.178 |
| gemm1 | 4 | C, no math | 1 | 40 | 1.104 | 0.012 | 240 | 1.102 | 1.112 |
| gemm1 | 4 | D2 | 2 | 28 | 1.061 | 0.008 | 250 | 1.060 | 1.067 |
| gemm1 | 4 | D4 | 4 | 14 | 1.069 | 0.008 | 248 | 1.067 | 1.077 |
| gemm1 | 4 | E, cuBLAS | – | – | 1.044 | 0.004 | 254 | 1.045 | 1.049 |
| gemm1 | 32 | A, read only | 4 | 0 | 7.824 | 0.005 | 271 | 7.823 | 7.820 |
| gemm1 | 32 | B, V1 | 1 | 40 | 8.760 | 0.041 | 242 | 8.831 | 8.882 |
| gemm1 | 32 | B-copy | 1 | 40 | 8.720 | 0.033 | 244 | 8.796 | 8.837 |
| gemm1 | 32 | C, no math | 1 | 40 | 8.384 | 0.026 | 253 | 8.375 | 8.433 |
| gemm1 | 32 | D2 | 2 | 28 | 7.968 | 0.019 | 266 | 7.967 | 7.979 |
| gemm1 | 32 | D4 | 4 | 14 | 7.935 | 0.008 | 268 | 7.936 | 7.938 |
| gemm1 | 32 | E, cuBLAS | – | – | 8.293 | 0.008 | 256 | 8.296 | 8.322 |
| gemm2 | 4 | A, read only | 4 | 0 | 0.504 | 0.002 | 263 | 0.504 | 0.505 |
| gemm2 | 4 | B, V1 | 1 | 40 | 0.689 | 0.004 | 193 | 0.699 | 0.700 |
| gemm2 | 4 | B-copy | 1 | 40 | 0.683 | 0.004 | 194 | 0.685 | 0.694 |
| gemm2 | 4 | C, no math | 1 | 40 | 0.634 | 0.002 | 209 | 0.633 | 0.641 |
| gemm2 | 4 | D2 | 2 | 28 | 0.612 | 0.002 | 217 | 0.610 | 0.618 |
| gemm2 | 4 | D4 | 4 | 14 | 0.521 | 0.002 | 254 | 0.521 | 0.523 |
| gemm2 | 4 | E, cuBLAS | – | – | 0.655 | 0.003 | 202 | 0.659 | 0.663 |
| gemm2 | 32 | A, read only | 4 | 0 | 3.923 | 0.003 | 271 | 3.923 | 3.917 |
| gemm2 | 32 | B, V1 | 1 | 40 | 4.638 | 0.015 | 229 | 4.672 | 4.747 |
| gemm2 | 32 | B-copy | 1 | 40 | 4.616 | 0.013 | 230 | 4.643 | 4.719 |
| gemm2 | 32 | C, no math | 1 | 40 | 4.412 | 0.010 | 241 | 4.400 | 4.461 |
| gemm2 | 32 | D2 | 2 | 28 | 4.139 | 0.004 | 256 | 4.136 | 4.153 |
| gemm2 | 32 | D4 | 4 | 14 | 4.028 | 0.005 | 264 | 4.028 | 4.030 |
| gemm2 | 32 | E, cuBLAS | – | – | 5.229 | 0.017 | 203 | 5.231 | 5.359 |

**Ratios of interleaved p50s.** The rules decide on the first column only.

| Ratio (run 1 / run 2) | gemm1, 4 experts (decides) | gemm1, 32 | gemm2, 4 | gemm2, 32 |
|---|---|---|---|---|
| B / B-copy (control) | 1.01 / 1.01× | 1.00 / 1.01× | 1.01 / 1.01× | 1.00 / 1.01× |
| Rule 1: B / A | 1.18 / 1.20× | 1.12 / 1.14× | 1.37 / 1.39× | 1.18 / 1.21× |
| Rule 2: C / best D | **1.04 / 1.04× (D2)** | 1.06 / 1.06× (D4) | 1.22 / 1.23× (D4) | 1.10 / 1.11× (D4) |
| Rule 3: B / C | 1.06 / 1.07× | 1.04 / 1.05× | 1.09 / 1.09× | 1.05 / 1.06× |
| B / E (cuBLAS) | 1.12 / 1.13× | 1.06 / 1.07× | 1.05 / 1.06× | 0.89 / 0.89× |
| E / A | 1.05 / 1.06× | 1.06 / 1.06× | 1.30 / 1.31× | 1.33 / 1.37× |

**The two GEMMs together.**

| gemm1 + gemm2, sum of p50s, ms (run 1 / run 2) | 4 experts | 32 experts |
|---|---|---|
| V1 | 1.86 / 1.89 | 13.40 / 13.63 |
| cuBLAS, as in V0 | 1.70 / 1.71 | 13.52 / 13.68 |
| A, the fastest read we could write | 1.50 / 1.50 | 11.75 / 11.74 |

**Profiler.** Each cell is run 1 / run 2.

| Kernel (run 1 / run 2) | Shape | DRAM bandwidth, % of peak | SM clock (GHz) | DRAM bytes / weight bytes | Average SM busy vs busiest SM | Active warps per SM (max 32) | Registers per thread |
|---|---|---|---|---|---|---|---|
| A, read only | gemm1 | 98 / 98% | 1.02 / 1.03 | 1.15 / 1.15× | 98 / 97% | 35 / 40 | 41 |
| C, no math | gemm1 | 90 / 90% | 1.53 / 1.54 | 1.17 / 1.17× | 92 / 92% | 8 / 8 | 56 |
| D2 | gemm1 | 93 / 93% | 1.53 / 1.53 | 1.16 / 1.16× | 89 / 88% | 16 / 16 | 56 |
| D4 | gemm1 | 93 / 93% | 1.53 / 1.52 | 1.17 / 1.17× | 89 / 89% | 31 / 31 | 56 |
| B-copy | gemm1 | 86 / 85% | 1.53 / 1.53 | 1.17 / 1.17× | 92 / 91% | 8 / 8 | 88 |
| V1 in the layer | gemm1 | 81 / 75% | 1.27 / 1.04 | 1.17 / 1.18× | 91 / 90% | 10 / 11 | 90 |
| cuBLAS in V0, one expert | gemm1 | 95 / 95% | 1.54 / 1.51 | 1.16 / 1.16× | 99 / 99% | 18 / 18 | 64 |
| V1 in the layer | gemm2 | 77 / 76% | 1.55 / 1.51 | 1.21 / 1.21× | 81 / 81% | 8 / 8 | 90 |
| cuBLAS in V0, one expert | gemm2 | 92 / 91% | 1.54 / 1.52 | 1.32 / 1.33× | 97 / 97% | 12 / 11 | 44 |

- **Columns.** Spread = p95 − p50. Weights read = weight bytes / p50. D2 and D4 are C with less shared
  memory, so 2 or 4 blocks fit per SM. "Average SM busy vs busiest SM" is
  `sm__cycles_active` avg / max: 100% means the work is spread evenly.
- **H2e is refuted.** More blocks per SM make the deciding row 1.04× faster in both runs; the rule
  needed 1.10×. With one block per SM, C already drives the memory at 90% of its peak.
- **cuBLAS is already close to the ceiling at T = 1.** Over both GEMMs with 4 experts, V1 takes
  1.86 ms, cuBLAS 1.70 ms and the fastest read 1.50 ms. So no kernel that reads all of these weights
  can beat cuBLAS by much more than 1.14× here.
- **V1's work is unevenly spread on gemm2.** Its average SM is busy 81% as long as the busiest one,
  against 97% for cuBLAS. With 4 experts V1 has 92 working blocks for 40 SMs. D4, which fits them all
  at once, is 1.22× faster than C, while D2 is only 1.04× faster. That fits uneven work better
  than too few reads in flight, but it was not tested separately.
- **V1 beats cuBLAS on gemm2 with 32 experts**: 4.64 vs 5.23 ms (1.13×; 1.13× in run 2). cuBLAS uses a
  matrix-vector kernel there and reads 1.32× the weight bytes from DRAM; V1 reads 1.21×.
  On gemm1 with 32 experts V1 is 1.06× slower, and the two GEMMs together are about even.
- **Every kernel reads more than the weights.** Even A reads 1.15× the weight bytes from DRAM. ECC is
  a likely cause, not confirmed.
- **Limits of the profiler numbers.** Counters come from 14–17 replays of each kernel at unlocked
  clocks. V1's gemm1 kernel was profiled at 1.04–1.27 GHz, not the usual 1.5, so its bandwidth is too
  low; use B-copy's. The more than 32 active warps shown for A is the same kind of artifact.

## GPT-OSS MoE layer on GPU (MoE track, Milestone 1B): 64-column blocks, H2f

- **What was run.** Sha `90ed9f7` (D-MoE-32), where V1's streaming kernel uses 64-column blocks at T ≤ 4.
  `bench_weight_read` times that kernel alone, at 64 columns (N) and 128 (B). `bench_moe_cuda` times
  the whole layer at both widths, as V1 and V1-wide.
- **Names.** In this section `V1` is today's `V1-narrow` and `V1-wide` is today's `V1` (D-MoE-34).
- **Machine.** Colab, Tesla T4 (sm_75, 40 SMs, 320 GB/s spec), driver 580.82.07, CUDA 13.0, ECC on.
  Clocks not lockable: between benchmarks the SM clock read 1545–1590 MHz, at 76–78 °C.
- **Commands** (`colab/README.md`, "MoE study, balancing the SMs (H2f)"). 200 iterations after 20
  warm-up, interleaved, L2 scrubbed. Then Nsight Compute 2025.3.1 with `--clock-control none`.
- **Correctness gate.** `moe_cuda_test` 375 / 375 and `bench_weight_read --check` 32 / 32. Memcheck and
  racecheck report 0 errors on both programs, and synccheck 0 on `moe_cuda_test`.
- **Repeats.** One run, which decides.
- **Raw data.** `docs/moe/data/`: `bench_weight_read_h2f_s1.csv`, `bench_moe_cuda_h2f_wide_s1.csv`,
  `bench_moe_cuda_h2f_v0_s1.csv`, `ncu_v1_h2f_s1.txt`, `ncu_v1wide_h2f_s1.txt`, `h2f_s1_stdout.txt`.

**Rule 1, the kernel alone.** 4 experts, gemm1 + gemm2: 1.933 ms at 128 columns, 1.865 ms at 64. That is
**1.037×**, and the rule needed 1.05×. The difference is 0.069 ms, the two spreads added are 0.017 ms.

| Ratio of interleaved p50s | **Sum, 4 experts (decides)** | gemm1, 4 | gemm2, 4 | Sum, 32 | gemm1, 32 | gemm2, 32 |
|---|---|---|---|---|---|---|
| **B / N (64 columns)** | **1.037×** | 1.001× | 1.104× | 0.966× | 0.953× | 0.991× |
| B-copy / N | 1.036× | 1.001× | 1.102× | 0.966× | 0.954× | 0.991× |
| B / B-copy (control) | 1.001× | 1.000× | 1.002× | 1.000× | 0.999× | 1.001× |
| E / N (cuBLAS against 64 columns) | 0.929× | 0.868× | 1.045× | 0.950× | 0.859× | 1.130× |
| E / B (cuBLAS against 128 columns) | 0.896× | 0.867× | 0.947× | 0.983× | 0.901× | 1.139× |

**Rule 2, the whole layer.** V1 is slower than V1-wide beyond the spread in **one of the six** deciding
rows (T = 1 and 4); the rule allowed none.

| Routing | T | Experts | V1-wide p50 (ms) | V1 p50 (ms) | V1-wide / V1 | V1 − V1-wide (ms) | Spread (ms) | Slower beyond the spread? |
|---|---|---|---|---|---|---|---|---|
| uniform | 1 | 4 | 1.987 | 1.918 | 1.036× | -0.068 | 0.947 | no |
| zipf | 1 | 4 | 1.972 | 1.906 | 1.035× | -0.066 | 0.959 | no |
| same4 | 1 | 4 | 1.976 | 1.908 | 1.036× | -0.069 | 0.951 | no |
| uniform | 4 | 14 | 6.331 | 6.461 | 0.980× | +0.130 | 0.050 | **yes, fails rule 2** |
| zipf | 4 | 9 | 4.264 | 4.284 | 0.995× | +0.021 | 0.024 | no |
| same4 | 4 | 4 | 2.052 | 1.981 | 1.036× | -0.072 | 0.174 | no |
| uniform | 16 | 27 | 12.060 | 12.060 | 1.000× | 0.000 | 0.084 | identical code |
| zipf | 16 | 21 | 10.392 | 10.398 | 0.999× | +0.006 | 0.081 | identical code |
| same4 | 16 | 4 | 4.101 | 4.100 | 1.000× | -0.001 | 0.046 | identical code |

**The two expert GEMMs inside the layer** (medians from separate instrumented runs, V1-wide → V1).

| Routing | T | gemm1: V1-wide → V1 (ms) | gemm2: V1-wide → V1 (ms) |
|---|---|---|---|
| uniform | 1 | 1.204 → 1.209 (+0.4%) | 0.705 → 0.642 (-8.9%) |
| zipf | 1 | 1.199 → 1.208 (+0.8%) | 0.700 → 0.637 (-9.0%) |
| same4 | 1 | 1.200 → 1.210 (+0.8%) | 0.702 → 0.642 (-8.5%) |
| uniform | 4 | 3.985 → 4.309 (+8.1%) | 2.212 → 2.178 (-1.5%) |
| zipf | 4 | 2.687 → 2.795 (+4.0%) | 1.472 → 1.457 (-1.0%) |
| same4 | 4 | 1.229 → 1.245 (+1.3%) | 0.721 → 0.666 (-7.6%) |

**V0 against V1, same session** (does not decide).

| Routing | T | Experts | V0 p50 (ms) | V1 p50 (ms) | V0 / V1 | V1 − V0 (ms) | Spread (ms) |
|---|---|---|---|---|---|---|---|
| uniform | 1 | 4 | 1.823 | 1.948 | 0.936× | +0.125 | 0.781 |
| zipf | 1 | 4 | 1.823 | 1.949 | 0.935× | +0.126 | 0.783 |
| same4 | 1 | 4 | 1.823 | 1.950 | 0.935× | +0.127 | 0.783 |
| uniform | 4 | 14 | 6.136 | 6.613 | 0.928× | +0.478 | 0.049 |
| zipf | 4 | 9 | 3.916 | 4.432 | 0.883× | +0.516 | 0.101 |
| same4 | 4 | 4 | 1.737 | 2.062 | 0.842× | +0.325 | 0.331 |
| uniform | 16 | 27 | 11.287 | 12.269 | 0.920× | +0.982 | 0.104 |
| zipf | 16 | 21 | 9.080 | 10.467 | 0.867× | +1.387 | 0.085 |
| same4 | 16 | 4 | 2.090 | 4.274 | 0.489× | +2.184 | 0.045 |

**All kernel timings.**

| Shape | Experts | Kernel | p50 (ms) | Spread (ms) | Weights read (GB/s) | Back-to-back p50 (ms) |
|---|---|---|---|---|---|---|
| gemm1 | 4 | A, read only | 0.991 | 0.003 | 268 | 0.991 |
| gemm1 | 4 | B, 128 columns | 1.216 | 0.011 | 218 | 1.227 |
| gemm1 | 4 | B-copy, original kernel | 1.216 | 0.011 | 218 | 1.217 |
| gemm1 | 4 | C, no math | 1.128 | 0.006 | 235 | 1.125 |
| gemm1 | 4 | D2 | 1.077 | 0.004 | 246 | 1.073 |
| gemm1 | 4 | D4 | 1.089 | 0.006 | 244 | 1.082 |
| gemm1 | 4 | E, cuBLAS | 1.054 | 0.002 | 252 | 1.054 |
| gemm1 | 4 | **N, 64 columns** | 1.215 | 0.010 | 218 | 1.232 |
| gemm1 | 32 | A, read only | 7.823 | 0.004 | 271 | 7.823 |
| gemm1 | 32 | B, 128 columns | 9.317 | 0.091 | 228 | 9.335 |
| gemm1 | 32 | B-copy, original kernel | 9.324 | 0.084 | 228 | 9.388 |
| gemm1 | 32 | C, no math | 8.602 | 0.051 | 247 | 8.535 |
| gemm1 | 32 | D2 | 8.000 | 0.020 | 265 | 8.000 |
| gemm1 | 32 | D4 | 7.946 | 0.010 | 267 | 7.944 |
| gemm1 | 32 | E, cuBLAS | 8.399 | 0.017 | 253 | 8.403 |
| gemm1 | 32 | **N, 64 columns** | 9.775 | 0.059 | 217 | 10.183 |
| gemm2 | 4 | A, read only | 0.504 | 0.002 | 263 | 0.504 |
| gemm2 | 4 | B, 128 columns | 0.718 | 0.006 | 185 | 0.729 |
| gemm2 | 4 | B-copy, original kernel | 0.716 | 0.005 | 185 | 0.716 |
| gemm2 | 4 | C, no math | 0.653 | 0.003 | 203 | 0.650 |
| gemm2 | 4 | D2 | 0.627 | 0.002 | 212 | 0.622 |
| gemm2 | 4 | D4 | 0.525 | 0.002 | 253 | 0.524 |
| gemm2 | 4 | E, cuBLAS | 0.679 | 0.005 | 195 | 0.677 |
| gemm2 | 4 | **N, 64 columns** | 0.650 | 0.005 | 204 | 0.664 |
| gemm2 | 32 | A, read only | 3.918 | 0.003 | 271 | 3.918 |
| gemm2 | 32 | B, 128 columns | 4.867 | 0.038 | 218 | 4.868 |
| gemm2 | 32 | B-copy, original kernel | 4.864 | 0.037 | 218 | 4.859 |
| gemm2 | 32 | C, no math | 4.520 | 0.019 | 235 | 4.460 |
| gemm2 | 32 | D2 | 4.170 | 0.006 | 255 | 4.159 |
| gemm2 | 32 | D4 | 4.033 | 0.006 | 263 | 4.031 |
| gemm2 | 32 | E, cuBLAS | 5.545 | 0.042 | 192 | 5.467 |
| gemm2 | 32 | **N, 64 columns** | 4.909 | 0.035 | 216 | 4.985 |

**Profiler.**

| Streaming kernel in the layer (same4, T = 1) | Shape | Average SM busy vs busiest SM | DRAM read (MB) | DRAM bytes / weight bytes | DRAM bandwidth, % of peak | SM clock (GHz) |
|---|---|---|---|---|---|---|
| V1-wide, 128 columns | gemm1 | 91% | 312.0 | 1.18× | 75% | 1.02 |
| V1, 64 columns | gemm1 | 98% | 336.7 | 1.27× | 92% | 1.33 |
| V1-wide, 128 columns | gemm2 | 81% | 160.1 | 1.21× | 77% | 1.50 |
| V1, 64 columns | gemm2 | 91% | 167.3 | 1.26× | 88% | 1.53 |

- **Columns.** Spread = p95 − p50; where two variants are compared, the larger of the two. Weights read =
  weight bytes / p50. "Average SM busy vs busiest SM" is `sm__cycles_active` avg / max: 100% means the
  work is spread evenly.
- **H2f is refuted, by both rules.** 64 columns make the two GEMMs 1.037× faster with 4 experts, less than
  the 1.05× needed, and make the layer 0.130 ms slower at uniform T = 4.
- **The SMs are better balanced.** The average SM is busy 91% as long as the busiest one on gemm2 (81% at
  128 columns), and 98% on gemm1 (91%).
- **The narrower blocks read more from DRAM for the same weights:** 1.08× as many bytes on gemm1 and 1.05×
  on gemm2. The 128-column byte counts are within 0.2% of the H2e session's. The cause is not known.
- **It helps only where the work was most uneven.** gemm2 with 4 experts gains 1.10×. gemm1 with 4 experts
  gains nothing, and with 32 experts both shapes are slower (gemm1 0.95×, gemm2 0.99×).
- **On gemm2 with 4 experts, 64 columns beat cuBLAS** by 1.045×. On gemm1 cuBLAS is still faster, 0.868×.
- **V1 is slower than V0 in all nine rows.** At T = 1 it takes 1.95 ms against 1.82 ms (0.94×).
- **This session ran slower than H2e's for our kernels.** B-copy, unchanged code, took 3–5% longer with 4
  experts, while A was within 0.2%. The ratios compare interleaved kernels, so they do not depend on it.
- **Limits of the profiler numbers.** One profiler run per variant, 14 replays per kernel, unlocked clocks.
  gemm1 was profiled at 1.02 GHz for V1-wide and 1.33 GHz for V1, so do not compare their bandwidths.

## GPT-OSS MoE layer on GPU (MoE track, Milestone 1B): current V1 vs V0

- **What was run.** Sha `424a224` (D-MoE-34): V1 with 128-column streaming blocks at every T, against V0. No
  hypothesis; the expected result was written down in D-MoE-34 before the run.
- **Machine.** Colab, Tesla T4 (sm_75, 40 SMs, 320 GB/s spec), driver 580.82.07, CUDA 13.0, ECC on.
  Clocks not lockable. Before: 1590 MHz SM / 5000 MHz memory, 79 °C, 47.4 W. After: 1590 MHz SM, 76 °C, 50.3 W.
- **Command** (`colab/README.md`, "MoE study, V1 back to 128 columns"). 200 iterations after 20 warm-up,
  V0 and V1 interleaved, L2 scrubbed. The stage breakdown runs each variant alone, back-to-back.
- **Correctness gate.** `moe_cuda_test` 375 / 375, `bench_weight_read --check` 32 / 32, 0 errors in five
  sanitizer runs.
- **Repeats.** One full run. A shorter one at sha `30da6e9` (same kernels, 5 iterations after 2 warm-up)
  repeats the accuracy checks with the NaN-safe comparison of D-MoE-35: 383 / 383, 32 / 32, 0 sanitizer errors.
- **Raw data.** `docs/moe/data/`: `bench_moe_cuda_v1_128_s1.csv`, `v1_128_s1_stdout.txt`,
  `bench_moe_cuda_recheck_s1.csv`, `recheck_s1_stdout.txt`.

| Routing | T | U | V0 p50 (ms) | V1 p50 (ms) | V0 / V1, interleaved | Spread (ms) | V0 / V1, back-to-back stage sums | V1 GEMM ms (V0 GEMM ms) |
|---|---|---|---|---|---|---|---|---|
| uniform | 1 | 4 | 1.87 | 2.18 | 0.86× † | 0.77 | 0.87× | 2.08 (1.79) |
| zipf | 1 | 4 | 1.88 | 2.19 | 0.86× † | 0.76 | 0.88× | 2.08 (1.80) |
| same4 | 1 | 4 | 1.89 | 2.19 | 0.86× † | 0.76 | 0.87× | 2.11 (1.80) |
| uniform | 4 | 14 | 6.45 | 7.41 | 0.87× | 0.18 | 0.91× | 7.16 (6.47) |
| zipf | 4 | 9 | 4.09 | 5.04 | 0.81× | 0.13 | 0.87× | 4.71 (4.04) |
| same4 | 4 | 4 | 1.79 | 2.40 | 0.74× † | 0.62 | 0.75× | 2.34 (1.70) |
| uniform | 16 | 27 | 11.83 | 14.53 | 0.81× | 0.43 | 0.95× | 13.35 (12.69) |
| zipf | 16 | 21 | 9.56 | 11.85 | 0.81× | 0.21 | 0.92× | 11.17 (10.18) |
| same4 | 16 | 4 | 2.20 | 4.60 | 0.48× | 0.04 | 0.61× | 4.38 (2.58) |
| uniform | 64 | 32 | 19.09 | 27.85 | 0.69× | 1.32 | 1.16× | 23.21 (26.84) |
| zipf | 64 | 31 | 17.11 | 24.76 | 0.69× | 1.41 | 0.97× | 22.07 (21.36) |
| same4 | 64 | 4 | 4.64 | 7.12 | 0.65× | 0.29 | 0.91× | 6.00 (5.37) |
| uniform | 256 | 32 | 28.38 | 49.99 | 0.57× | 1.25 | 0.76× | 41.91 (31.45) |
| zipf | 256 | 32 | 29.19 | 48.09 | 0.61× | 1.37 | 0.77× | 41.53 (31.95) |
| same4 | 256 | 4 | 15.86 | 24.03 | 0.66× | 0.06 | 0.79× | 21.76 (16.88) |
| uniform | 1024 | 32 | 87.05 | 116.09 | 0.75× | 1.87 | 0.85× | 107.05 (89.90) |
| zipf | 1024 | 32 | 80.79 | 114.53 | 0.71× | 2.03 | 0.77× | 107.65 (82.23) |
| same4 | 1024 | 4 | 69.29 | 102.46 | 0.68× | 0.89 | 0.83× | 90.71 (74.48) |
| uniform | 4096 | 32 | 284.10 | 403.98 | 0.70× | 3.43 | 0.72× | 390.39 (277.95) |
| zipf | 4096 | 32 | 305.69 | 403.41 | 0.76× | 2.76 | 0.78× | 385.56 (299.25) |
| same4 | 4096 | 4 | 291.41 | 378.07 | 0.77× | 1.85 | 0.81× | 358.52 (287.38) |

- **Columns.** As in the H2 table. † = V1 is slower, but by no more than the spread.
- **V1 is slower than V0 in all 21 rows,** 0.48–0.87× interleaved. In 17 rows the gap is larger than the spread.
- **The expectation was half right.** "Slower in all 21 rows" held. "About 0.90–0.92× at T = 1" did not: it is
  0.86×.
- **The four † rows look like two speeds, not random noise.** In the short run, the p50s of these rows are within
  0.5% of this run's p95s, for V0 and V1 alike. At that slower speed V0 / V1 is 0.71× at T = 1 and 0.64× at
  same4 T = 4, so V1 is slower at both. The cause was not measured.
- **The short run agrees at T ≥ 256,** within 3% in all nine ratios. At T ≤ 64 it differs by up to 18%. With 5
  iterations it is supporting evidence only.
- **This session ran slower than H2f's, V1 more than V0.** At T = 16, where V1 runs the same code as in H2f, V1 took
  8–18% longer and V0 about 5%. So the T = 16 ratios moved too: 0.92 / 0.87 / 0.49× in H2f (uniform / zipf /
  same4), 0.81 / 0.81 / 0.48× here. Not explained; the clock was not logged under load.
- **uniform T = 64 is not a win for V1.** The back-to-back sums give 1.16× there, because V0's sum is 42% above its
  interleaved p50 while V1's is 16% below. Every other row is below 1 with both methods. Not explained.
- **Accuracy.** V1 vs the CPU layer (T ≤ 64): max abs ≤ 4.9e-6, normwise rel ≤ 1.4e-6 (V0: ≤ 2.0e-6 and
  ≤ 5.4e-7). V1 vs V0 normwise rel ≤ 1.8e-6 at every T. All 168 accuracy values are identical in the two runs, and
  none is NaN. At same4 T = 4096 the difference between V1 and V0 is exactly 0, now also with the NaN-safe check.
