# MiniTensorRT

[![ci](https://github.com/snehalgore1/mini-tensorrt/actions/workflows/ci.yml/badge.svg)](https://github.com/snehalgore1/mini-tensorrt/actions/workflows/ci.yml)

A from-scratch C++ inference runtime for transformer models. It lowers a model into a
static-shape, frontend-agnostic IR, plans memory ahead of time, fuses and rewrites the graph,
and executes it through **hand-written CPU (NEON SIMD, multithreaded) and GPU (CUDA) kernels** —
each benchmarked against the vendor library it competes with (**Apple Accelerate, cuBLAS, ONNX
Runtime**), with the remaining gap measured and explained rather than hidden.

It runs **real GPT-2-small (124M)** end to end, matching HuggingFace token-for-token — the
proof that the whole pipeline is correct. It also runs one **GPT-OSS Mixture-of-Experts layer**
at real 20B dimensions, on the CPU and on a CUDA GPU. The guiding question: *what actually
happens below PyTorch, and how much of the gap to a production runtime can you close by hand —
measured, not asserted?*

## It runs real GPT-2 and matches HuggingFace

The runtime loads real **GPT-2-small (124M)** weights exported from HuggingFace and generates
text — token-for-token identical to HuggingFace greedy decoding. Only tokenization is Python;
the entire forward pass and generation loop are this runtime.

```console
$ python python/gpt2_generate.py --prompt "The quick brown fox" --max-new 20 --check
=== MiniTensorRT GPT-2 ===
The quick brown foxes are a great way to get a little bit of a kick out of your dog.

=== HuggingFace greedy ===
The quick brown foxes are a great way to get a little bit of a kick out of your dog.

[CHECK] our gen ids == HF gen ids: True
```

![real GPT-2 generating text on MiniTensorRT](docs/demo.gif)

<!-- Regenerate with `vhs docs/demo.tape` (needs the exported model + torch/transformers). -->

**Correctness is proven, not asserted:** a golden test checks our logits against HuggingFace
(0 / 64 next-token argmax mismatches, max abs error 4.3e-4), and generation is checked
token-for-token against `transformers`. See [`docs/RESULTS.md`](docs/RESULTS.md).

## It runs a GPT-OSS Mixture-of-Experts layer (data-dependent routing, static shapes)

The runtime also runs one **GPT-OSS MoE layer** at real gpt-oss-20b MoE dimensions (H = I =
2880, 32 experts, top-4), in FP32. On the CPU it runs through the same IR, memory planner,
Executor and tuned GEMM as GPT-2. On the GPU it has its own runner and a measured study, below.

- **Faithful to the official model.**
  - A staged PyTorch reference is checked against a verbatim copy of OpenAI's `MLPBlock`: FP64
    error **3.2e-16**, FP32 ≤ 7.5e-7 at real dimensions, and identical expert choices in every
    case.
  - The C++ operators are golden-tested stage by stage against that reference.
  - [`docs/moe/SEMANTICS.md`](docs/moe/SEMANTICS.md) documents top-k-then-softmax, interleaved
    clamped SwiGLU, and the tie rule.
- **Routing is dynamic, shapes are not.**
  - Every token picks exactly 4 experts, so all dispatch buffers have the fixed size T·4.
  - Only the expert boundaries (`offsets`) depend on the data.
  - Dispatch is a stable counting sort that needs no scratch memory.
  - Combine is a gather, so there are no atomics and results are bitwise reproducible.
  - Six new operators, plus reused `MatMul`/`Add`.
- **Grouped execution, measured.**
  - Batching each expert's tokens into one GEMM beats one token at a time by **18.6×** at
    T = 256 with uniform routing, and **79×** when all tokens share 4 experts.
  - The outputs are bitwise identical to the token-at-a-time version.
- **Found and fixed two latent runtime bugs.**
  - The arena tagged int32 intermediates as FP32.
  - GEMM worker threads could allocate their packing buffers lazily inside `run()` after the
    routing changed: 17 → 0 allocations.
  - A warm run now allocates only for the outputs it returns, verified across routing changes in
    Release builds.
- **Honest about the gap.** At decode sizes the CPU expert GEMMs stream weights at only ~5.6 GB/s
  (derived). This is not fixed.

### On the GPU: does removing the CPU–GPU sync help?

No. The simple version (**V0**) copies the expert offsets to the CPU, waits for them, then makes one
cuBLAS call per expert. My version (**V1**) never waits: two hand-written CUDA kernels read the
offsets on the GPU. V1 is correct, but slower in all 21 configurations measured on a Tesla T4.

| V0 time / V1 time, p50 (below 1 = V1 slower) | T = 1 | T = 16 | T = 256 | T = 4096 |
|---|---|---|---|---|
| uniform routing | 0.86× | 0.81× | 0.57× | 0.70× |
| zipf routing | 0.86× | 0.81× | 0.61× | 0.76× |
| all tokens on the same 4 experts | 0.86× | 0.48× | 0.66× | 0.77× |

The T = 1 gaps are within the run-to-run spread; the others shown are beyond it.

- **Why V1 loses.** The sync costs only about 19–28 µs for T ≤ 16, while the expert GEMMs take 93–99%
  of V0's stage time, and cuBLAS runs those faster than my kernels do.
- **What V1 does win.** CPU time to launch a layer, including V0's wait: 0.42 → 0.05 ms at T = 1 and
  3.70 → 0.13 ms at T = 4096 (uniform routing).
- **How it was tested.** Seven hypotheses, each with its pass rule and prediction written down before
  the data existed. All seven were refuted, and the negative results are kept in
  [`docs/moe/HYPOTHESES.md`](docs/moe/HYPOTHESES.md).
- **How it was checked.** 383 of 383 GPU checks, 0 errors in five sanitizer runs, and at most 1.4e-6
  relative error against the CPU layer.
- **Limits.** One layer, random weights, synthetic routing, one GPU model, and one full run of the
  final comparison.

```bash
./build/benchmarks/bench_moe --routing both                     # CPU sweep, T = 1..256
.venv/bin/python python/check_official_moe.py --real            # vs official GPT-OSS (needs torch)
```

Design: [CPU](docs/moe/CPU_DESIGN.md) and [GPU](docs/moe/GPU_DISPATCH_DESIGN.md). Decisions and tradeoffs:
[`docs/ENGINEERING_DECISIONS.md`](docs/ENGINEERING_DECISIONS.md). Numbers:
[CPU](docs/RESULTS.md#gpt-oss-moe-layer-on-cpu-moe-track-milestone-1a) and
[GPU](docs/RESULTS.md#gpt-oss-moe-layer-on-gpu-moe-track-milestone-1b-current-v1-vs-v0). GPU run
steps: [`colab/README.md`](colab/README.md).

## Quick start

```bash
# build + run the unit/golden test suite (no Python needed)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# run real GPT-2 (needs `pip install torch transformers`; ~500 MB weights, downloaded once)
python python/export_gpt2_hf.py --seq-len 64 --verify   # export + verify vs HuggingFace
python python/gpt2_generate.py --prompt "In a distant galaxy" --max-new 30
```

The large weights are regenerated by the export script, not committed; the C++ tests skip the
real-GPT-2 case when they are absent, so a clean checkout builds and tests with no Python.
CI runs these CPU tests. The GPU code needs an NVIDIA card; [`colab/README.md`](colab/README.md)
has the steps for a free Colab T4.

The optional ONNX frontend is off by default (keeps the core build protobuf-free). To build it:

```bash
brew install protobuf                 # provides protoc + libprotobuf
cmake -B build -DMTRT_ONNX=ON -DCMAKE_PREFIX_PATH="$(brew --prefix protobuf);$(brew --prefix abseil)"
cmake --build build -j && ctest --test-dir build -R Onnx --output-on-failure
```

## What it does

- Loads a static-shape graph into a frontend-agnostic internal IR — from a simple JSON format
  **or a real `.onnx` file** (two frontends, one IR; the ONNX-loaded MLP matches ONNX Runtime
  bit-for-bit)
- Runs **real GPT-2-small (124M)** end to end — token/positional embeddings, 12 pre-LN
  transformer layers, causal multi-head attention, LM head — validated against HuggingFace
- Runs a **GPT-OSS Mixture-of-Experts layer** (top-4 of 32 experts, real 20B dims) on the CPU
  and on a CUDA GPU, with data-dependent routing and static shapes, validated against the
  official GPT-OSS code
- Runs the whole of GPT-2 on a **CUDA backend** too, from the same graph IR
- Also runs an MLP and a multi-head transformer block, validated against PyTorch
- Plans tensor lifetimes and packs intermediates into a single reused arena
- Rewrites the graph with fusion and constant-folding passes, verified numerically equivalent
- A **KV-cache** decode path for fast autoregressive generation
- **INT8 weight quantization** (per-channel) and a **FlashAttention-style** fused-attention path
- Reports **prefill and decode throughput** (tokens/sec), not just latency
- Profiles per-operator cost and emits Chrome Trace Event output

## Highlights (all measured — see [`docs/RESULTS.md`](docs/RESULTS.md))

### Tuned GEMM, wired into the model

Matrix multiply dominates transformer runtime, so it is where hand-optimization is
legitimate. Taking a naive triple loop to a blocked, packed, NEON-vectorized, multithreaded
kernel (FP32, N=1024, Apple M1 Pro):

![GEMM GFLOP/s ladder](docs/images/gemm_ladder.png)

**~1.7 → 310 GFLOP/s (≈180×)** across the ladder. The single-core NEON kernel reaches **~79%
of the 1-core NEON peak**; the roofline shows where each step sits against the machine's
ceilings:

![Roofline](docs/images/roofline.png)

Apple Accelerate is ~7× faster still — because it uses the **AMX matrix coprocessor**, which
sits *above the entire NEON roofline* and is not reachable from portable NEON. Block sizes are
**autotuned** (a 36-config MC/NC/KC sweep) to ~87% of the 1-core peak rather than guessed.

That kernel is wired into **both** matmul families in the model — the projection/FFN `MatMul`
and attention's `BatchedMatMul` (QKᵀ and attn·V), the latter after the profiler flagged it as
the hottest op. End to end on the GPT-2 block the full optimization ladder is **56× faster and
12.5× smaller** than the naive baseline (2281 → 40.9 ms p50; 28.1 → 2.25 MB peak). The
[Week 8 matrix](docs/RESULTS.md#full-benchmark-matrix-week-8) isolates each step's effect and
compares against PyTorch eager (which still wins ~6× — the same AMX story).

### Throughput: prefill vs decode

Tokens/sec is the number an inference runtime is judged on. The two regimes map onto the
runtime's two paths — the static graph processes all positions in one batched-GEMM forward
(prefill), the KV-cache steps one token at a time (decode). Real GPT-2 124M, M1 Pro:

| Regime | Throughput | Per-token |
|---|---|---|
| **Prefill** (all 64 positions/forward) | **287 tok/s** | 3.5 ms/tok |
| **Decode** (KV-cache, 1 token/step) | **8.8 tok/s** | 113.6 ms/tok |

The **~32× asymmetry is the defining fact of LLM inference**, and the numbers show why: decode
is *memory-bandwidth bound* (it streams all 622 MB of weights to produce one token), prefill is
*compute bound* (that weight load is amortized across 64 positions). It's why production stacks
batch aggressively. (`run_gpt2 --mode throughput`.)

### INT8 weight quantization

Symmetric INT8 quantization of the weight matrices: **weights 4.0× smaller** (494 → 124 MB),
full model 2.31× (652 → 282 MB). The headline finding is measured, not assumed —

| Scheme | max logit error vs FP32 |
|---|---|
| Per-tensor (one scale/matrix) | 22.3 — **wrecks GPT-2** |
| **Per-channel (one scale/column)** | **2.53** |

A single per-tensor scale is dominated by weight outliers; **per-channel recovers accuracy 8.8×
at the same 4× compression** — which is why production transformer quantization is per-channel.
(`python python/quantize_gpt2.py`.)

### FlashAttention-style fused attention

A single fused kernel computes `softmax(QKᵀ)·V` with **online (streaming) softmax**, never
materializing the `[H,S,S]` score matrix. On real GPT-2 it produces **identical tokens**; the
memory win grows with sequence length — **50% lower peak at S=512** (27 → 13.5 MB), exactly the
long-context regime it exists for. Golden-tested against PyTorch `scaled_dot_product_attention`.

### Memory planning

Greedy-by-size arena allocation reuses space between tensors whose lifetimes do not overlap.
On the GPT-2 transformer block: **28.1 MB / 51 allocations (naive) → 3.4 MB / 1 allocation
(planned)** — an **88% reduction**, 24.8 MB reused.

### KV-cache

Incremental decode caches each layer's K/V instead of recomputing the whole graph per token:
**1.87× faster generation with byte-identical output**, verified against the full-recompute
path (`run_gpt2 --mode bench`).

### Runs on a GPU (CUDA)

The same `Graph` IR runs unchanged on a CUDA backend (gated behind `-DMTRT_CUDA=ON`; the CPU
build is untouched). A `CudaExecutor` uploads weights once and dispatches each node to a CUDA
kernel (elementwise / LayerNorm / CausalSoftmax / Gather hand-written; MatMul via cuBLAS).
Measured on a Tesla T4:

- **Whole model** — real GPT-2 124M runs end to end in **~22 ms**, with the same next-token
  predictions as the CPU (0 argmax mismatches, max logit error 3.97e-4).
- **FP16 tensor cores (WMMA)** — a hand-written 16³ WMMA GEMM, validated bit-identical against
  cuBLAS FP16. cuBLAS FP16 reaches **34 TFLOP/s (~52% of the T4's ~65 TFLOP/s tensor-core peak,
  8× over FP32)**; my kernel reaches ~8% of that — and the writeup measures *why*: without
  shared-memory staging it goes **memory-bound and starves the tensor cores** (faster math makes
  data movement the bottleneck).
- **Fused attention** — the FlashAttention online-softmax kernel ported to CUDA, validated
  against the same PyTorch golden as the CPU version (max abs error 1.2e-7).
- **FP32 SGEMM roofline** — a shared-memory tiled kernel vs cuBLAS (naive → tiled ≈ 2.3×;
  tiled ≈ 15% of cuBLAS, gap explained).

See [`docs/RESULTS.md`](docs/RESULTS.md) and `colab/README.md`.

### Per-operator profile

The profiler emits Chrome Trace Event JSON (viewable in
[Perfetto](https://ui.perfetto.dev) or `chrome://tracing`) — here, one GPT-2 transformer-block
forward, showing the real attention + FFN op mix (LayerNorm, the Q/K/V/O `MatMul`s, head-split
`Transpose`/`Reshape`, `BatchedMatMul` attention, `Softmax`, and the fused `GeluTanh` FFN):

![per-operator flame chart of a GPT-2 block](docs/images/flame_chart.png)

Regenerate: `bench_model --model models/gpt2_block.json --trace gpt2_block.trace.json`, then
open the JSON in Perfetto. The per-op time breakdown this reveals is in
[`docs/RESULTS.md`](docs/RESULTS.md#gemm-in-the-model--per-op-profile-week-45-tie-in).

## What it does not do

MiniTensorRT is a narrow, end-to-end runtime built to be *understood completely* rather than
to be complete. Dynamic shapes, training, and broad operator coverage are out of scope. So is the
full GPT-OSS model: only one of its MoE layers runs here. See [`docs/DESIGN.md`](docs/DESIGN.md)
for the reasoning behind each boundary, and [`docs/ROADMAP.md`](docs/ROADMAP.md) for status.

Known issue: the `AllocInvariant` test passes in Release but fails in Debug builds.

## What I would build next in a production runtime

Done since the initial roadmap (all measured in [`docs/RESULTS.md`](docs/RESULTS.md)): the
CUDA GPU backend, **per-channel INT8 quantization**, a **FlashAttention-style** fused-attention
kernel (CPU *and* a CUDA GPU version, validated on a T4), a **WMMA FP16 tensor-core GEMM**
(cuBLAS FP16 hits ~8× over FP32 on the T4), GEMM autotuning, prefill/decode **throughput**, and
an **ONNX frontend** (a second real frontend — loads `.onnx` into the same IR and matches ONNX
Runtime bit-for-bit). Genuinely still ahead:

- **A full FP16 model path.** The WMMA FP16 tensor-core GEMM and the CUDA FlashAttention kernel
  are built and measured on a T4 (`backends/cuda/gemm_fp16.cu`, `flash_attention.cu`); running
  GPT-2 end to end in half precision through the executor is the larger next step.
- **Close the GPU GEMM gap (add shared-memory staging).** The measured lesson from the FP16
  study: the naive WMMA kernel is memory-bound and captures only ~8% of cuBLAS FP16 (tensor
  cores starve without data staging). Shared-memory tiling + double-buffering is the remaining
  lever for the WMMA kernel and the square FP32 SGEMM (~15% of cuBLAS). The MoE kernel does both,
  and reaches about 80% of cuBLAS on large expert batches.
- **Follow-ups to the MoE study.** Compare V1 with CUTLASS's grouped GEMM, which also reads its sizes
  on the GPU, and repeat the study with 4-bit expert weights, as GPT-OSS ships them. Cheaper GEMMs
  would make the sync a larger share of the time.
- **Batched decode.** The executor is single-input by design; a batch dimension across
  sequences would raise the memory-bandwidth-bound decode utilization (see the throughput note).
- **INT8 SIMD speedup.** Quantization currently wins on size; a NEON `SDOT` kernel with
  activation quantization would turn that into a latency win too.
- **Conv/pooling operators + a CNN over ONNX.** The ONNX frontend proves frontend-agnosticism
  on transformer-style ops; `Conv2D`/`MaxPool` (im2col + the tuned GEMM) would let it ingest a
  real CNN, the one part of the original Week 6 left out of scope.
