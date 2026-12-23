# Running the CUDA backend on Google Colab

MiniTensorRT's GPU backend is developed on a CUDA machine (a free/Pro Colab **T4** is
plenty). The macOS/CPU build never touches CUDA — it is all gated behind `-DMTRT_CUDA=ON`.

## One-time per Colab session

1. **Set the runtime to GPU:** *Runtime → Change runtime type → T4 GPU*.
2. Paste each block below into a cell.

```bash
# Confirm a GPU is attached and CUDA is available.
!nvidia-smi
!nvcc --version
```

```bash
# Clone (Colab VMs are ephemeral, so re-clone each session).
%cd /content
!rm -rf mini-tensorrt
!git clone https://github.com/snehalgore1/mini-tensorrt.git
%cd mini-tensorrt
```

```bash
# Configure + build the CUDA backend, then run the M0 smoke test.
# -DCMAKE_CUDA_ARCHITECTURES=75 targets the T4's tensor cores: without it, CUDA 12
# nvcc defaults to sm_52 and the FP16 WMMA kernel (needs sm_70+) compiles to a stub.
!cmake -B build -DCMAKE_BUILD_TYPE=Release -DMTRT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
!cmake --build build -j --target cuda_smoke
!./build/backends/cuda/cuda_smoke
```

If you configured `build/` earlier without the arch flag, the value is cached — pass
`-DCMAKE_CUDA_ARCHITECTURES=75` again (it overrides the cache) or `rm -rf build` and
reconfigure, otherwise the FP16 kernel stays stubbed.

Expected output (M0):

```
[CUDA] device 0: Tesla T4 (sm_75, 15.8 GB)
[CUDA] smoke OK: roundtrip + kernel launch verified on Tesla T4
```

That confirms the toolchain end to end (nvcc, cudart, kernel launch, host<->device
copies). Later milestones add the device tensor, cuBLAS/attention kernels, and a
`CudaExecutor` that runs the whole GPT-2 block on the GPU — validated against the CPU
reference from this repo. Paste the `[CUDA] ...` / `[RESULTS] ...` output back so the
numbers can be recorded in `docs/RESULTS.md`.

## Correctness + kernel tests (all GPU kernels vs PyTorch goldens)

```bash
!cmake --build build -j --target cuda_test cuda_model_test
!./build/backends/cuda/cuda_test          # per-op goldens, incl. FlashAttention (F-GPU)
!./build/backends/cuda/cuda_model_test    # whole GPT-2 block: GPU vs CPU
```

`cuda_test` should end with `[CUDA-TEST] all passed`, and the `FlashAttn` line confirms
the fused online-softmax GPU kernel matches the PyTorch golden.

## F-GPU + H benchmarks (paste output back to record in RESULTS.md)

These two rows in `docs/RESULTS.md` are marked "pending Colab measurement" — they need a
real GPU. Run the benches and paste the output back:

```bash
# H: FP16 tensor-core GEMM (our WMMA kernel vs cuBLAS FP16 vs FP32), GFLOP/s.
!cmake --build build -j --target bench_gemm_fp16
!./build/backends/cuda/bench_gemm_fp16 --sizes 512,1024,2048

# F-GPU FlashAttention correctness is covered by cuda_test above; the FP32 GEMM
# roofline (context for the FP16 numbers) is:
!cmake --build build -j --target bench_gemm_cuda
!./build/backends/cuda/bench_gemm_cuda --sizes 512,1024,2048
```

The FP16 bench prints `wmma-f16`, `cuBLAS-f16`, and `cuBLAS-f32` GFLOP/s per size plus the
FP16-vs-FP32 accuracy delta. Expected shape of the result: cuBLAS FP16 (tensor cores) is a
large multiple of cuBLAS FP32 on the T4 (~65 vs ~8 TFLOP/s peak), and our WMMA kernel lands
some fraction of cuBLAS FP16 — the "textbook tensor-core kernel vs tuned library" story,
the FP16 analogue of the NEON-vs-Accelerate and tiled-vs-cuBLAS gaps already in the repo.

---

## MoE study, Milestone 1B (GPT-OSS MoE layer: V0 vs V0-oracle, H1)

This is the same GPU as the Kaggle runbook (`kaggle/README.md`): a Tesla T4, sm_75, with one GPU
per Colab VM. Either platform is fine; just record which one you used. Compare timings only
**within one session**. The plan's second session can be another Colab session on a different
day. Paste every output block back; only pasted outputs go into the docs.

**Runtime → Change runtime type → T4 GPU.** Then run one cell per block:

```bash
# 1. Environment record
!nvidia-smi
!nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,power.draw,power.limit --format=csv
!nvcc --version | tail -2
!cmake --version | head -1
!nproc; free -g | head -2
```

```bash
# 2. Clone the MoE branch and build only the MoE GPU targets
%cd /content
!rm -rf mini-tensorrt
!git clone --branch feature/moe https://github.com/snehalgore1/mini-tensorrt.git
%cd mini-tensorrt
!git log --oneline -1
!cmake -B build -DCMAKE_BUILD_TYPE=Release -DMTRT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 > /dev/null
!cmake --build build -j2 --target moe_cuda_test bench_moe_cuda 2>&1 | tail -5
```

```bash
# 3. Correctness: must end with "[MOE-CUDA] N passed, 0 failed -> all passed"
!./build/backends/cuda/moe_cuda_test
```

```bash
# Sanitizers (slower). If not on PATH, use /usr/local/cuda/bin/compute-sanitizer.
!compute-sanitizer --tool memcheck  ./build/backends/cuda/moe_cuda_test | tail -3
!compute-sanitizer --tool racecheck ./build/backends/cuda/moe_cuda_test | tail -3
!compute-sanitizer --tool synccheck ./build/backends/cuda/moe_cuda_test | tail -3
```

```bash
# 4a. Smoke benchmark (a few seconds)
!./build/backends/cuda/bench_moe_cuda --T 1,64 --iters 20 --warmup 5
```

```bash
# 4b. Full sweep + stage breakdown, with clocks before and after (several minutes)
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
!./build/backends/cuda/bench_moe_cuda --stages --sha $(git rev-parse --short HEAD) --csv /content/bench_moe_cuda_v0.csv
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
!cat /content/bench_moe_cuda_v0.csv
```

**Colab-specific notes:**
- **Host RAM.** The benchmark keeps about 3.2 GB of weights in host RAM, plus a second copy
  while it builds the CPU cross-check for T ≤ 64. That is about 6.5 GB at peak. The free tier
  has about 12–13 GB, which is enough. If the session runs out of memory anyway, add
  `--check-max-T 16`.
- **Slow CPU cross-check.** Colab's CPU is 2 x86 cores running the scalar fallback GEMM, so
  that check (T ≤ 64) takes tens of seconds per row. The GPU timing does not depend on it.
- **Disconnects.** Free sessions can disconnect when idle. Keep the tab active during 4b.
  `/content` is wiped on disconnect, so copy the CSV out (`cat` it, or download it) before
  closing.
- **Clocks.** You cannot lock clocks on Colab either. The `nvidia-smi` lines record what you
  observed.

## MoE study, V1 (sync-free grouped GEMM, H2)

V1 is in the same binaries as V0. *Superseded:* this section is the H2 run at `fc3e223`. Since
D-MoE-24 the benchmark runs only the variants named in `--variants` (default `V0,V0-oracle`), so
reproducing it needs `--variants V0,V0-oracle,V1-tiled` (V1 is now the hybrid). H2 is
pre-registered in `docs/moe/HYPOTHESES.md`; its timing counts only after step 3 passes.

Run blocks **1, 2, 3 and the sanitizers** from the section above unchanged. Step 3 must still
end with `0 failed`; the new checks have `V1` in their names. Then:

```bash
# 4a. Smoke benchmark: three variants per row, and a "V0 / V1 (p50)" line
!./build/backends/cuda/bench_moe_cuda --T 1,64,256 --iters 20 --warmup 5
```

```bash
# 4b. Full sweep + stage breakdown (about 1.5x the V0-only sweep)
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
!./build/backends/cuda/bench_moe_cuda --stages --sha $(git rev-parse --short HEAD) --csv /content/bench_moe_cuda_v1.csv
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
!cat /content/bench_moe_cuda_v1.csv
```

Paste the whole output of 3, the sanitizers, and 4b (the stdout, not only the CSV: the stage
breakdown is only in the stdout).

## MoE study, V1 small-M path (H2b)

Superseded by the threshold sections below: `V1` now means threshold 16 (D-MoE-28). To
reproduce the H2b run, use `--variants V0,V1-sm32`.

V1 sent experts with ≤ 32 rows to a weight-streaming kernel (D-MoE-24); `V1-tiled` is the
H2 kernel, kept for comparison. Each benchmark run interleaves **exactly two** variants
(D-MoE-23). H2b is pre-registered in `docs/moe/HYPOTHESES.md`.

Run blocks **1, 2, 3 and the sanitizers** from the Milestone 1B section unchanged. Step 3 must
end with `0 failed`; the new checks have `V1 hybrid` or `V1-tiled` in their names. Then:

```bash
# 4a. Smoke benchmark (seconds): two variants per row and a "V0 / V1 (p50)" line
!./build/backends/cuda/bench_moe_cuda --variants V0,V1 --T 1,64 --iters 20 --warmup 5
```

```bash
# 4b. H2b: V0 vs V1 (decides H2b), with the stage breakdown
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
!./build/backends/cuda/bench_moe_cuda --variants V0,V1 --stages --sha $(git rev-parse --short HEAD) --csv /content/bench_moe_cuda_v1sm.csv
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
```

```bash
# 4c. Attribution: V1-tiled vs V1 (does not decide H2b)
!./build/backends/cuda/bench_moe_cuda --variants V1-tiled,V1 --stages --sha $(git rev-parse --short HEAD) --csv /content/bench_moe_cuda_v1sm_attr.csv
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
```

```python
# 5. Download both CSVs (/content is wiped on disconnect)
from google.colab import files
files.download('/content/bench_moe_cuda_v1sm.csv')
files.download('/content/bench_moe_cuda_v1sm_attr.csv')
```

Paste the full output of 1, 3, the three sanitizer summaries, 4b and 4c. The stage breakdown is
only in the stdout.

Optional, same session: H1's second session is the default variant pair, so it is the H1
command unchanged:
`!./build/backends/cuda/bench_moe_cuda --stages --sha $(git rev-parse --short HEAD) --csv /content/bench_moe_cuda_v0_s2.csv`


## MoE study, small-M threshold 8 (H2c)

Superseded by the threshold-16 section below (D-MoE-28): `V1` now means threshold 16. To
reproduce the H2c run, use `--variants V1-sm32,V1-sm8`.

V1 sent only experts with ≤ 8 rows (one pass over the weights) to the streaming kernel;
`V1-sm32` is the previous V1 (threshold 32), kept for comparison (D-MoE-26). H2c is
pre-registered in `docs/moe/HYPOTHESES.md`.

Run blocks **1, 2, 3 and the sanitizers** from the Milestone 1B section unchanged. Step 3 must
end with `0 failed`; the new checks have `V1-sm32` in their names. Then:

```bash
# 4a. Smoke benchmark (seconds)
!./build/backends/cuda/bench_moe_cuda --variants V1-sm32,V1 --T 1,256 --iters 20 --warmup 5
```

```bash
# 4b. H2c: V1-sm32 vs V1 (decides H2c), with the stage breakdown
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
!./build/backends/cuda/bench_moe_cuda --variants V1-sm32,V1 --stages --sha $(git rev-parse --short HEAD) --csv /content/bench_moe_cuda_sm8.csv
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
```

```bash
# 4c. Where V1 stands against V0 now (does not decide H2c)
!./build/backends/cuda/bench_moe_cuda --variants V0,V1 --stages --sha $(git rev-parse --short HEAD) --csv /content/bench_moe_cuda_sm8_v0.csv
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
```

```python
# 5. Download both CSVs (/content is wiped on disconnect)
from google.colab import files
files.download('/content/bench_moe_cuda_sm8.csv')
files.download('/content/bench_moe_cuda_sm8_v0.csv')
```

Paste the full output of 1, 3, the three sanitizer summaries, 4b and 4c. The stage breakdown is
only in the stdout.

## MoE study, small-M threshold 16 (H2d)

V1 now sends experts with ≤ 16 rows (at most two passes over the weights) to the streaming
kernel. `V1-sm8` and `V1-sm32` are the earlier thresholds, kept for comparison (D-MoE-28). H2d is
pre-registered in `docs/moe/HYPOTHESES.md`; **both** runs below decide it. Since D-MoE-32, `V1`
launches fewer blocks for unused experts at T ≤ 4; otherwise it is still the V1 of this run.

Run blocks **1, 2, 3 and the sanitizers** from the Milestone 1B section unchanged. Step 3 must
end with `0 failed`; the new checks have `V1-sm8` in their names. Then:

```bash
# 4a. Smoke benchmark (seconds)
!./build/backends/cuda/bench_moe_cuda --variants V1-sm8,V1 --T 16,64 --iters 20 --warmup 5
```

```bash
# 4b. H2d, part 1: threshold 32 vs 16
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
!./build/backends/cuda/bench_moe_cuda --variants V1-sm32,V1 --stages --sha $(git rev-parse --short HEAD) --csv /content/bench_moe_cuda_sm16_vs32.csv
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
```

```bash
# 4c. H2d, part 2: threshold 8 vs 16
!./build/backends/cuda/bench_moe_cuda --variants V1-sm8,V1 --stages --sha $(git rev-parse --short HEAD) --csv /content/bench_moe_cuda_sm16_vs8.csv
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
```

```python
# 5. Download both CSVs (/content is wiped on disconnect)
from google.colab import files
files.download('/content/bench_moe_cuda_sm16_vs32.csv')
files.download('/content/bench_moe_cuda_sm16_vs8.csv')
```

Paste the full output of 1, 3, the three sanitizer summaries, 4b and 4c. The stage breakdown is
only in the stdout.

## MoE study, weight-read diagnosis (H2e)

Measures why V1 reads the expert weights slower than cuBLAS at small T (D-MoE-30). V1 is not
changed. H2e is pre-registered in `docs/moe/HYPOTHESES.md`; **step 4 decides it**, step 5 only
explains it.

Run block **1** from the Milestone 1B section, then:

```bash
# 2. Build (adds bench_weight_read), and record the ECC setting
%cd /content
!rm -rf mini-tensorrt
!git clone --branch feature/moe https://github.com/snehalgore1/mini-tensorrt.git
%cd mini-tensorrt
!git log --oneline -1
!cmake -B build -DCMAKE_BUILD_TYPE=Release -DMTRT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 > /dev/null
!cmake --build build -j2 --target bench_weight_read bench_moe_cuda 2>&1 | tail -5
!nvidia-smi --query-gpu=ecc.mode.current --format=csv
```

```bash
# 3. Correctness: must end with "32 passed, 0 failed -> all passed" (24 before D-MoE-32), and 0
#    errors twice
!./build/backends/cuda/bench_weight_read --check
!compute-sanitizer --tool memcheck  ./build/backends/cuda/bench_weight_read --check | tail -2
!compute-sanitizer --tool racecheck ./build/backends/cuda/bench_weight_read --check | tail -2
```

```bash
# 4. H2e
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
!./build/backends/cuda/bench_weight_read --sha $(git rev-parse --short HEAD) --csv /content/bench_weight_read.csv
!nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
```

```bash
%%bash
# 5. Profiler. ERR_NVGPUCTRPERM means Colab blocks the hardware counters: skip this step.
cd /content/mini-tensorrt/build/backends/cuda
NCU=$(command -v ncu || ls /usr/local/cuda*/bin/ncu /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | head -1)
echo "ncu: ${NCU:-not found}"; "$NCU" --version | tail -1
S="--clock-control none --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy
   --section LaunchStats --section SchedulerStats --section WarpStateStats"
M="dram__bytes_read.sum,dram__bytes_read.sum.per_second,sm__cycles_active.min,sm__cycles_active.avg,sm__cycles_active.max,group:smsp__pcsamp_warp_stall_reasons"
ONE="--routing same4 --T 1 --iters 1 --warmup 0 --check-max-T 0"
# V1's streaming kernel: gemm1, then gemm2
"$NCU" $S --metrics $M -k "regex:small_m_gemm_k" -c 2 --log-file /content/ncu_v1.txt \
  ./bench_moe_cuda --variants V1 $ONE > /dev/null
# V0's cuBLAS kernels: the router, then 4 x gemm1 and 4 x gemm2 if each SGEMM is one kernel
"$NCU" $S --metrics $M -k 'regex:^(?!rmsnorm|add_|topk|dispatch|gather|swiglu|combine)' -c 9 \
  --log-file /content/ncu_v0.txt ./bench_moe_cuda --variants V0 $ONE > /dev/null
# The benchmark's own kernels: A, C, D2, D4, B-copy
"$NCU" $S --metrics $M -k "regex:^wr_" -c 5 --log-file /content/ncu_wr.txt \
  ./bench_weight_read --shape gemm1 --U 4 --iters 1 --warmup 0 --b2b 0 > /dev/null
grep -hE "ERROR|ERR_|WARNING" /content/ncu_*.txt | sort | uniq -c | head; wc -l /content/ncu_*.txt
```

```python
# 6. Download the results (/content is wiped on disconnect)
import glob
from google.colab import files
for f in ['/content/bench_weight_read.csv'] + sorted(glob.glob('/content/ncu_*.txt')):
    files.download(f)
```

Send back the downloaded files, plus the notebook or the printed output of every step.

## MoE study, balancing the SMs (H2f)

Superseded by the next section: `V1` uses 128-column blocks again (D-MoE-34), and `V1-wide` no longer
exists. To reproduce the H2f run, change the names in steps 5 and 6: `V1` in place of `V1-wide`, and
`V1-narrow` in place of `V1`. Or build commit `90ed9f7`, where they still work as written.

At T ≤ 4, V1's streaming kernel worked in 64-column blocks and launched fewer for unused experts
(D-MoE-32). `V1-wide` kept the 128-column blocks for comparison. H2f is pre-registered in
`docs/moe/HYPOTHESES.md`; **steps 4 and 5 decide it**, step 6 only explains it.

Everything printed also goes to `/content/h2f_log.txt`, which step 7 downloads.

Run block **1** from the Milestone 1B section, then:

```bash
# 2. Build, and record the commit and the ECC setting
%cd /content
!rm -rf mini-tensorrt
!git clone --branch feature/moe https://github.com/snehalgore1/mini-tensorrt.git
%cd mini-tensorrt
!git log --oneline -1 | tee /content/h2f_log.txt
!cmake -B build -DCMAKE_BUILD_TYPE=Release -DMTRT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 > /dev/null
!cmake --build build -j2 --target moe_cuda_test bench_weight_read bench_moe_cuda 2>&1 | tail -5
!nvidia-smi --query-gpu=ecc.mode.current --format=csv | tee -a /content/h2f_log.txt
```

```bash
%%bash
# 3. Correctness. Must show "375 passed, 0 failed", "32 passed, 0 failed", and 0 errors five times.
cd /content/mini-tensorrt/build/backends/cuda
SAN=$(command -v compute-sanitizer || echo /usr/local/cuda/bin/compute-sanitizer)
{
  ./moe_cuda_test | grep -E "FAIL|passed"
  ./bench_weight_read --check | grep -E "FAIL|passed"
  for t in memcheck racecheck synccheck; do
    echo "$t moe_cuda_test"; $SAN --tool $t ./moe_cuda_test | tail -2; done
  for t in memcheck racecheck; do
    echo "$t bench_weight_read"; $SAN --tool $t ./bench_weight_read --check | tail -2; done
} 2>&1 | tee -a /content/h2f_log.txt
```

Stop here if anything failed, and send the log.

```bash
%%bash
# 4. H2f rule 1: the kernel alone, 128 against 64 columns
cd /content/mini-tensorrt
Q="nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader"
{ $Q
  ./build/backends/cuda/bench_weight_read --sha $(git rev-parse --short HEAD) --csv /content/h2f_weight_read.csv
  $Q; } 2>&1 | tee -a /content/h2f_log.txt
```

```bash
%%bash
# 5. H2f rule 2: the whole layer, old width against new. Then V0 against V1 (does not decide).
cd /content/mini-tensorrt
Q="nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader"
B="./build/backends/cuda/bench_moe_cuda --T 1,4,16 --stages --sha $(git rev-parse --short HEAD)"
{ $Q
  $B --variants V1-wide,V1 --csv /content/h2f_wide_v1.csv
  $Q
  $B --variants V0,V1 --csv /content/h2f_v0_v1.csv
  $Q; } 2>&1 | tee -a /content/h2f_log.txt
```

```bash
%%bash
# 6. Profiler: SM balance of V1's streaming kernel at T = 1, new width and old
cd /content/mini-tensorrt/build/backends/cuda
NCU=$(command -v ncu || ls /usr/local/cuda*/bin/ncu /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | head -1)
S="--clock-control none --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy
   --section LaunchStats --section SchedulerStats --section WarpStateStats"
M="dram__bytes_read.sum,dram__bytes_read.sum.per_second,sm__cycles_active.min,sm__cycles_active.avg,sm__cycles_active.max,group:smsp__pcsamp_warp_stall_reasons"
for v in V1 V1-wide; do
  "$NCU" $S --metrics $M -k "regex:small_m_gemm_k" -c 2 --log-file /content/h2f_ncu_$v.txt \
    ./bench_moe_cuda --variants $v --routing same4 --T 1 --iters 1 --warmup 0 --check-max-T 0 > /dev/null
done
grep -hE "ERROR|ERR_|WARNING" /content/h2f_ncu_*.txt | sort | uniq -c | head; wc -l /content/h2f_ncu_*.txt
```

```python
# 7. Download the results (/content is wiped on disconnect)
import glob
from google.colab import files
for f in sorted(glob.glob('/content/h2f_*')):
    files.download(f)
```

Send back the six downloaded files. Nothing needs to be pasted.

## MoE study, V1 back to 128 columns (D-MoE-34)

V1 uses 128-column blocks at every T again. This run checks that on the GPU, then compares V0 with
the current V1 at every T, which has not been measured before. There is no hypothesis to decide; the
expected result is in `docs/ENGINEERING_DECISIONS.md` (D-MoE-34).

Everything printed also goes to `/content/v1_128_log.txt`, which step 5 downloads.

Run block **1** from the Milestone 1B section, then:

```bash
# 2. Build, and record the commit and the ECC setting
%cd /content
!rm -rf mini-tensorrt
!git clone --branch feature/moe https://github.com/snehalgore1/mini-tensorrt.git
%cd mini-tensorrt
!git log --oneline -1 | tee /content/v1_128_log.txt
!cmake -B build -DCMAKE_BUILD_TYPE=Release -DMTRT_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 > /dev/null
!cmake --build build -j2 --target moe_cuda_test bench_weight_read bench_moe_cuda 2>&1 | tail -5
!nvidia-smi --query-gpu=ecc.mode.current --format=csv | tee -a /content/v1_128_log.txt
```

```bash
%%bash
# 3. Correctness. Must show "375 passed, 0 failed", "32 passed, 0 failed", and 0 errors five times.
cd /content/mini-tensorrt/build/backends/cuda
SAN=$(command -v compute-sanitizer || echo /usr/local/cuda/bin/compute-sanitizer)
{
  ./moe_cuda_test | grep -E "FAIL|passed"
  ./bench_weight_read --check | grep -E "FAIL|passed"
  for t in memcheck racecheck synccheck; do
    echo "$t moe_cuda_test"; $SAN --tool $t ./moe_cuda_test | tail -2; done
  for t in memcheck racecheck; do
    echo "$t bench_weight_read"; $SAN --tool $t ./bench_weight_read --check | tail -2; done
} 2>&1 | tee -a /content/v1_128_log.txt
```

Stop here if anything failed, and send the log.

```bash
%%bash
# 4. V0 against the current V1, all seven T and three routings (roughly 15 minutes)
cd /content/mini-tensorrt
Q="nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader"
{ $Q
  ./build/backends/cuda/bench_moe_cuda --variants V0,V1 --stages --sha $(git rev-parse --short HEAD) --csv /content/v1_128_v0_v1.csv
  $Q; } 2>&1 | tee -a /content/v1_128_log.txt
```

```python
# 5. Download the results (/content is wiped on disconnect)
import glob
from google.colab import files
for f in sorted(glob.glob('/content/v1_128_*')):
    files.download(f)
```

Send back the two downloaded files. Nothing needs to be pasted.
