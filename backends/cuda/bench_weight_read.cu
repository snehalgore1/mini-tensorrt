// H2e diagnosis (docs/moe/HYPOTHESES.md, D-MoE-30): why does V1's small-M kernel read the expert
// weights slower than cuBLAS when every expert has one row? Since D-MoE-32 it also times the
// 64-column version of that kernel (N), which H2f compares with the 128-column one (B).
//
//   ./build/backends/cuda/bench_weight_read [--shape gemm1,gemm2] [--U 4,32] [--iters 200]
//       [--warmup 20] [--b2b 50] [--no-scrub] [--sha <git sha>] [--csv path]
//   ./build/backends/cuda/bench_weight_read --check     (small shapes, correctness only)
//
// Every kernel reads the same weights: U experts of W[32,K,N], one row per expert.
//   A       read only, 4 blocks per SM, no shared memory: the read ceiling we can reach
//   B       moe::grouped_gemm_hybrid with 128-column blocks: V1's path. Unlike when H2e ran, it
//           launches no blocks for untouched experts (B-copy still does)
//   B-copy  a copy of B's streaming kernel in this file. Control: it must match B bitwise and in
//           time, otherwise C and D say nothing about B
//   C       B-copy without the math: the same weight loads, A staging and barriers, but one integer
//           add per weight in place of 8 shared-memory reads and 32 FMAs per load
//   D2, D4  C with less shared memory per block, so 2 / 4 blocks fit on an SM instead of 1
//   E       one cuBLAS SGEMM per expert, as in V0
//   N       B with 64-column blocks: V1-narrow's path at T <= 4, which H2f measured (D-MoE-32)
// So C vs B isolates the math, D vs C the number of reads in flight, and U = 32 vs U = 4 the idle
// SMs at the end of a launch (gemm1 has 45 working blocks per expert, gemm2 23, on 40 SMs).
//
// Correctness (before timing; a failure stops the run): A, C and D return wrapping integer sums of
// the weight bits, compared exactly with the host. A weight skipped or read twice changes them.
// B-copy == B bitwise, N repeats bitwise, and B and N vs E within 1e-5 normwise.
//
// Timing: CUDA events around one launch, 64 MB L2 scrub before each (outside the interval). Each
// iteration runs all kernels once in a freshly shuffled order, so no kernel always follows the
// same one (D-MoE-23 / D-MoE-25). --b2b repeats each kernel alone as a cross-check.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "backends/cuda/moe.h"
#include "tests/support/close_stats.h"

// Shared memory is sized at launch, so C, D2 and D4 are one kernel with different launches.
extern __shared__ __align__(16) unsigned char dyn_smem[];

namespace {

#define WR_CK(call)                                                             \
  do {                                                                          \
    const cudaError_t e__ = (call);                                             \
    if (e__ != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e__), \
                   __FILE__, __LINE__);                                         \
      std::exit(2);                                                             \
    }                                                                           \
  } while (0)

// Same constants as small_m_gemm_k in moe.cu.
constexpr int kSR = 8, kSCols = 128, kSWarps = 8, kSThreads = kSWarps * 32, kSKT = kSWarps * 32;

constexpr size_t kAsBytes = sizeof(float) * kSR * kSKT;                  // 8 KB
constexpr size_t kRedMathBytes = sizeof(float) * kSWarps * kSR * kSCols;  // 32 KB
constexpr size_t kRedReadBytes = sizeof(unsigned) * kSWarps * kSCols;     // 4 KB
constexpr size_t kSmem1 = kAsBytes + kRedMathBytes;  // 40 KB, what B uses: 1 block per SM
constexpr size_t kSmem2 = 28 * 1024;                 // 2 blocks per SM (64 KB of shared memory)
constexpr size_t kSmem4 = 14 * 1024;                 // 4 blocks per SM
constexpr size_t kSmemN = 48 * 1024;                 // N, declared in moe.cu: 1 block per SM
static_assert(kSmem4 >= kAsBytes + kRedReadBytes, "D4 needs As and red to fit");

// ---- B-copy: small_m_gemm_k (moe.cu), statement for statement; only the shared arrays are
// ---- carved out of dyn_smem instead of being declared.
__global__ void __launch_bounds__(kSThreads)
wr_stream_math_k(const float* __restrict__ A, const float* __restrict__ W, float* __restrict__ C,
                 const int* __restrict__ offsets, int K, int N, int max_m) {
  const int e = blockIdx.y;
  const int lo = offsets[e], m = offsets[e + 1] - lo;
  if (m == 0 || m > max_m) return;

  float(*As)[kSKT] = reinterpret_cast<float(*)[kSKT]>(dyn_smem);
  float(*red)[kSR][kSCols] = reinterpret_cast<float(*)[kSR][kSCols]>(dyn_smem + kAsBytes);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n0 = blockIdx.x * kSCols;
  const int col = n0 + lane * 4;
  const bool col_ok = col < N;
  const float* We = W + static_cast<size_t>(e) * K * N;
  const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int rc = 0; rc < m; rc += kSR) {
    const int rows = min(kSR, m - rc);
    const int row_base = lo + rc;
    float acc[kSR][4];
#pragma unroll
    for (int i = 0; i < kSR; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

    for (int k0 = 0; k0 < K; k0 += kSKT) {
#pragma unroll
      for (int p = 0; p < (kSR * kSKT / 4) / kSThreads; ++p) {
        const int q = tid + p * kSThreads;
        const int i = q / (kSKT / 4), kk = (q % (kSKT / 4)) * 4;
        const int k = k0 + kk;
        const float4 v =
            (i < rows && k < K)
                ? *reinterpret_cast<const float4*>(A + static_cast<size_t>(row_base + i) * K + k)
                : z;
        *reinterpret_cast<float4*>(&As[i][kk]) = v;
      }
      __syncthreads();
      const int kw = warp * 32;
#pragma unroll 4
      for (int t = 0; t < 32; ++t) {
        const int k = k0 + kw + t;
        if (k >= K) break;
        const float4 w = col_ok
            ? *reinterpret_cast<const float4*>(We + static_cast<size_t>(k) * N + col)
            : z;
#pragma unroll
        for (int i = 0; i < kSR; ++i) {
          const float a = As[i][kw + t];
          acc[i][0] = fmaf(a, w.x, acc[i][0]);
          acc[i][1] = fmaf(a, w.y, acc[i][1]);
          acc[i][2] = fmaf(a, w.z, acc[i][2]);
          acc[i][3] = fmaf(a, w.w, acc[i][3]);
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < kSR; ++i)
      *reinterpret_cast<float4*>(&red[warp][i][lane * 4]) =
          make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    __syncthreads();
    {
      const int i = tid >> 5, c4 = (tid & 31) * 4;
      float4 sum = *reinterpret_cast<const float4*>(&red[0][i][c4]);
#pragma unroll
      for (int w = 1; w < kSWarps; ++w) {
        const float4 v = *reinterpret_cast<const float4*>(&red[w][i][c4]);
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
      }
      const int c = n0 + c4;
      if (i < rows && c < N)
        *reinterpret_cast<float4*>(C + static_cast<size_t>(row_base + i) * N + c) = sum;
    }
    __syncthreads();
  }
}

// ---- C / D2 / D4: the same loads without the math. For each touched expert e:
//   out[e,c] = sum_k bits(W[e,k,c])                                  (mod 2^32), and for c % 4 == 0
//            + sum_{k % 32 == (c % 128) / 4} bits(A[row,k]),   row = first row of the pass
// The A term is one shared-memory read per thread and tile. It keeps the compiler from dropping
// the A staging, and it checks the staging too.
__global__ void __launch_bounds__(kSThreads)
wr_stream_read_k(const float* __restrict__ A, const float* __restrict__ W,
                 unsigned* __restrict__ out, const int* __restrict__ offsets, int K, int N,
                 int max_m) {
  const int e = blockIdx.y;
  const int lo = offsets[e], m = offsets[e + 1] - lo;
  if (m == 0 || m > max_m) return;

  unsigned(*As)[kSKT] = reinterpret_cast<unsigned(*)[kSKT]>(dyn_smem);
  unsigned(*red)[kSCols] = reinterpret_cast<unsigned(*)[kSCols]>(dyn_smem + kAsBytes);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n0 = blockIdx.x * kSCols;
  const int col = n0 + lane * 4;
  const bool col_ok = col < N;
  const float* We = W + static_cast<size_t>(e) * K * N;
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);

  for (int rc = 0; rc < m; rc += kSR) {
    const int rows = min(kSR, m - rc);
    const int row_base = lo + rc;
    uint4 acc = z;

    for (int k0 = 0; k0 < K; k0 += kSKT) {
#pragma unroll
      for (int p = 0; p < (kSR * kSKT / 4) / kSThreads; ++p) {
        const int q = tid + p * kSThreads;
        const int i = q / (kSKT / 4), kk = (q % (kSKT / 4)) * 4;
        const int k = k0 + kk;
        const uint4 v =
            (i < rows && k < K)
                ? *reinterpret_cast<const uint4*>(A + static_cast<size_t>(row_base + i) * K + k)
                : z;
        *reinterpret_cast<uint4*>(&As[i][kk]) = v;
      }
      __syncthreads();
      acc.x += As[0][tid];
      const int kw = warp * 32;
#pragma unroll 4
      for (int t = 0; t < 32; ++t) {
        const int k = k0 + kw + t;
        if (k >= K) break;
        const uint4 w = col_ok
            ? *reinterpret_cast<const uint4*>(We + static_cast<size_t>(k) * N + col)
            : z;
        acc.x += w.x; acc.y += w.y; acc.z += w.z; acc.w += w.w;
      }
      __syncthreads();
    }

    *reinterpret_cast<uint4*>(&red[warp][lane * 4]) = acc;
    __syncthreads();
    if (warp == 0 && col_ok) {
      uint4 sum = z;
#pragma unroll
      for (int w = 0; w < kSWarps; ++w) {
        const uint4 v = *reinterpret_cast<const uint4*>(&red[w][lane * 4]);
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
      }
      *reinterpret_cast<uint4*>(out + static_cast<size_t>(e) * N + col) = sum;
    }
    __syncthreads();
  }
}

// ---- A: read only. Block (b, u) reads 8 warps x 64 consecutive 512-byte chunks of expert
// ---- experts[u]; neighbouring warps read neighbouring chunks. out[u] = sum of the weight bits.
constexpr int kReadsPerWarp = 64;
constexpr long long kFloatsPerBlock = 128ll * kSWarps * kReadsPerWarp;

__global__ void wr_ceiling_k(const float* __restrict__ W, unsigned* __restrict__ out,
                             const int* __restrict__ experts, long long KN) {
  const int u = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const float* We = W + static_cast<size_t>(experts[u]) * KN;
  const long long base = blockIdx.x * kFloatsPerBlock + warp * 128 + lane * 4;
  uint4 acc = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 8
  for (int p = 0; p < kReadsPerWarp; ++p) {
    const long long i = base + static_cast<long long>(p) * (128 * kSWarps);
    if (i < KN) {
      const uint4 w = *reinterpret_cast<const uint4*>(We + i);
      acc.x += w.x; acc.y += w.y; acc.z += w.z; acc.w += w.w;
    }
  }
  unsigned s = acc.x + acc.y + acc.z + acc.w;
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) atomicAdd(&out[u], s);
}

// ---- host side -----------------------------------------------------------------------------

constexpr int kE = 32;
enum Kernel { kA, kB, kBCopy, kC, kD2, kD4, kEBlas, kN, kNumKernels };
const char* kernel_name(int k) {
  static const char* n[kNumKernels] = {"A", "B", "B-copy", "C", "D2", "D4", "E", "N"};
  return n[k];
}
size_t smem_bytes(int k) {
  return k == kC || k == kBCopy || k == kB ? kSmem1
         : k == kD2 ? kSmem2 : k == kD4 ? kSmem4 : k == kN ? kSmemN : 0;
}

// What the CUDA runtime says fits: blocks per SM and registers per thread. B is not visible from
// here (its kernel is private to moe.cu), so it is reported through its copy. N has no copy: only
// its shared memory is known, which allows 1 block. E is unknown.
struct Occupancy { int blocks = -1, regs = -1; };
Occupancy occupancy(int k) {
  Occupancy o;
  cudaFuncAttributes at{};
  if (k == kEBlas || k == kN) return o;
  if (k == kA) {
    WR_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o.blocks, wr_ceiling_k, kSThreads, 0));
    WR_CK(cudaFuncGetAttributes(&at, wr_ceiling_k));
  } else if (k == kB || k == kBCopy) {
    WR_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o.blocks, wr_stream_math_k, kSThreads,
                                                        smem_bytes(k)));
    WR_CK(cudaFuncGetAttributes(&at, wr_stream_math_k));
  } else {
    WR_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o.blocks, wr_stream_read_k, kSThreads,
                                                        smem_bytes(k)));
    WR_CK(cudaFuncGetAttributes(&at, wr_stream_read_k));
  }
  o.regs = at.numRegs;
  return o;
}

void fill(std::vector<float>& v, uint64_t seed, float scale) {
  uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
  for (float& x : v) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    x = scale * (static_cast<float>(s >> 40) * (2.0f / 16777216.0f) - 1.0f);
  }
}
unsigned bits(float f) {
  unsigned u;
  static_assert(sizeof(u) == sizeof(f), "32-bit float");
  std::memcpy(&u, &f, sizeof(u));
  return u;
}
double pct(std::vector<double> v, double p) {
  if (v.empty()) return -1.0;
  std::sort(v.begin(), v.end());
  return v[static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5)];
}
double mean(const std::vector<double>& v) {
  return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}
double cv(const std::vector<double>& v) {
  const double m = mean(v);
  double ss = 0;
  for (double x : v) ss += (x - m) * (x - m);
  return std::sqrt(ss / static_cast<double>(v.size())) / m;
}
std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) v.push_back(tok);
  return v;
}

template <class Tv>
Tv* dmalloc(size_t n) {
  Tv* p = nullptr;
  WR_CK(cudaMalloc(&p, n * sizeof(Tv)));
  return p;
}

// One case: U touched experts with one row each, on W[kE,K,N].
struct Case {
  int K, N, U;
  std::vector<int> experts, offsets;  // touched experts, ascending; offsets[kE + 1]
  const float *dA, *dW;
  float* dC;        // [U,N]
  unsigned* dout;   // [kE,N]
  int *dexperts, *doffsets;
  cudaStream_t s;
  cublasHandle_t cb;
};

void launch(const Case& c, int k) {
  const dim3 grid((c.N + kSCols - 1) / kSCols, kE);  // untouched experts exit at once
  const int max_m = mtrt::cuda::moe::kSmallMDefault;
  switch (k) {
    case kA: {
      const long long KN = static_cast<long long>(c.K) * c.N;
      const dim3 g(static_cast<unsigned>((KN + kFloatsPerBlock - 1) / kFloatsPerBlock), c.U);
      wr_ceiling_k<<<g, kSThreads, 0, c.s>>>(c.dW, c.dout, c.dexperts, KN);
      break;
    }
    case kB:
    case kN:
      mtrt::cuda::moe::grouped_gemm_hybrid(c.dA, c.dW, c.dC, c.doffsets, c.U, kE, c.K, c.N, c.s,
                                           max_m, /*small_cols=*/k == kB ? 128 : 64);
      break;
    case kBCopy:
      wr_stream_math_k<<<grid, kSThreads, kSmem1, c.s>>>(c.dA, c.dW, c.dC, c.doffsets, c.K, c.N,
                                                        max_m);
      break;
    case kEBlas:
      for (int u = 0; u < c.U; ++u)
        mtrt::cuda::moe::sgemm_rowmajor(
            c.cb, c.dA + static_cast<size_t>(u) * c.K,
            c.dW + static_cast<size_t>(c.experts[u]) * c.K * c.N,
            c.dC + static_cast<size_t>(u) * c.N, 1, c.N, c.K);
      break;
    default:
      wr_stream_read_k<<<grid, kSThreads, smem_bytes(k), c.s>>>(c.dA, c.dW, c.dout, c.doffsets,
                                                               c.K, c.N, max_m);
  }
  WR_CK(cudaGetLastError());
}

int g_pass = 0, g_fail = 0;
void report(const std::string& what, bool ok) {
  std::printf("[WEIGHT-READ] %-52s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
  (ok ? g_pass : g_fail)++;
}

void check_case(const Case& c, const std::string& name, const std::vector<float>& A,
                const std::vector<float>& W) {
  const size_t K = c.K, N = c.N;
  // host reference: column sums of the weight bits (+ the A term), and one sum per expert
  std::vector<unsigned> want_col(kE * N, 0xCDCDCDCDu), want_sum(c.U, 0u);
  for (int u = 0; u < c.U; ++u) {
    unsigned* col = want_col.data() + c.experts[u] * N;
    std::fill(col, col + N, 0u);
    const float* We = W.data() + c.experts[u] * K * N;
    for (size_t k = 0; k < K; ++k)
      for (size_t n = 0; n < N; ++n) col[n] += bits(We[k * N + n]);
    for (size_t n = 0; n < N; ++n) want_sum[u] += col[n];
    for (size_t k = 0; k < K; ++k)
      for (size_t n = (k % 32) * 4; n < N; n += kSCols) col[n] += bits(A[u * K + k]);
  }

  std::vector<unsigned> got(kE * N);
  for (int k : {int(kA), int(kC), int(kD2), int(kD4)}) {
    WR_CK(cudaMemset(c.dout, k == kA ? 0 : 0xCD, kE * N * sizeof(unsigned)));
    launch(c, k);
    WR_CK(cudaStreamSynchronize(c.s));
    WR_CK(cudaMemcpy(got.data(), c.dout, kE * N * sizeof(unsigned), cudaMemcpyDeviceToHost));
    const bool ok = k == kA ? std::equal(want_sum.begin(), want_sum.end(), got.begin())
                            : got == want_col;  // untouched experts must stay poisoned
    report(name + " " + kernel_name(k) + ": every weight read once", ok);
  }

  std::vector<std::vector<float>> out;
  for (int k : {int(kB), int(kBCopy), int(kEBlas), int(kN), int(kN)}) {
    WR_CK(cudaMemset(c.dC, 0xCD, c.U * N * sizeof(float)));
    launch(c, k);
    WR_CK(cudaStreamSynchronize(c.s));
    out.emplace_back(c.U * N);
    WR_CK(cudaMemcpy(out.back().data(), c.dC, c.U * N * sizeof(float), cudaMemcpyDeviceToHost));
  }
  report(name + " B-copy == B (bitwise)",
         std::memcmp(out[0].data(), out[1].data(), out[0].size() * sizeof(float)) == 0);
  report(name + " N repeats bitwise",
         std::memcmp(out[3].data(), out[4].data(), out[3].size() * sizeof(float)) == 0);
  for (int v : {0, 3}) {
    double d = 0, r = 0;
    for (size_t i = 0; i < out[v].size(); ++i) {
      mtrt::testing::keep_max(d, std::fabs(static_cast<double>(out[v][i]) - out[2][i]));
      mtrt::testing::keep_max(r, std::fabs(static_cast<double>(out[2][i])));
    }
    report(name + (v == 0 ? " B" : " N") + " vs E normwise <= 1e-5", d <= 1e-5 * r);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> shapes{"gemm1", "gemm2"};
  std::vector<int> Us{4, 32};
  int iters = 200, warmup = 20, b2b = 50;
  bool scrub = true, check_only = false;
  std::string sha = "unknown", csv_path;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--shape") shapes = split(next());
    else if (a == "--U") { Us.clear(); for (auto& s : split(next())) Us.push_back(std::stoi(s)); }
    else if (a == "--iters") iters = std::stoi(next());
    else if (a == "--warmup") warmup = std::stoi(next());
    else if (a == "--b2b") b2b = std::stoi(next());
    else if (a == "--no-scrub") scrub = false;
    else if (a == "--sha") sha = next();
    else if (a == "--csv") csv_path = next();
    else if (a == "--check") check_only = true;
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  if (iters < 1) { std::fprintf(stderr, "--iters must be >= 1\n"); return 2; }
  if (check_only) shapes = {"K-tail", "small"};

  int dev = 0, drv = 0, rt = 0, sm_clk = 0, mem_clk = 0, bus = 0, sms = 0, smem_max = 0;
  WR_CK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  WR_CK(cudaGetDeviceProperties(&prop, dev));
  WR_CK(cudaDriverGetVersion(&drv));
  WR_CK(cudaRuntimeGetVersion(&rt));
  WR_CK(cudaDeviceGetAttribute(&sm_clk, cudaDevAttrClockRate, dev));
  WR_CK(cudaDeviceGetAttribute(&mem_clk, cudaDevAttrMemoryClockRate, dev));
  WR_CK(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev));
  WR_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  WR_CK(cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlock, dev));
  char header[1024];
  std::snprintf(header, sizeof(header),
                "# device=%s sm_%d%d SMs=%d max_sm_clock_MHz=%d mem_clock_MHz=%d bus_bits=%d "
                "spec_bw_GBps=%.1f max_smem_bytes=%d driver=%d runtime=%d sha=%s\n"
                "# E=%d rows_per_expert=1 fp32 iters=%d warmup=%d b2b=%d l2_scrub=%d "
                "order=shuffled\n",
                prop.name, prop.major, prop.minor, sms, sm_clk / 1000, mem_clk / 1000, bus,
                2.0 * mem_clk * 1e3 * (bus / 8.0) / 1e9, smem_max, drv, rt, sha.c_str(), kE, iters,
                warmup, b2b, scrub ? 1 : 0);
  std::printf("%s", header);
  FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
  if (!csv_path.empty() && !csv) {
    std::fprintf(stderr, "cannot open %s\n", csv_path.c_str());
    return 2;
  }
  if (csv) {
    std::fputs(header, csv);
    std::fputs("shape,U,kernel,blocks_per_SM,smem_bytes,regs,p50_ms,p95_ms,mean_ms,cv,GBps,"
               "b2b_p50_ms\n", csv);
  }
  Occupancy occ[kNumKernels];
  std::printf("# per block:");
  for (int k = 0; k < kNumKernels; ++k) {
    occ[k] = occupancy(k);
    if (k != kEBlas && k != kN)
      std::printf(" %s: %d block(s)/SM, %zu B shared, %d regs;", kernel_name(k), occ[k].blocks,
                  smem_bytes(k), occ[k].regs);
  }
  std::printf("\n");
  // C must fit one block per SM like B, and D more, or the comparisons do not mean what they say.
  // Not a correctness failure: the timings below are still real, so they still run.
  if (occ[kBCopy].blocks != 1 || occ[kC].blocks != 1 || occ[kD2].blocks != 2 ||
      occ[kD4].blocks != 4)
    std::printf("WARNING: expected 1 / 1 / 2 / 4 blocks per SM for B-copy / C / D2 / D4; H2e "
                "cannot be judged from this run\n");

  cudaStream_t s = nullptr;
  WR_CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cublasHandle_t cb = nullptr;  // set up as in moe_layer.cpp
  void* ws = dmalloc<char>(32u << 20);
  if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS ||
      cublasSetStream(cb, s) != CUBLAS_STATUS_SUCCESS ||
      cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS ||
      cublasSetWorkspace(cb, ws, 32u << 20) != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "cuBLAS setup failed\n");
    return 2;
  }
  const size_t kScrub = 64u << 20;  // > T4's 4 MB L2
  void* scrub_buf = dmalloc<char>(kScrub);
  cudaEvent_t ev0, ev1;
  WR_CK(cudaEventCreate(&ev0));
  WR_CK(cudaEventCreate(&ev1));

  double h2f_b = 0, h2f_n = 0, h2f_spread = 0;  // H2f rule 1: gemm1 + gemm2 with 4 experts
  int h2f_rows = 0;
  for (const std::string& shape : shapes) {
    int K = 2880, N = 0;  // gpt-oss-20b: H = I = 2880
    if (shape == "gemm1") N = 5760;
    else if (shape == "gemm2") N = 2880;
    else if (shape == "K-tail") { K = 388; N = 300; }  // partial K tile and column slab
    else if (shape == "small") { K = 36; N = 68; }     // less than one tile and one slab
    else { std::fprintf(stderr, "unknown shape %s\n", shape.c_str()); return 2; }

    std::vector<float> W(static_cast<size_t>(kE) * K * N), A(static_cast<size_t>(kE) * K);
    fill(W, 2, std::sqrt(3.0f / K));
    fill(A, 7, 1.7f);
    float *dW = dmalloc<float>(W.size()), *dA = dmalloc<float>(A.size());
    WR_CK(cudaMemcpy(dW, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice));
    WR_CK(cudaMemcpy(dA, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice));
    float* dC = dmalloc<float>(static_cast<size_t>(kE) * N);
    unsigned* dout = dmalloc<unsigned>(static_cast<size_t>(kE) * N);
    int *dexperts = dmalloc<int>(kE), *doffsets = dmalloc<int>(kE + 1);

    for (const int U : Us) {
      Case c{};
      c.K = K; c.N = N; c.U = U; c.dA = dA; c.dW = dW; c.dC = dC; c.dout = dout;
      c.dexperts = dexperts; c.doffsets = doffsets; c.s = s; c.cb = cb;
      if (U == 4) c.experts = {1, 3, 4, 6};  // the same4 routing at T = 1
      else if (U == kE) { c.experts.resize(kE); std::iota(c.experts.begin(), c.experts.end(), 0); }
      else { std::fprintf(stderr, "--U must be 4 or %d\n", kE); return 2; }
      c.offsets.assign(kE + 1, 0);
      for (int e : c.experts) c.offsets[e + 1] = 1;
      for (int e = 0; e < kE; ++e) c.offsets[e + 1] += c.offsets[e];
      WR_CK(cudaMemcpy(dexperts, c.experts.data(), U * sizeof(int), cudaMemcpyHostToDevice));
      WR_CK(cudaMemcpy(doffsets, c.offsets.data(), (kE + 1) * sizeof(int),
                       cudaMemcpyHostToDevice));

      check_case(c, shape + " U=" + std::to_string(U), A, W);
      if (check_only || g_fail) continue;

      auto timed = [&](int k, int fill_byte) {
        if (scrub) WR_CK(cudaMemsetAsync(scrub_buf, fill_byte & 0xff, kScrub, s));
        WR_CK(cudaEventRecord(ev0, s));
        launch(c, k);
        WR_CK(cudaEventRecord(ev1, s));
        WR_CK(cudaEventSynchronize(ev1));  // outside the measured [ev0, ev1] interval
        float t_ms = 0.f;
        WR_CK(cudaEventElapsedTime(&t_ms, ev0, ev1));
        return static_cast<double>(t_ms);
      };
      std::vector<double> ms[kNumKernels], alone[kNumKernels];
      std::mt19937_64 rng(1234);
      int order[kNumKernels];
      std::iota(order, order + kNumKernels, 0);
      for (int it = 0; it < warmup + iters; ++it) {
        for (int i = kNumKernels - 1; i > 0; --i)
          std::swap(order[i], order[rng() % static_cast<uint64_t>(i + 1)]);
        for (int k : order) {
          const double t = timed(k, it);
          if (it >= warmup) ms[k].push_back(t);
        }
      }
      for (int k = 0; k < kNumKernels; ++k)
        for (int it = 0; it < b2b + 5 && b2b > 0; ++it) {
          const double t = timed(k, it);
          if (it >= 5) alone[k].push_back(t);
        }

      const double gb = static_cast<double>(U) * K * N * sizeof(float) / 1e9;
      double p50[kNumKernels], spread[kNumKernels];
      for (int k = 0; k < kNumKernels; ++k) {
        p50[k] = pct(ms[k], 0.5);
        spread[k] = pct(ms[k], 0.95) - p50[k];
        std::printf("%-5s U=%2d %-7s blocks/SM=%2d p50=%8.4f ms p95=%8.4f mean=%8.4f cv=%.3f  "
                    "%6.1f GB/s  alone p50=%8.4f ms\n",
                    shape.c_str(), U, kernel_name(k), occ[k].blocks, p50[k], pct(ms[k], 0.95),
                    mean(ms[k]), cv(ms[k]), gb / (p50[k] * 1e-3), pct(alone[k], 0.5));
        if (csv)
          std::fprintf(csv, "%s,%d,%s,%d,%zu,%d,%.4f,%.4f,%.4f,%.4f,%.1f,%.4f\n", shape.c_str(), U,
                       kernel_name(k), occ[k].blocks, smem_bytes(k), occ[k].regs, p50[k],
                       pct(ms[k], 0.95), mean(ms[k]), cv(ms[k]), gb / (p50[k] * 1e-3),
                       pct(alone[k], 0.5));
      }
      auto ratio = [&](const char* what, int x, int y) {
        std::printf("  %-34s %s/%s = %.3fx  (diff %+.4f ms, spread %.4f ms", what, kernel_name(x),
                    kernel_name(y), p50[x] / p50[y], p50[x] - p50[y],
                    std::max(spread[x], spread[y]));
        if (b2b > 0) std::printf(", alone %.3fx", pct(alone[x], 0.5) / pct(alone[y], 0.5));
        std::printf(")\n");
      };
      const int best_d = p50[kD2] <= p50[kD4] ? kD2 : kD4;
      ratio("control, should be 1.0:", kB, kBCopy);
      ratio("room to improve (rule 1, >= 1.10):", kB, kA);
      ratio("reads in flight (rule 2, >= 1.10):", kC, best_d);
      ratio("math cost (rule 3, < 1.10):", kB, kC);
      ratio("gap to cuBLAS:", kB, kEBlas);
      ratio("64-column blocks (H2f):", kB, kN);
      ratio("64-column gap to cuBLAS:", kN, kEBlas);
      if (U == 4 && (shape == "gemm1" || shape == "gemm2")) {
        h2f_b += p50[kB];
        h2f_n += p50[kN];
        h2f_spread += std::max(spread[kB], spread[kN]);
        ++h2f_rows;
      }
    }
    WR_CK(cudaFree(dW));
    WR_CK(cudaFree(dA));
    WR_CK(cudaFree(dC));
    WR_CK(cudaFree(dout));
    WR_CK(cudaFree(dexperts));
    WR_CK(cudaFree(doffsets));
  }
  std::printf("H2e is decided by the gemm1 U= 4 rows only.\n");
  if (h2f_rows == 2)
    std::printf("H2f rule 1, gemm1 + gemm2, U= 4: B %.4f ms / N %.4f ms = %.3fx (needs >= 1.05), "
                "diff %+.4f ms (needs > both spreads added, %.4f ms)\n",
                h2f_b, h2f_n, h2f_b / h2f_n, h2f_b - h2f_n, h2f_spread);
  std::printf("[WEIGHT-READ] %d passed, %d failed -> %s\n", g_pass, g_fail,
              g_fail ? "FAILED" : "all passed");

  WR_CK(cudaEventDestroy(ev0));
  WR_CK(cudaEventDestroy(ev1));
  WR_CK(cudaFree(scrub_buf));
  cublasDestroy(cb);
  WR_CK(cudaFree(ws));
  WR_CK(cudaStreamDestroy(s));
  if (csv) std::fclose(csv);
  return g_fail ? 1 : 0;
}
