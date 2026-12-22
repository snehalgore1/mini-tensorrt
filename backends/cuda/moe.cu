#include "backends/cuda/moe.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <cublas_v2.h>
#include <cuda_runtime.h>

// MoE routing / data-movement kernels for the GPU (docs/moe/GPU_DISPATCH_DESIGN.md). Each one
// mirrors a CPU kernel in src/ops/kernels_moe.cpp; backends/cuda/moe_cuda_test.cu checks the
// index outputs EXACTLY against the CPU kernels and the float outputs against the goldens.

namespace mtrt::cuda::moe {
namespace {

#define MOE_CK(call)                                                         \
  do {                                                                       \
    const cudaError_t e__ = (call);                                          \
    if (e__ != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                   cudaGetErrorString(e__), __FILE__, __LINE__);             \
      std::abort();                                                          \
    }                                                                        \
  } while (0)

constexpr int kThreads = 256;               // all block-per-row kernels; multiple of 32
constexpr int kWarps = kThreads / 32;
constexpr unsigned kFull = 0xffffffffu;
constexpr int kMaxLanesPerExpertSlot = 4;   // top-k supports E <= 32 * 4 = 128
constexpr int kMaxK = 8;

int grid_for(long long n) { return static_cast<int>((n + kThreads - 1) / kThreads); }

// Deterministic block-wide sum (fixed reduction tree). `red` is __shared__[kWarps].
template <class Tv>
__device__ Tv block_sum(Tv v, Tv* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) red[warp] = v;
  __syncthreads();
  Tv r = 0;
  if (warp == 0) {
    r = lane < kWarps ? red[lane] : Tv(0);
    for (int o = 16; o > 0; o >>= 1) r += __shfl_xor_sync(kFull, r, o);
    if (lane == 0) red[0] = r;
  }
  __syncthreads();
  r = red[0];
  __syncthreads();  // red may be reused by the caller right after
  return r;
}

// ---- RMSNorm: one block per row ------------------------------------------------------------
__global__ void rmsnorm_k(const float* x, const float* scale, float* t, int H, float eps) {
  __shared__ float red[kWarps];
  const float* row = x + static_cast<size_t>(blockIdx.x) * H;
  float* out = t + static_cast<size_t>(blockIdx.x) * H;
  float ss = 0.f;
  for (int j = threadIdx.x; j < H; j += blockDim.x) ss += row[j] * row[j];
  ss = block_sum(ss, red);
  const float inv = 1.0f / sqrtf(ss / static_cast<float>(H) + eps);
  for (int j = threadIdx.x; j < H; j += blockDim.x) out[j] = (row[j] * inv) * scale[j];
}

__global__ void add_row_bias_k(float* logits, const float* b, int n, int E) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) logits[i] += b[i % E];
}

// ---- Top-k + softmax: one warp per token ---------------------------------------------------
// Key order: larger value first; on equal values the LOWER expert index first (the CPU rule).
__device__ bool better(float va, int ia, float vb, int ib) {
  return va > vb || (va == vb && ia < ib);
}

__global__ void topk_softmax_k(const float* logits, float* w, int* idx, int T, int E, int k) {
  const int lane = threadIdx.x & 31;
  const int token = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (token >= T) return;  // warp-uniform: the whole warp leaves together
  const float* row = logits + static_cast<size_t>(token) * E;

  float v[kMaxLanesPerExpertSlot];
  bool live[kMaxLanesPerExpertSlot];
#pragma unroll
  for (int q = 0; q < kMaxLanesPerExpertSlot; ++q) {
    const int e = lane + 32 * q;
    live[q] = e < E;
    v[q] = live[q] ? row[e] : -INFINITY;
  }
  float win_v[kMaxK];
  int win_i[kMaxK];
  for (int r = 0; r < k; ++r) {
    float bv = -INFINITY;
    int bi = INT_MAX;  // "no candidate": loses every comparison against a live one
#pragma unroll
    for (int q = 0; q < kMaxLanesPerExpertSlot; ++q) {
      const int e = lane + 32 * q;
      if (live[q] && better(v[q], e, bv, bi)) { bv = v[q]; bi = e; }
    }
    for (int o = 16; o > 0; o >>= 1) {  // butterfly: every lane ends with the warp winner
      const float ov = __shfl_xor_sync(kFull, bv, o);
      const int oi = __shfl_xor_sync(kFull, bi, o);
      if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
#pragma unroll
    for (int q = 0; q < kMaxLanesPerExpertSlot; ++q)
      if (lane + 32 * q == bi) live[q] = false;  // the owner drops the winner
    win_v[r] = bv;
    win_i[r] = bi;
  }
  if (lane == 0) {
    float ex[kMaxK];
    float sum = 0.f;
    for (int r = 0; r < k; ++r) {
      ex[r] = expf(win_v[r] - win_v[0]);
      sum += ex[r];
    }
    for (int r = 0; r < k; ++r) {
      w[static_cast<size_t>(token) * k + r] = ex[r] / sum;
      idx[static_cast<size_t>(token) * k + r] = win_i[r];
    }
  }
}

// ---- Dispatch: rank by counting, one block per expert ---------------------------------------
__global__ void dispatch_k(const int* idx, int* src, int* inv, int* offsets, int Tk, int E) {
  __shared__ int red[kWarps];
  __shared__ int warp_cnt[kWarps];
  const int e = blockIdx.x;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

  // Pass 1: start of this expert's rows = number of assignments with a smaller expert id.
  int smaller = 0;
  for (int a = threadIdx.x; a < Tk; a += blockDim.x) smaller += idx[a] < e ? 1 : 0;
  const int start = block_sum(smaller, red);
  if (threadIdx.x == 0) {
    offsets[e] = start;
    if (e == E - 1) offsets[E] = Tk;
  }

  // Pass 2: stable compaction. Chunks of blockDim assignments in ascending a; inside a chunk,
  // rank = (matches in earlier warps) + (matches in earlier lanes of my warp).
  int cursor = 0;
  for (int base = 0; base < Tk; base += blockDim.x) {  // uniform trip count for all threads
    const int a = base + threadIdx.x;
    const bool pred = a < Tk && idx[a] == e;
    const unsigned ballot = __ballot_sync(kFull, pred);
    if (lane == 0) warp_cnt[warp] = __popc(ballot);
    __syncthreads();
    int before = 0, total = 0;
    for (int i = 0; i < kWarps; ++i) {
      const int c = warp_cnt[i];
      if (i < warp) before += c;
      total += c;
    }
    if (pred) {
      const int j = start + cursor + before + __popc(ballot & ((1u << lane) - 1u));
      src[j] = a;
      inv[a] = j;
    }
    cursor += total;
    __syncthreads();  // warp_cnt is rewritten by the next chunk
  }
}

// ---- Row gather, expert bias, SwiGLU, combine, add -----------------------------------------
__global__ void gather_rows_k(const float* t, const int* src, float* ts, int H, int k) {
  const int j = blockIdx.x;
  const float* in = t + static_cast<size_t>(src[j] / k) * H;
  float* out = ts + static_cast<size_t>(j) * H;
  if ((H & 3) == 0) {  // rows are 16-byte aligned when H % 4 == 0 (cudaMalloc is 256-aligned)
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);
    for (int c = threadIdx.x; c < H / 4; c += blockDim.x) out4[c] = in4[c];
  } else {
    for (int c = threadIdx.x; c < H; c += blockDim.x) out[c] = in[c];
  }
}

__global__ void add_expert_bias_k(float* C, const float* b, const int* idx, const int* src,
                                  int N) {
  const int j = blockIdx.x;
  const int e = idx[src[j]];
  float* row = C + static_cast<size_t>(j) * N;
  const float* bias = b + static_cast<size_t>(e) * N;
  for (int c = threadIdx.x; c < N; c += blockDim.x) row[c] += bias[c];
}

__global__ void swiglu_k(const float* h, float* a, long long n, int I, float alpha,
                         float limit) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const long long r = i / I, j = i % I;
  const float* row = h + r * 2LL * I;
  const float g = fminf(row[2 * j], limit);
  const float l = fminf(fmaxf(row[2 * j + 1], -limit), limit);
  const float sig = 1.0f / (1.0f + expf(-alpha * g));
  a[i] = g * sig * (l + 1.0f);
}

__global__ void combine_k(const float* y, const int* inv, const float* w, float* m, int H,
                          int k) {
  const int t = blockIdx.x;
  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    float acc = 0.f;
    for (int s = 0; s < k; ++s) {  // fixed slot order, same as the CPU kernel
      const int j = inv[t * k + s];
      const float v = w[t * k + s] * y[static_cast<size_t>(j) * H + c];
      acc = s == 0 ? v : acc + v;
    }
    m[static_cast<size_t>(t) * H + c] = acc;
  }
}

__global__ void add_k(const float* a, const float* b, float* out, long long n) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}


// ---- V1 grouped GEMM (D-MoE-22) ------------------------------------------------------------
// Block tile 64 x 128 x 8, 256 threads; thread (ty, tx) = (tid / 16, tid % 16) owns rows
// ty*4 .. ty*4+3 and columns tx*4 .. tx*4+3 and 64+tx*4 .. 64+tx*4+3 of the tile (4 x 8
// accumulators). blockIdx.x = column tile, blockIdx.y = row-tile SLOT; slot -> (expert, rows)
// is resolved from offsets in shared memory, so the host never needs the routing.
constexpr int kGBM = 64, kGBN = 128, kGBK = 8, kGThreads = 256, kGPadA = 4;
constexpr int kGMaxE = 128;

__global__ void __launch_bounds__(kGThreads)
grouped_gemm_k(const float* __restrict__ A, const float* __restrict__ W, float* __restrict__ C,
               const int* __restrict__ offsets, int E, int K, int N, int skip_m) {
  __shared__ int s_off[kGMaxE + 1];
  __shared__ int s_e, s_row0, s_row1;
  __shared__ __align__(16) float As[2][kGBK][kGBM + kGPadA];  // A tile, transposed (k-major)
  __shared__ __align__(16) float Bs[2][kGBK][kGBN];

  const int tid = threadIdx.x;
  for (int i = tid; i <= E; i += kGThreads) s_off[i] = offsets[i];
  __syncthreads();
  if (tid == 0) {
    // Walk the experts' row tiles in order: slot -> (expert, first row). Empty experts, and
    // experts with <= skip_m rows (served by small_m_gemm_k, D-MoE-24), own none.
    int slot = blockIdx.y, e_hit = -1, r0 = 0, r1 = 0;
    for (int e = 0; e < E; ++e) {
      const int lo = s_off[e], m = s_off[e + 1] - lo;
      const int nt = m <= skip_m ? 0 : (m + kGBM - 1) / kGBM;
      if (slot < nt) { e_hit = e; r0 = lo + slot * kGBM; r1 = s_off[e + 1]; break; }
      slot -= nt;
    }
    s_e = e_hit; s_row0 = r0; s_row1 = r1;
  }
  __syncthreads();
  const int e = s_e;
  if (e < 0) return;  // slot past the real tile count (uniform across the block)
  const int row0 = s_row0, row_end = min(s_row1, row0 + kGBM);
  const int n0 = blockIdx.x * kGBN;
  const float* We = W + static_cast<size_t>(e) * K * N;

  // Load mapping. A: threads 0..127 each load one float4 (row tid/2, k (tid%2)*4).
  //               B: every thread loads one float4 (k tid/32, col (tid%32)*4).
  const int a_row = tid >> 1, a_k = (tid & 1) * 4;
  const int b_k = tid >> 5, b_col = (tid & 31) * 4;
  const bool a_loader = tid < (kGBM * kGBK / 4);
  const int a_r = row0 + a_row;
  const int b_c = n0 + b_col;
  float4 ra = make_float4(0.f, 0.f, 0.f, 0.f), rb = ra;

  // K % 4 == 0 and N % 4 == 0, so each float4 is entirely inside or entirely outside.
  auto load = [&](int k0) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    if (a_loader) {
      const int kk = k0 + a_k;
      ra = (a_r < row_end && kk < K)
               ? *reinterpret_cast<const float4*>(A + static_cast<size_t>(a_r) * K + kk)
               : z;
    }
    const int kk = k0 + b_k;
    rb = (kk < K && b_c < N)
             ? *reinterpret_cast<const float4*>(We + static_cast<size_t>(kk) * N + b_c)
             : z;
  };
  auto store = [&](int buf) {
    if (a_loader) {
      As[buf][a_k + 0][a_row] = ra.x;
      As[buf][a_k + 1][a_row] = ra.y;
      As[buf][a_k + 2][a_row] = ra.z;
      As[buf][a_k + 3][a_row] = ra.w;
    }
    *reinterpret_cast<float4*>(&Bs[buf][b_k][b_col]) = rb;
  };

  const int tx = tid & 15, ty = tid >> 4;
  float acc[4][8];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;

  const int nk = (K + kGBK - 1) / kGBK;
  load(0);
  store(0);
  __syncthreads();
  for (int t = 0; t < nk; ++t) {
    const int cur = t & 1;
    if (t + 1 < nk) load((t + 1) * kGBK);  // prefetch into registers, overlaps the math below
#pragma unroll
    for (int kk = 0; kk < kGBK; ++kk) {
      const float4 a = *reinterpret_cast<const float4*>(&As[cur][kk][ty * 4]);
      const float4 b0 = *reinterpret_cast<const float4*>(&Bs[cur][kk][tx * 4]);
      const float4 b1 = *reinterpret_cast<const float4*>(&Bs[cur][kk][64 + tx * 4]);
      const float av[4] = {a.x, a.y, a.z, a.w};
      const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
    }
    // The other buffer was last read in iteration t-1, which ended with a barrier.
    if (t + 1 < nk) store(cur ^ 1);
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = row0 + ty * 4 + i;
    if (r >= row_end) continue;
    float* crow = C + static_cast<size_t>(r) * N;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = n0 + h * 64 + tx * 4;
      if (c < N)
        *reinterpret_cast<float4*>(crow + c) =
            make_float4(acc[i][h * 4 + 0], acc[i][h * 4 + 1], acc[i][h * 4 + 2],
                        acc[i][h * 4 + 3]);
    }
  }
}

// ---- V1 small-M path (D-MoE-24) -------------------------------------------------------------
// One block per (128-column slab, expert); only experts with 1..max_m rows do work (max_m is
// the hybrid's threshold, kSmallMDefault = 16 since D-MoE-28; at most kSmallMMax = 32). The
// expert's rows are processed kSR at a time. Per pass, K is walked in tiles of kSKT: the block
// stages the kSR A rows of the tile in shared memory, then warp w handles tile rows
// [w*32, w*32+32): each lane reads 4 columns of W as one float4 per k and updates kSR x 4
// accumulators, so every weight is read once per pass. The 8 warps' partial sums are then
// added in a fixed order through shared memory (bitwise repeatable).
constexpr int kSR = 8;        // rows per pass
constexpr int kSCols = 128;   // columns per block (32 lanes x float4)
constexpr int kSWarps = 8;
constexpr int kSThreads = kSWarps * 32;
constexpr int kSKT = kSWarps * 32;  // K tile: 32 k per warp

__global__ void __launch_bounds__(kSThreads)
small_m_gemm_k(const float* __restrict__ A, const float* __restrict__ W, float* __restrict__ C,
               const int* __restrict__ offsets, int K, int N, int max_m) {
  const int e = blockIdx.y;
  const int lo = offsets[e], m = offsets[e + 1] - lo;
  if (m == 0 || m > max_m) return;  // uniform across the block

  __shared__ __align__(16) float As[kSR][kSKT];
  __shared__ __align__(16) float red[kSWarps][kSR][kSCols];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n0 = blockIdx.x * kSCols;
  const int col = n0 + lane * 4;
  const bool col_ok = col < N;  // N % 4 == 0: a float4 is all in or all out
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
      // Stage A[rows, k0 .. k0+kSKT) (zero past the rows and past K): kSR*kSKT/4 float4s.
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
        if (k >= K) break;  // warp-uniform
        const float4 w = col_ok
            ? *reinterpret_cast<const float4*>(We + static_cast<size_t>(k) * N + col)
            : z;
#pragma unroll
        for (int i = 0; i < kSR; ++i) {
          const float a = As[i][kw + t];  // same address across the warp: broadcast
          acc[i][0] = fmaf(a, w.x, acc[i][0]);
          acc[i][1] = fmaf(a, w.y, acc[i][1]);
          acc[i][2] = fmaf(a, w.z, acc[i][2]);
          acc[i][3] = fmaf(a, w.w, acc[i][3]);
        }
      }
      __syncthreads();  // As is overwritten by the next tile
    }

    // Cross-warp reduction in a fixed order: thread -> (row tid/32, columns (tid%32)*4 .. +3).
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
    __syncthreads();  // red is reused by the next pass
  }
}

}  // namespace

void rmsnorm(const float* x, const float* scale, float* t, int T, int H, float eps,
             cudaStream_t s) {
  if (T == 0) return;
  rmsnorm_k<<<T, kThreads, 0, s>>>(x, scale, t, H, eps);
  MOE_CK(cudaGetLastError());
}

void add_row_bias(float* logits, const float* b, int T, int E, cudaStream_t s) {
  const int n = T * E;
  if (n == 0) return;
  add_row_bias_k<<<grid_for(n), kThreads, 0, s>>>(logits, b, n, E);
  MOE_CK(cudaGetLastError());
}

void topk_softmax(const float* logits, float* w, int* idx, int T, int E, int k,
                  cudaStream_t s) {
  if (E > 32 * kMaxLanesPerExpertSlot || k < 1 || k > kMaxK || k > E) {
    std::fprintf(stderr, "moe::topk_softmax: need E <= 128 and 1 <= k <= min(8, E)\n");
    std::abort();
  }
  if (T == 0) return;
  topk_softmax_k<<<(T + kWarps - 1) / kWarps, kThreads, 0, s>>>(logits, w, idx, T, E, k);
  MOE_CK(cudaGetLastError());
}

void dispatch(const int* idx, int* src, int* inv, int* offsets, int Tk, int E,
              cudaStream_t s) {
  dispatch_k<<<E, kThreads, 0, s>>>(idx, src, inv, offsets, Tk, E);
  MOE_CK(cudaGetLastError());
}

void gather_rows(const float* t, const int* src, float* t_sorted, int Tk, int H, int k,
                 cudaStream_t s) {
  if (Tk == 0) return;
  gather_rows_k<<<Tk, kThreads, 0, s>>>(t, src, t_sorted, H, k);
  MOE_CK(cudaGetLastError());
}

void add_expert_bias(float* C, const float* b, const int* idx, const int* src, int Tk, int N,
                     cudaStream_t s) {
  if (Tk == 0) return;
  add_expert_bias_k<<<Tk, kThreads, 0, s>>>(C, b, idx, src, N);
  MOE_CK(cudaGetLastError());
}

void swiglu_interleaved(const float* h, float* a, int R, int I, float alpha, float limit,
                        cudaStream_t s) {
  const long long n = static_cast<long long>(R) * I;
  if (n == 0) return;
  swiglu_k<<<grid_for(n), kThreads, 0, s>>>(h, a, n, I, alpha, limit);
  MOE_CK(cudaGetLastError());
}

void combine(const float* y_sorted, const int* inv, const float* w, float* m, int T, int H,
             int k, cudaStream_t s) {
  if (T == 0) return;
  combine_k<<<T, kThreads, 0, s>>>(y_sorted, inv, w, m, H, k);
  MOE_CK(cudaGetLastError());
}

void add(const float* a, const float* b, float* out, int n, cudaStream_t s) {
  if (n == 0) return;
  add_k<<<grid_for(n), kThreads, 0, s>>>(a, b, out, n);
  MOE_CK(cudaGetLastError());
}

namespace {

void check_grouped_args(int K, int N, int E, const char* who) {
  if (K % 4 != 0 || N % 4 != 0 || E < 1 || E > kGMaxE || K <= 0 || N <= 0) {
    std::fprintf(stderr, "%s: needs K%%4==0, N%%4==0, 1<=E<=%d (K=%d N=%d E=%d)\n", who, kGMaxE,
                 K, N, E);
    std::abort();
  }
}

void launch_tiled(const float* A, const float* W, float* C, const int* offsets, int Tk, int E,
                  int K, int N, int skip_m, cudaStream_t s) {
  if (Tk == 0) return;
  check_grouped_args(K, N, E, "moe::grouped_gemm");
  // Upper bound on sum_e ceil(m_e / BM): each non-empty expert adds at most one partial tile.
  const long long slots = (Tk + kGBM - 1) / kGBM + std::min(E, Tk);
  if (slots > 65535) {
    std::fprintf(stderr, "moe::grouped_gemm: Tk=%d needs %lld row slots (> 65535)\n", Tk, slots);
    std::abort();
  }
  const dim3 grid((N + kGBN - 1) / kGBN, static_cast<unsigned>(slots));
  grouped_gemm_k<<<grid, kGThreads, 0, s>>>(A, W, C, offsets, E, K, N, skip_m);
  MOE_CK(cudaGetLastError());
}

}  // namespace

void grouped_gemm(const float* A, const float* W, float* C, const int* offsets, int Tk, int E,
                  int K, int N, cudaStream_t s) {
  launch_tiled(A, W, C, offsets, Tk, E, K, N, /*skip_m=*/0, s);
}

void grouped_gemm_hybrid(const float* A, const float* W, float* C, const int* offsets, int Tk,
                         int E, int K, int N, cudaStream_t s, int small_m_max) {
  if (Tk == 0) return;
  check_grouped_args(K, N, E, "moe::grouped_gemm_hybrid");
  if (small_m_max < 1 || small_m_max > kSmallMMax) {
    std::fprintf(stderr, "moe::grouped_gemm_hybrid: small_m_max=%d not in [1, %d]\n",
                 small_m_max, kSmallMMax);
    std::abort();
  }
  // Small experts first, then the tiled kernel for the rest; both read offsets on the device.
  const dim3 grid((N + kSCols - 1) / kSCols, static_cast<unsigned>(E));
  small_m_gemm_k<<<grid, kSThreads, 0, s>>>(A, W, C, offsets, K, N, small_m_max);
  MOE_CK(cudaGetLastError());
  launch_tiled(A, W, C, offsets, Tk, E, K, N, /*skip_m=*/small_m_max, s);
}

// cuBLAS is column-major: computing the column-major product of the same buffers with
// M<->N and A<->B swapped writes C row-major (same trick as kernels.cu matmul()).
void sgemm_rowmajor(cublasHandle_t h, const float* A, const float* B, float* C, int M, int N,
                    int K) {
  const float alpha = 1.0f, beta = 0.0f;
  const cublasStatus_t st =
      cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
  if (st != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "moe::sgemm_rowmajor: cublasSgemm failed (%d)\n", static_cast<int>(st));
    std::abort();
  }
}

}  // namespace mtrt::cuda::moe
