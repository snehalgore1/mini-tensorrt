#pragma once

// GPT-OSS MoE layer on the GPU: the routing / data-movement kernels shared by every 1B variant
// (docs/moe/GPU_DISPATCH_DESIGN.md, approved at Checkpoint 3), plus a row-major cuBLAS SGEMM.
//
// Rules (GPU_DISPATCH_DESIGN.md §5):
// - every launcher takes an explicit stream; nothing here touches the legacy default stream
// - no launcher allocates, copies to/from the host, or synchronizes
// All pointers are DEVICE pointers, row-major, contiguous. Index tensors are int32.

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace mtrt::cuda::moe {

// t[T,H] = x * 1/sqrt(mean(x^2) + eps) * scale. One block per row, fp32 tree reduction.
void rmsnorm(const float* x, const float* scale, float* t, int T, int H, float eps,
             cudaStream_t s);

// logits[T,E] += b[E] (router bias), in place.
void add_row_bias(float* logits, const float* b, int T, int E, cudaStream_t s);

// Per token: the k largest logits, sorted descending, ties to the LOWER expert index, then a
// softmax over those k. One warp per token. Requires E <= 128, k <= 8, finite logits.
void topk_softmax(const float* logits, float* w, int* idx, int T, int E, int k,
                  cudaStream_t s);

// Stable grouping of the Tk = T*k assignments (a = token*k + slot) by expert, "rank by
// counting": one block per expert, no atomics, no workspace, one launch.
//   offsets[e] = #{a : idx[a] < e},  offsets[E] = Tk
//   src[j] = a for the j-th row (ascending a within an expert),  inv[src[j]] = j
// Output is identical to the CPU MoEDispatch kernel (a stable sort is unique).
void dispatch(const int* idx, int* src, int* inv, int* offsets, int Tk, int E,
              cudaStream_t s);

// t_sorted[j,:] = t[src[j] / k, :]. One block per sorted row.
void gather_rows(const float* t, const int* src, float* t_sorted, int Tk, int H, int k,
                 cudaStream_t s);

// C[j,:] += b[e,:] with e = idx[src[j]] (the expert that owns sorted row j).
void add_expert_bias(float* C, const float* b, const int* idx, const int* src, int Tk, int N,
                     cudaStream_t s);

// a[r,j] = g*sigmoid(alpha*g)*(l+1), g = min(h[r,2j], limit), l = clamp(h[r,2j+1], +-limit).
void swiglu_interleaved(const float* h, float* a, int R, int I, float alpha, float limit,
                        cudaStream_t s);

// m[t,:] = sum_{s=0..k-1} w[t,s] * y_sorted[inv[t*k+s], :], fixed slot order, one writer.
void combine(const float* y_sorted, const int* inv, const float* w, float* m, int T, int H,
             int k, cudaStream_t s);

// out[i] = a[i] + b[i].
void add(const float* a, const float* b, float* out, int n, cudaStream_t s);

// V1 expert GEMM (D-MoE-22): for every expert e, rows [offsets[e], offsets[e+1]) of
//   C[Tk,N] = A[Tk,K] @ W[e]   (W is [E,K,N] row-major)
// in ONE launch that reads `offsets` on the device: no host copy, no sync. Rows of empty experts
// do not exist, so every row of C in [0, Tk) is written exactly once. Bitwise repeatable, not
// bitwise equal to cuBLAS. Requires K % 4 == 0, N % 4 == 0, E <= 128. Aborts otherwise.
void grouped_gemm(const float* A, const float* W, float* C, const int* offsets, int Tk, int E,
                  int K, int N, cudaStream_t s);

// Small-M threshold of the hybrid: experts with 1..small_m_max rows take the streaming kernel.
// 16 since D-MoE-28 (at most two passes over the weights). 32 (D-MoE-24) measured too high and 8
// (D-MoE-26) too low.
constexpr int kSmallMDefault = 16;
constexpr int kSmallMMax = 32;

// Columns per block of the streaming kernel (D-MoE-32). Auto takes 64 for at most
// kSmallNarrowMaxTk rows in all, where few experts are used and 128-column blocks leave SMs idle
// at the end of a launch, and 128 otherwise. The host knows Tk, so choosing needs no sync.
constexpr int kSmallColsAuto = 0;
constexpr int kSmallNarrowMaxTk = 16;

// V1 with the small-M path (D-MoE-24): the same contract as grouped_gemm, as two launches that
// each read offsets on the device. Experts with 1..small_m_max rows go to a weight-streaming
// kernel that reads each weight once per 8 rows; larger experts go to grouped_gemm's tiled
// kernel. No host copy, no sync, bitwise repeatable. Aborts unless 1 <= small_m_max <= 32 and
// small_cols is auto, 64 or 128.
void grouped_gemm_hybrid(const float* A, const float* W, float* C, const int* offsets, int Tk,
                         int E, int K, int N, cudaStream_t s,
                         int small_m_max = kSmallMDefault, int small_cols = kSmallColsAuto);

// Row-major C[M,N] = A[M,K] @ B[K,N] with cuBLAS. The handle must already be bound to the
// intended stream (cublasSetStream) and given a fixed workspace (cublasSetWorkspace) so that
// cuBLAS never allocates in a timed path. Aborts on error.
void sgemm_rowmajor(cublasHandle_t h, const float* A, const float* B, float* C, int M, int N,
                    int K);

}  // namespace mtrt::cuda::moe
