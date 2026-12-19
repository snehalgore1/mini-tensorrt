#pragma once

// Tolerance support for whole-MoE-layer comparisons (docs/ENGINEERING_DECISIONS.md D-MoE-10),
// shared by tests/moe_test.cpp (CPU) and backends/cuda/moe_cuda_test.cu (GPU). gtest-free.

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "tests/support/npy.h"

namespace mtrt::testing {

// Per-element size of what was SUMMED to produce each layer output (not the size of the
// result):   mag[t,c] = |x[t,c]| + sum_s w[t,s] * ( sum_i |a[j,i]| |W2t[e,i,c]| + |b2[e,c]| )
// with j = inv[t*k+s], e = idx[t,s]. FP32 summation error scales with sum|term|, and it
// does not shrink when the terms cancel. The clamp case has outputs ~6 built from terms
// ~585 (100x cancellation), so a |ref|-relative tolerance would fail on pure rounding noise.
// Whole-layer comparisons therefore use |d| <= atol + rtol*mag. A real bug (wrong expert or
// wrong column) produces errors on the order of mag itself, i.e. ~1e5x this tolerance.
inline std::vector<float> layer_term_magnitude(const std::string& c) {
  auto G = [&](const char* n) { return load_golden("moe_" + c + "_" + n); };
  NpyArray x = G("x"), w = G("w"), a = G("a"), w2t = G("w2t"), b2 = G("b2");
  NpyArray inv = load_golden_i32("moe_" + c + "_inv"), idx = load_golden_i32("moe_" + c + "_idx");
  const int64_t T = x.shape[0], H = x.shape[1], k = w.shape[1], I = a.shape[1];
  std::vector<float> mag(static_cast<size_t>(T * H));
  for (int64_t t = 0; t < T; ++t)
    for (int64_t col = 0; col < H; ++col) {
      double acc = std::abs(x.data[t * H + col]);
      for (int64_t s = 0; s < k; ++s) {
        const int64_t j = inv.idata[t * k + s], e = idx.idata[t * k + s];
        double dot = std::abs(b2.data[e * H + col]);
        for (int64_t i = 0; i < I; ++i)
          dot += std::abs(a.data[j * I + i]) * std::abs(w2t.data[(e * I + i) * H + col]);
        acc += w.data[t * k + s] * dot;
      }
      mag[static_cast<size_t>(t * H + col)] = static_cast<float>(acc);
    }
  return mag;
}

// The same rule for ONE expert GEMM (+bias) stage on expert-sorted rows (D-MoE-21):
//   mag[r,c] = |b[e,c]| + sum_i |in[r,i]| |wT[e,i,c]|,   e = the expert whose segment
//   offsets[e] <= r < offsets[e+1] holds row r.  in is [rows, K], wT is [E, K, N], b is [E, N].
// Used for the per-stage gemm1 (K=H, N=2I) and gemm2 (K=I, N=H) checks: a |ref|-relative
// gate reports cuBLAS-vs-PyTorch summation-order noise as a violation when terms cancel.
inline std::vector<float> expert_gemm_term_magnitude(const std::vector<float>& in,
                                                     const std::vector<float>& wT,
                                                     const std::vector<float>& b,
                                                     const std::vector<int>& offsets,
                                                     int64_t K, int64_t N) {
  const int64_t E = static_cast<int64_t>(offsets.size()) - 1;
  const int64_t rows = offsets.back();
  std::vector<float> mag(static_cast<size_t>(rows * N));
  for (int64_t e = 0; e < E; ++e)
    for (int64_t r = offsets[e]; r < offsets[e + 1]; ++r)
      for (int64_t col = 0; col < N; ++col) {
        double acc = std::abs(b[e * N + col]);
        for (int64_t i = 0; i < K; ++i)
          acc += std::abs(in[r * K + i]) * std::abs(wT[(e * K + i) * N + col]);
        mag[static_cast<size_t>(r * N + col)] = static_cast<float>(acc);
      }
  return mag;
}

}  // namespace mtrt::testing
