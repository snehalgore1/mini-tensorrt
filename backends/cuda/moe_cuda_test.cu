// GPU MoE tests (Milestone 1B, before any variant is timed; GPU_DISPATCH_DESIGN.md §8).
//
//   1. Per-kernel goldens: each GPU kernel gets its stage's GOLDEN inputs, for all 5 MoE cases.
//      Index outputs (idx, src, inv, offsets) and t_sorted (a pure copy) must be EXACT;
//      float outputs use the combined tolerance with max abs / max rel reported (D-MoE-10);
//      the two expert GEMM stages use the term-magnitude gate (D-MoE-21).
//   2. Dispatch vs the CPU MoEDispatch kernel, EXACT, on random routings (uniform, same-4,
//      T = 1 .. 4096, E = 8 / 32 / 128, Tk not a multiple of the block size), with the device
//      outputs poisoned (0xFF) before every launch so an unwritten slot cannot hide.
//   3. Top-k vs the CPU MoETopK kernel on tie-heavy integer logits: idx EXACT.
//   4. Whole layer, V0 and V0-oracle: out vs golden (term-magnitude gate), V0 == V0-oracle
//      bitwise, 10 repeated runs bitwise identical, and forced routing == model routing. Each V1
//      variant must also run its own row threshold and block width (variant_settings).
//   5. The V1 expert GEMMs -- tiled (V1-tiled, D-MoE-22) and hybrid with the small-M path at
//      three thresholds (V1: 16, D-MoE-28; V1-sm8; V1-sm32) and two block widths (V1: 128
//      columns; V1-narrow: 64 at small T, D-MoE-32) -- vs a host double reference on random
//      segmentations (empty experts, tile-crossing segments, small-M threshold edges
//      m = 1/8/9/16/17/32/33, small and large experts in one call, fewer rows than experts,
//      K tail, partial column tiles, Tk = 1, E = 128, GPT-OSS shapes), output poisoned, two runs
//      bitwise equal, and V1 must take 128 columns at every size (D-MoE-34). V1-tiled and V1
//      are also checked on the golden stage inputs (1.); every V1 variant as a whole layer (4.).
//
// Run: ./build/backends/cuda/moe_cuda_test   (exit 0 = all pass). Also under compute-sanitizer.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "backends/cuda/moe.h"
#include "backends/cuda/moe_layer.h"
#include "mtrt/node.h"
#include "mtrt/op_context.h"
#include "mtrt/registry.h"
#include "mtrt/tensor.h"
#include "tests/support/close_stats.h"
#include "tests/support/moe_tolerance.h"
#include "tests/support/npy.h"

using namespace mtrt;
using namespace mtrt::testing;
namespace gm = mtrt::cuda::moe;

namespace {

int g_fail = 0, g_pass = 0;
constexpr float kRtol = 1e-5f, kAtol = 1e-6f;

#define CK(call)                                                             \
  do {                                                                       \
    const cudaError_t e__ = (call);                                          \
    if (e__ != cudaSuccess) {                                                \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e__),       \
                  __FILE__, __LINE__);                                       \
      std::exit(2);                                                          \
    }                                                                        \
  } while (0)

void report(const std::string& name, bool ok, const std::string& detail = "") {
  std::printf("[MOE-CUDA] %-46s %s  %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
  (ok ? g_pass : g_fail)++;
}

template <class Tv>
Tv* up(const std::vector<Tv>& h) {
  Tv* d = nullptr;
  CK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(Tv)));
  CK(cudaMemcpy(d, h.data(), h.size() * sizeof(Tv), cudaMemcpyHostToDevice));
  // A pageable H2D cudaMemcpy may return before its DMA lands, and it is ordered only on the
  // legacy default stream, which the non-blocking test stream does not wait for (D-MoE-21).
  CK(cudaDeviceSynchronize());
  return d;
}
template <class Tv>
Tv* dnew(size_t n) {
  Tv* d = nullptr;
  CK(cudaMalloc(&d, std::max<size_t>(n, 1) * sizeof(Tv)));
  CK(cudaMemset(d, 0xFF, std::max<size_t>(n, 1) * sizeof(Tv)));  // poisoned
  // cudaMemset is asynchronous and runs on the legacy default stream; without this wait the
  // poison could land AFTER a kernel on the non-blocking stream wrote its result (D-MoE-21).
  CK(cudaDeviceSynchronize());
  return d;
}
template <class Tv>
std::vector<Tv> down(const Tv* d, size_t n) {
  std::vector<Tv> h(n);
  CK(cudaMemcpy(h.data(), d, n * sizeof(Tv), cudaMemcpyDeviceToHost));
  return h;
}

std::vector<float> GF(const std::string& c, const std::string& n) {
  return load_golden("moe_" + c + "_" + n).data;
}
std::vector<int> GI(const std::string& c, const std::string& n) {
  return load_golden_i32("moe_" + c + "_" + n).idata;
}

std::string stats_str(const CloseStats& s) {
  char buf[160];
  std::snprintf(buf, sizeof(buf), "max_abs=%.3e max_rel=%.3e near0=%lld tol_used=%.3f",
                s.max_abs, s.max_rel, (long long)s.near_zero, s.worst);
  return buf;
}

void expect_close(const std::string& name, const std::vector<float>& got,
                  const std::vector<float>& ref, const float* mag = nullptr) {
  if (got.size() != ref.size()) return report(name, false, "size mismatch");
  const CloseStats s =
      close_stats(got.data(), ref.data(), (int64_t)got.size(), kRtol, kAtol, mag);
  report(name, s.worst <= 1.0, stats_str(s));
}

template <class Tv>
void expect_exact(const std::string& name, const std::vector<Tv>& got,
                  const std::vector<Tv>& ref) {
  bool ok = got.size() == ref.size() &&
            std::memcmp(got.data(), ref.data(), got.size() * sizeof(Tv)) == 0;
  long first = -1;
  for (size_t i = 0; ok == false && i < std::min(got.size(), ref.size()); ++i)
    if (std::memcmp(&got[i], &ref[i], sizeof(Tv)) != 0) { first = (long)i; break; }
  report(name, ok, ok ? "exact" : "first mismatch at " + std::to_string(first));
}

// ---- CPU reference kernels (the registered MoE ops in src/ops/kernels_moe.cpp) -------------
KernelRegistry& cpu_reg() {
  static KernelRegistry r = [] {
    KernelRegistry k;
    register_builtin_kernels(k);
    return k;
  }();
  return r;
}
void cpu_op(const char* op, std::vector<const Tensor*> in, std::vector<Tensor*> out,
            std::unordered_map<std::string, Attribute> attrs) {
  KernelFn fn = cpu_reg().lookup(op, out[0]->dtype());
  if (!fn) { std::printf("no CPU kernel %s\n", op); std::exit(2); }
  Node node{op, {}, {}, std::move(attrs)};
  OpContext ctx{in, out, node};
  fn(ctx);
}

// ---- 1. per-kernel goldens -----------------------------------------------------------------
void per_kernel_goldens(const std::string& c, cudaStream_t s, cublasHandle_t cb) {
  const NpyArray x = load_golden("moe_" + c + "_x");
  const NpyArray w1t = load_golden("moe_" + c + "_w1t"), w2t = load_golden("moe_" + c + "_w2t");
  const NpyArray idxg = load_golden_i32("moe_" + c + "_idx");
  const int T = (int)x.shape[0], H = (int)x.shape[1], E = (int)w1t.shape[0];
  const int I = (int)w2t.shape[1], k = (int)idxg.shape[1], Tk = T * k;
  const std::string p = c + ": ";

  // RMSNorm(golden x)
  float* dx = up(x.data); float* dscale = up(GF(c, "norm_scale"));
  float* dt = dnew<float>((size_t)T * H);
  gm::rmsnorm(dx, dscale, dt, T, H, 1e-5f, s);
  // router(golden t)
  float* dtg = up(GF(c, "t")); float* dgw = up(GF(c, "gate_wT")); float* dgb = up(GF(c, "gate_b"));
  float* dlog = dnew<float>((size_t)T * E);
  gm::sgemm_rowmajor(cb, dtg, dgw, dlog, T, E, H);
  gm::add_row_bias(dlog, dgb, T, E, s);
  // top-k(golden logits)
  float* dlg = up(GF(c, "logits"));
  float* dw = dnew<float>(Tk); int* didx = dnew<int>(Tk);
  gm::topk_softmax(dlg, dw, didx, T, E, k, s);
  // dispatch(golden idx)
  int* didxg = up(idxg.idata);
  int* dsrc = dnew<int>(Tk); int* dinv = dnew<int>(Tk); int* doff = dnew<int>(E + 1);
  gm::dispatch(didxg, dsrc, dinv, doff, Tk, E, s);
  // gather(golden t, golden src)
  int* dsrcg = up(GI(c, "src"));
  float* dts = dnew<float>((size_t)Tk * H);
  gm::gather_rows(dtg, dsrcg, dts, Tk, H, k, s);
  // expert GEMM 1 (+bias) on golden t_sorted with golden offsets, the V0 host loop
  const std::vector<int> offg = GI(c, "offsets");
  float* dtsg = up(GF(c, "t_sorted")); float* dw1 = up(w1t.data); float* db1 = up(GF(c, "b1"));
  float* dh = dnew<float>((size_t)Tk * 2 * I);
  for (int e = 0; e < E; ++e)
    if (offg[e + 1] > offg[e])
      gm::sgemm_rowmajor(cb, dtsg + (size_t)offg[e] * H, dw1 + (size_t)e * H * 2 * I,
                         dh + (size_t)offg[e] * 2 * I, offg[e + 1] - offg[e], 2 * I, H);
  gm::add_expert_bias(dh, db1, didxg, dsrcg, Tk, 2 * I, s);
  // SwiGLU(golden h)
  float* dhg = up(GF(c, "h")); float* da = dnew<float>((size_t)Tk * I);
  gm::swiglu_interleaved(dhg, da, Tk, I, 1.702f, 7.0f, s);
  // expert GEMM 2 (+bias) on golden a
  float* dag = up(GF(c, "a")); float* dw2 = up(w2t.data); float* db2 = up(GF(c, "b2"));
  float* dy = dnew<float>((size_t)Tk * H);
  for (int e = 0; e < E; ++e)
    if (offg[e + 1] > offg[e])
      gm::sgemm_rowmajor(cb, dag + (size_t)offg[e] * I, dw2 + (size_t)e * I * H,
                         dy + (size_t)offg[e] * H, offg[e + 1] - offg[e], H, I);
  gm::add_expert_bias(dy, db2, didxg, dsrcg, Tk, H, s);
  // V1-tiled and V1 (hybrid): the grouped GEMMs on the same golden inputs, offsets read on the
  // device (D-MoE-22, D-MoE-24). The golden cases have few rows per expert, so the hybrid runs
  // most or all of them through the small-M kernel.
  int* doffg = up(offg);
  float* dh1 = dnew<float>((size_t)Tk * 2 * I);
  gm::grouped_gemm(dtsg, dw1, dh1, doffg, Tk, E, H, 2 * I, s);
  gm::add_expert_bias(dh1, db1, didxg, dsrcg, Tk, 2 * I, s);
  float* dy1 = dnew<float>((size_t)Tk * H);
  gm::grouped_gemm(dag, dw2, dy1, doffg, Tk, E, I, H, s);
  gm::add_expert_bias(dy1, db2, didxg, dsrcg, Tk, H, s);
  float* dh2 = dnew<float>((size_t)Tk * 2 * I);
  gm::grouped_gemm_hybrid(dtsg, dw1, dh2, doffg, Tk, E, H, 2 * I, s);
  gm::add_expert_bias(dh2, db1, didxg, dsrcg, Tk, 2 * I, s);
  float* dy2 = dnew<float>((size_t)Tk * H);
  gm::grouped_gemm_hybrid(dag, dw2, dy2, doffg, Tk, E, I, H, s);
  gm::add_expert_bias(dy2, db2, didxg, dsrcg, Tk, H, s);
  // combine(golden y_sorted, inv, w) and residual
  float* dyg = up(GF(c, "y_sorted")); int* dinvg = up(GI(c, "inv")); float* dwg = up(GF(c, "w"));
  float* dm = dnew<float>((size_t)T * H);
  gm::combine(dyg, dinvg, dwg, dm, T, H, k, s);
  float* dmg = up(GF(c, "moe")); float* dout = dnew<float>((size_t)T * H);
  gm::add(dx, dmg, dout, T * H, s);
  CK(cudaStreamSynchronize(s));

  expect_close(p + "rmsnorm", down(dt, (size_t)T * H), GF(c, "t"));
  expect_close(p + "router", down(dlog, (size_t)T * E), GF(c, "logits"));
  expect_exact(p + "topk idx", down(didx, Tk), GI(c, "idx"));
  expect_close(p + "topk w", down(dw, Tk), GF(c, "w"));
  expect_exact(p + "dispatch src", down(dsrc, Tk), GI(c, "src"));
  expect_exact(p + "dispatch inv", down(dinv, Tk), GI(c, "inv"));
  expect_exact(p + "dispatch offsets", down(doff, E + 1), offg);
  expect_exact(p + "gather t_sorted (bitwise)", down(dts, (size_t)Tk * H), GF(c, "t_sorted"));
  // Expert GEMMs: term-magnitude gate on the golden inputs (D-MoE-21), as the layer check.
  const std::vector<float> mag_h =
      expert_gemm_term_magnitude(GF(c, "t_sorted"), w1t.data, GF(c, "b1"), offg, H, 2 * I);
  const std::vector<float> mag_y =
      expert_gemm_term_magnitude(GF(c, "a"), w2t.data, GF(c, "b2"), offg, I, H);
  expect_close(p + "gemm1+bias h (term-magnitude gate)", down(dh, (size_t)Tk * 2 * I),
               GF(c, "h"), mag_h.data());
  expect_close(p + "swiglu a", down(da, (size_t)Tk * I), GF(c, "a"));
  expect_close(p + "gemm2+bias y_sorted (term-magnitude gate)", down(dy, (size_t)Tk * H),
               GF(c, "y_sorted"), mag_y.data());
  expect_close(p + "V1-tiled gemm1+bias h (term gate)", down(dh1, (size_t)Tk * 2 * I),
               GF(c, "h"), mag_h.data());
  expect_close(p + "V1-tiled gemm2+bias y_sorted (term gate)", down(dy1, (size_t)Tk * H),
               GF(c, "y_sorted"), mag_y.data());
  expect_close(p + "V1 hybrid gemm1+bias h (term gate)", down(dh2, (size_t)Tk * 2 * I),
               GF(c, "h"), mag_h.data());
  expect_close(p + "V1 hybrid gemm2+bias y_sorted (term gate)", down(dy2, (size_t)Tk * H),
               GF(c, "y_sorted"), mag_y.data());
  expect_close(p + "combine moe", down(dm, (size_t)T * H), GF(c, "moe"));
  expect_close(p + "residual out", down(dout, (size_t)T * H), GF(c, "out"));

  for (void* q : std::vector<void*>{dx, dscale, dt, dtg, dgw, dgb, dlog, dlg, dw, didx, didxg,
                                    dsrc, dinv, doff, dsrcg, dts, dtsg, dw1, db1, dh, dhg, da,
                                    dag, dw2, db2, dy, dyg, dinvg, dwg, dm, dmg, dout,
                                    doffg, dh1, dy1, dh2, dy2})
    CK(cudaFree(q));
}

// ---- 2. dispatch vs CPU, exact, random routings ---------------------------------------------
void dispatch_vs_cpu(cudaStream_t s) {
  std::mt19937 rng(11);
  int cases = 0, bad = 0;
  for (int E : {8, 32, 128}) {
    for (int T : {1, 2, 3, 63, 64, 65, 1000, 4096}) {
      for (int same = 0; same < 2; ++same) {
        const int k = 4, Tk = T * k;
        std::vector<int> experts(E);
        std::iota(experts.begin(), experts.end(), 0);
        std::shuffle(experts.begin(), experts.end(), rng);
        std::vector<int> idx(Tk);
        for (int t = 0; t < T; ++t) {
          if (!same) std::shuffle(experts.begin(), experts.end(), rng);
          for (int j = 0; j < k; ++j) idx[t * k + j] = experts[j];
        }
        // CPU reference
        Tensor ti = Tensor::owning(DType::kI32, {T, k});
        std::copy(idx.begin(), idx.end(), ti.data<int32_t>());
        Tensor tok = Tensor::owning(DType::kF32, {T, 1});
        Tensor ts = Tensor::owning(DType::kF32, {Tk, 1});
        Tensor cs = Tensor::owning(DType::kI32, {Tk}), cinv = Tensor::owning(DType::kI32, {Tk});
        Tensor coff = Tensor::owning(DType::kI32, {E + 1});
        cpu_op("MoEDispatch", {&tok, &ti}, {&ts, &cs, &cinv, &coff},
               {{"num_experts", int64_t{E}}});
        // GPU (outputs poisoned by dnew)
        int* di = up(idx);
        int* ds = dnew<int>(Tk); int* dv = dnew<int>(Tk); int* dof = dnew<int>(E + 1);
        gm::dispatch(di, ds, dv, dof, Tk, E, s);
        CK(cudaStreamSynchronize(s));
        const auto gs = down(ds, Tk), gv = down(dv, Tk), go = down(dof, E + 1);
        const bool ok = std::equal(gs.begin(), gs.end(), cs.data<int32_t>()) &&
                        std::equal(gv.begin(), gv.end(), cinv.data<int32_t>()) &&
                        std::equal(go.begin(), go.end(), coff.data<int32_t>());
        if (!ok) {
          ++bad;
          std::printf("  dispatch mismatch: E=%d T=%d same=%d\n", E, T, same);
        }
        ++cases;
        CK(cudaFree(di)); CK(cudaFree(ds)); CK(cudaFree(dv)); CK(cudaFree(dof));
      }
    }
  }
  report("dispatch == CPU kernel (random routings)", bad == 0,
         std::to_string(cases) + " routings, E in {8,32,128}, T up to 4096, poisoned outputs");
}

// ---- 3. top-k vs CPU on ties -----------------------------------------------------------------
void topk_vs_cpu(cudaStream_t s) {
  std::mt19937 rng(5);
  int bad = 0, rows = 0;
  for (int E : {8, 32, 33, 128}) {
    const int T = 512, k = 4;
    std::vector<float> lg((size_t)T * E);
    for (float& v : lg) v = (float)((int)(rng() % 7) - 3);  // integers -> many ties
    Tensor tl = Tensor::owning(DType::kF32, {T, E});
    std::copy(lg.begin(), lg.end(), tl.data<float>());
    Tensor cw = Tensor::owning(DType::kF32, {T, k}), ci = Tensor::owning(DType::kI32, {T, k});
    cpu_op("MoETopK", {&tl}, {&cw, &ci}, {{"k", int64_t{k}}});
    float* dl = up(lg); float* dw = dnew<float>((size_t)T * k); int* di = dnew<int>((size_t)T * k);
    gm::topk_softmax(dl, dw, di, T, E, k, s);
    CK(cudaStreamSynchronize(s));
    const auto gi = down(di, (size_t)T * k);
    for (int t = 0; t < T; ++t) {
      ++rows;
      if (!std::equal(gi.begin() + t * k, gi.begin() + (t + 1) * k, ci.data<int32_t>() + t * k))
        ++bad;
    }
    CK(cudaFree(dl)); CK(cudaFree(dw)); CK(cudaFree(di));
  }
  report("topk idx == CPU kernel (tie-heavy)", bad == 0,
         std::to_string(rows) + " rows, E in {8,32,33,128}, " + std::to_string(bad) + " bad");
}

// ---- 4. whole layer: V0, V0-oracle, determinism, forced routing ------------------------------
void layer_case(const std::string& c) {
  const NpyArray x = load_golden("moe_" + c + "_x");
  const NpyArray w1t = load_golden("moe_" + c + "_w1t"), w2t = load_golden("moe_" + c + "_w2t");
  const int T = (int)x.shape[0], H = (int)x.shape[1], E = (int)w1t.shape[0];
  const int I = (int)w2t.shape[1], k = (int)load_golden_i32("moe_" + c + "_idx").shape[1];
  const auto ns = GF(c, "norm_scale"), gw = GF(c, "gate_wT"), gb = GF(c, "gate_b"),
             b1 = GF(c, "b1"), b2 = GF(c, "b2");
  cuda::MoEWeightsHost wh{ns.data(), gw.data(), gb.data(), w1t.data.data(), b1.data(),
                          w2t.data.data(), b2.data()};
  cuda::MoELayerCuda layer({T, H, I, E, k}, wh);
  layer.set_input(x.data.data());
  const size_t n = (size_t)T * H;
  const std::vector<float> mag = layer_term_magnitude(c);
  const std::vector<float> ref = GF(c, "out");

  layer.enqueue(cuda::MoEVariant::kV0);
  CK(cudaStreamSynchronize(layer.stream()));
  const auto out_v0 = layer.download_f(layer.buffers().out, n);
  expect_close(c + ": layer V0 out (term-magnitude gate)", out_v0, ref, mag.data());
  expect_exact(c + ": layer V0 routing idx", layer.download_i(layer.buffers().idx_model, T * k),
               GI(c, "idx"));

  layer.prepare_oracle();
  layer.enqueue(cuda::MoEVariant::kV0Oracle);
  CK(cudaStreamSynchronize(layer.stream()));
  expect_exact(c + ": V0-oracle == V0 (bitwise)", layer.download_f(layer.buffers().out, n),
               out_v0);

  bool same = true;
  for (int r = 0; r < 10 && same; ++r) {
    layer.enqueue(cuda::MoEVariant::kV0);
    CK(cudaStreamSynchronize(layer.stream()));
    same = layer.download_f(layer.buffers().out, n) == out_v0;
  }
  report(c + ": 10 repeated runs bitwise identical", same);

  // V1 (sync-free grouped GEMM): golden output, bitwise repeatable.
  layer.enqueue(cuda::MoEVariant::kV1);
  CK(cudaStreamSynchronize(layer.stream()));
  const auto out_v1 = layer.download_f(layer.buffers().out, n);
  expect_close(c + ": layer V1 out (term-magnitude gate)", out_v1, ref, mag.data());
  bool same1 = true;
  for (int r = 0; r < 10 && same1; ++r) {
    layer.enqueue(cuda::MoEVariant::kV1);
    CK(cudaStreamSynchronize(layer.stream()));
    same1 = layer.download_f(layer.buffers().out, n) == out_v1;
  }
  report(c + ": V1 10 repeated runs bitwise identical", same1);
  layer.enqueue(cuda::MoEVariant::kV1Tiled);
  CK(cudaStreamSynchronize(layer.stream()));
  const auto out_v1t = layer.download_f(layer.buffers().out, n);
  expect_close(c + ": layer V1-tiled out (term-magnitude gate)", out_v1t, ref, mag.data());
  layer.enqueue(cuda::MoEVariant::kV1Tiled);
  CK(cudaStreamSynchronize(layer.stream()));
  report(c + ": V1-tiled repeat bitwise identical",
         layer.download_f(layer.buffers().out, n) == out_v1t);
  for (cuda::MoEVariant v : {cuda::MoEVariant::kV1Sm8, cuda::MoEVariant::kV1Sm32,
                             cuda::MoEVariant::kV1Narrow}) {
    const std::string name = cuda::variant_name(v);
    layer.enqueue(v);
    CK(cudaStreamSynchronize(layer.stream()));
    const auto out_v1s = layer.download_f(layer.buffers().out, n);
    expect_close(c + ": layer " + name + " out (term-magnitude gate)", out_v1s, ref, mag.data());
    layer.enqueue(v);
    CK(cudaStreamSynchronize(layer.stream()));
    report(c + ": " + name + " repeat bitwise identical",
           layer.download_f(layer.buffers().out, n) == out_v1s);
  }

  // Forced routing = the golden routing must reproduce the same output.
  const auto gi = GI(c, "idx");
  const auto gwt = GF(c, "w");
  layer.set_forced_routing(gi.data(), gwt.data());
  layer.enqueue(cuda::MoEVariant::kV0);
  CK(cudaStreamSynchronize(layer.stream()));
  expect_close(c + ": forced routing (golden idx,w) out", layer.download_f(layer.buffers().out, n),
               ref, mag.data());
  layer.enqueue(cuda::MoEVariant::kV1);
  CK(cudaStreamSynchronize(layer.stream()));
  expect_close(c + ": V1 forced routing (golden idx,w) out",
               layer.download_f(layer.buffers().out, n), ref, mag.data());
}

// The goldens cannot tell the V1 variants apart: every setting is within tolerance. At K = 1024 the
// kernels add in different orders, so a variant equals V1 bitwise only if both took the same one.
void variant_settings() {
  using V = cuda::MoEVariant;
  const int H = 1024, I = 256, E = 4, k = 4;  // k = E: every expert gets exactly T rows
  std::mt19937 rng(31);
  std::uniform_real_distribution<float> U(-0.05f, 0.05f);
  auto rnd = [&](size_t n) {
    std::vector<float> v(n);
    for (float& f : v) f = U(rng);
    return v;
  };
  const std::vector<float> ns(H, 1.f), gw = rnd((size_t)H * E), gb = rnd(E),
      w1 = rnd((size_t)E * H * 2 * I), b1 = rnd((size_t)E * 2 * I), w2 = rnd((size_t)E * I * H),
      b2 = rnd((size_t)E * H);
  const cuda::MoEWeightsHost wh{ns.data(), gw.data(), gb.data(), w1.data(),
                                b1.data(), w2.data(), b2.data()};
  for (const int T : {4, 5, 8, 9, 16, 17, 32, 33}) {
    // Block width for experts with T rows; 0 = the tiled kernel.
    struct Want { V v; int cols; };
    const Want want[] = {{V::kV1, T <= 16 ? 128 : 0},
                         {V::kV1Narrow, T * k <= 16 ? 64 : T <= 16 ? 128 : 0},
                         {V::kV1Sm8, T <= 8 ? 128 : 0},
                         {V::kV1Sm32, T <= 32 ? 128 : 0},
                         {V::kV1Tiled, 0}};
    cuda::MoELayerCuda layer({T, H, I, E, k}, wh);
    layer.set_input(rnd((size_t)T * H).data());
    std::vector<float> v1;
    std::string wrong;
    for (const Want& w : want) {
      layer.enqueue(w.v);
      CK(cudaStreamSynchronize(layer.stream()));
      const auto out = layer.download_f(layer.buffers().out, (size_t)T * H);
      if (w.v == V::kV1) v1 = out;
      if ((out == v1) != (w.cols == want[0].cols)) wrong += std::string(" ") + cuda::variant_name(w.v);
    }
    report("V1 variants took their own kernel, " + std::to_string(T) + " rows per expert",
           wrong.empty(), wrong.empty() ? "" : "wrong:" + wrong);
  }
}

// ---- 5. V1 grouped GEMM vs a host double reference, random segmentations -------------------
// One case: segment sizes per expert (zeros allowed), K, N. Inputs are random in [-1, 1);
// the reference is computed in double; the gate is the term-magnitude rule with zero bias.
void grouped_case(const std::string& name, const std::vector<int>& sizes, int K, int N,
                  std::mt19937& rng, cudaStream_t s) {
  const int E = (int)sizes.size();
  std::vector<int> off(E + 1, 0);
  for (int e = 0; e < E; ++e) off[e + 1] = off[e] + sizes[e];
  const int Tk = off[E];
  std::uniform_real_distribution<float> U(-1.f, 1.f);
  std::vector<float> A((size_t)Tk * K), W((size_t)E * K * N);
  for (float& v : A) v = U(rng);
  for (float& v : W) v = U(rng);
  std::vector<float> ref((size_t)Tk * N);
  for (int e = 0; e < E; ++e)
    for (int r = off[e]; r < off[e + 1]; ++r) {
      std::vector<double> acc(N, 0.0);
      for (int i = 0; i < K; ++i) {
        const double a = A[(size_t)r * K + i];
        const float* w = &W[((size_t)e * K + i) * N];
        for (int c = 0; c < N; ++c) acc[c] += a * w[c];
      }
      for (int c = 0; c < N; ++c) ref[(size_t)r * N + c] = (float)acc[c];
    }
  const std::vector<float> mag =
      expert_gemm_term_magnitude(A, W, std::vector<float>((size_t)E * N, 0.f), off, K, N);

  float* dA = up(A); float* dW = up(W); int* dOff = up(off);
  char dims[96];
  std::snprintf(dims, sizeof(dims), " [E=%d Tk=%d K=%d N=%d]", E, Tk, K, N);
  // Tiled only (V1-tiled), V1 as the layer calls it (default threshold and width), then the
  // hybrid with the streaming kernel's block width forced: 64 columns (V1-narrow at T*k <= 16),
  // and 128 at thresholds 16, 8 (V1-sm8) and 32 (V1-sm32).
  struct Kind { const char* tag; int small_m_max, small_cols; };  // small_m_max 0 = tiled only,
  const Kind kinds[] = {{"V1-tiled ", 0, 0},                      // small_cols 0 = the defaults
                        {"V1 hybrid ", gm::kSmallMDefault, 0},
                        {"V1 64-column ", gm::kSmallMDefault, 64},
                        {"V1 128-column ", gm::kSmallMDefault, 128},
                        {"V1-sm8 hybrid ", 8, 128},
                        {"V1-sm32 hybrid ", 32, 128}};
  std::vector<float> out_v1, out_64, out_128;
  for (const Kind& kind : kinds) {
    const std::string tag = kind.tag;
    auto run = [&](float* dC) {
      if (kind.small_m_max == 0)
        gm::grouped_gemm(dA, dW, dC, dOff, Tk, E, K, N, s);
      else if (kind.small_cols == 0)
        gm::grouped_gemm_hybrid(dA, dW, dC, dOff, Tk, E, K, N, s);
      else
        gm::grouped_gemm_hybrid(dA, dW, dC, dOff, Tk, E, K, N, s, kind.small_m_max,
                                kind.small_cols);
      CK(cudaStreamSynchronize(s));
    };
    float* dC = dnew<float>((size_t)Tk * N);  // poisoned: an unwritten row fails the check
    run(dC);
    const auto got = down(dC, (size_t)Tk * N);
    expect_close(tag + name + dims, got, ref, mag.data());
    CK(cudaMemset(dC, 0xFF, (size_t)Tk * N * sizeof(float)));
    CK(cudaDeviceSynchronize());  // poison lands before the second run (D-MoE-21)
    run(dC);
    report(tag + name + " bitwise repeatable", down(dC, (size_t)Tk * N) == got);
    CK(cudaFree(dC));
    if (kind.small_m_max == gm::kSmallMDefault)
      (kind.small_cols == 64 ? out_64 : kind.small_cols == 128 ? out_128 : out_v1) = got;
  }
  // V1 uses 128 columns at every size (D-MoE-34). The widths add in different orders, so at the
  // real K the output also tells which one ran, if any expert is small enough for the streaming
  // kernel.
  const bool streams = std::any_of(sizes.begin(), sizes.end(),
                                   [](int m) { return m > 0 && m <= gm::kSmallMDefault; });
  report(name + " V1 took 128 columns",
         out_v1 == out_128 && (K < 1024 || !streams || out_v1 != out_64));
  CK(cudaFree(dA)); CK(cudaFree(dW)); CK(cudaFree(dOff));
}

void grouped_vs_reference(cudaStream_t s) {
  std::mt19937 rng(23);
  // Random sizes, some experts empty, segments up to ~2.5 row tiles; K % 8 == 4 (tail),
  // N not a multiple of the 128-column tile.
  std::vector<int> sz(8);
  for (int& v : sz) v = (rng() % 3 == 0) ? 0 : (int)(rng() % 160);
  grouped_case("random sizes, K tail, partial N", sz, 388, 300, rng, s);
  // Only two experts used: one row, and 129 rows (two full tiles + 1).
  grouped_case("two experts, 1 and 129 rows", {0, 0, 1, 0, 0, 129, 0, 0}, 64, 132, rng, s);
  // A single row in the last expert.
  grouped_case("Tk = 1, last expert", {0, 0, 0, 1}, 16, 8, rng, s);
  // E = 128 (the limit), small K / N.
  std::vector<int> sz128(128);
  for (int& v : sz128) v = (int)(rng() % 12);
  grouped_case("E = 128", sz128, 36, 68, rng, s);
  // GPT-OSS T = 1 shapes (K, N from the real layer): 4 single-row experts among 6, two empty.
  // E is kept small only to bound host memory (one expert of gemm1 is 66 MB).
  const std::vector<int> t1{1, 1, 0, 1, 0, 1};
  grouped_case("GPT-OSS T=1 gemm1", t1, 2880, 5760, rng, s);
  grouped_case("GPT-OSS T=1 gemm2", t1, 2880, 2880, rng, s);
  // GPT-OSS dims, 256 rows skewed (tile-crossing, a 1-row expert, partial last tiles).
  const std::vector<int> t64{100, 64, 0, 1, 91, 0};
  grouped_case("GPT-OSS 256 rows, 4 experts gemm2", t64, 2880, 2880, rng, s);
  // Edges of all three thresholds (8 / 9, 16 / 17, 32 / 33), small and large experts together.
  grouped_case("threshold edges 1,8,9,16,17,32,33 + large",
               {1, 8, 9, 0, 16, 17, 32, 33, 100, 7}, 388, 300, rng, s);
  // A K tail inside the small-M kernel's 256-wide K tile, and a partial column slab.
  grouped_case("small-M K tail", {3, 0, 17}, 260, 132, rng, s);
  // GPT-OSS dims at the V1-sm32 threshold: 32 rows (small-M, 4 passes) next to 33 (tiled).
  grouped_case("GPT-OSS 32 and 33 rows gemm2", {32, 0, 33}, 2880, 2880, rng, s);
  // GPT-OSS dims at the V1 threshold: 16 rows (small-M, two passes) next to 17 (tiled).
  grouped_case("GPT-OSS 16 and 17 rows gemm2", {16, 0, 17}, 2880, 2880, rng, s);
  // GPT-OSS dims at the V1-sm8 threshold: 8 rows (small-M, one pass) next to 9 (tiled).
  grouped_case("GPT-OSS 8 and 9 rows gemm2", {8, 0, 9}, 2880, 2880, rng, s);
  // V1-narrow's width switch (D-MoE-32): 16 rows in all is its last 64-column size; the case above
  // has 17. V1 takes 128 columns in both.
  grouped_case("GPT-OSS 8 and 8 rows gemm2", {8, 0, 8}, 2880, 2880, rng, s);
  // Fewer rows than experts, so the streaming launch has fewer slots than experts and each slot
  // must find its own. The used experts sit at the edges of the 32-wide search steps.
  std::vector<int> sparse(128, 0);
  sparse[0] = 1; sparse[31] = 2; sparse[32] = 3;
  sparse[63] = 1; sparse[95] = 1; sparse[127] = 4;
  grouped_case("E = 128, 6 used, 12 rows", sparse, 516, 196, rng, s);
  // The same, with large experts between the small ones: those must not take a slot.
  std::vector<int> mixed(128, 0);
  mixed[3] = 40; mixed[33] = 2; mixed[64] = 17; mixed[96] = 16; mixed[126] = 1;
  grouped_case("E = 128, small and large, 76 rows", mixed, 516, 196, rng, s);
  // 64-column blocks: a K tail inside their 512-wide K tile, and a partial column slab.
  grouped_case("64-column K tail", {3, 0, 9}, 772, 100, rng, s);
}

}  // namespace

int main() {
  int dev = 0;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, dev));
  std::printf("[MOE-CUDA] device %d: %s (sm_%d%d)\n", dev, prop.name, prop.major, prop.minor);

  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cublasHandle_t cb;
  if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS || cublasSetStream(cb, s) != CUBLAS_STATUS_SUCCESS) {
    std::printf("cuBLAS init failed\n");
    return 2;
  }
  for (const char* c : {"small", "four", "clamp", "e32", "sparse"}) per_kernel_goldens(c, s, cb);
  dispatch_vs_cpu(s);
  topk_vs_cpu(s);
  for (const char* c : {"small", "four", "clamp", "e32", "sparse"}) layer_case(c);
  variant_settings();
  grouped_vs_reference(s);
  cublasDestroy(cb);
  CK(cudaStreamDestroy(s));

  std::printf("[MOE-CUDA] %d passed, %d failed -> %s\n", g_pass, g_fail,
              g_fail ? "FAILED" : "all passed");
  return g_fail ? 1 : 0;
}
