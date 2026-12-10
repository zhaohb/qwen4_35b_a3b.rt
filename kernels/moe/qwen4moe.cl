// Routed experts in the non-MXFP8 formats (int4 support), own module: the FP8 modules are not touched.
// GPTQ int4 (symmetric, zero 8, group 128): an expert row is K / 8 words of 8 nibbles (k = 8 b .. 8 b + 7, low nibble
// first) and K / 128 fp16 scales; w = s (q - 8). Per group the products (q - 8) x are exact in fp32 and summed, then
// scaled once: acc += s_g * sum_g (the weights are never rounded). BF16 experts (the GPTQ checkpoint's MTP layer):
// rows of bf16. Signatures and epilogues as the MXFP8 kernels (moe_gate_up_act / moe_down_h / ple_gather).
#include "q4common.h"

#define SG 16
#ifndef GQ
#define GQ 128  // GPTQ group (checked at load); the offload kernels below also build with GQ=32
#endif

inline float4 bf4(__global const ushort *p) {
  const ushort4 v = vload4(0, p);
  return (float4)(bf(v.x), bf(v.y), bf(v.z), bf(v.w));
}

// The 8 nibbles of w minus 8 as exact floats: (k0..k3), (k4..k7). (0x6400 | n) is the fp16 1024 + n.
inline void i4x8(uint w, float4 *lo, float4 *hi) {
  const half2 m = (half2)(1032.0h, 1032.0h);
  const half2 a = as_half2((w & 0x000F000Fu) | 0x64006400u) - m;         // n0, n4
  const half2 b = as_half2(((w >> 4) & 0x000F000Fu) | 0x64006400u) - m;  // n1, n5
  const half2 c = as_half2(((w >> 8) & 0x000F000Fu) | 0x64006400u) - m;  // n2, n6
  const half2 d = as_half2(((w >> 12) & 0x000F000Fu) | 0x64006400u) - m; // n3, n7
  *lo = (float4)(a.x, b.x, c.x, d.x);
  *hi = (float4)(a.y, b.y, c.y, d.y);
}

// The 8 products of word w with x[8b .. 8b + 7] summed.
inline float i4dot8(uint w, __global const ushort *xk) {
  float4 lo, hi;
  i4x8(w, &lo, &hi);
  return dot(lo, bf4(xk)) + dot(hi, bf4(xk + 4));
}

// gate row r and up row r of expert ids[e] (rows r and I + r of gate||up): h[e][r] = bf16(bf16(silu(bf16(g))) *
// bf16(u)). Sub-group per (e, r < IR); K % 1024 == 0.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_act_i4(__global const uint *W, __global const half *S, __global const uint *ids,
                                 __global const ushort *x, __global ushort *hh, uint I, uint K, uint k, uint IR) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint e = sgid / IR, r = sgid % IR;
  if (e >= k) return;
  const ulong base = (ulong)ids[e] * 2 * I;
  const uint kw = K / 8, lane = get_sub_group_local_id();
  __global const uint *rg = W + (base + r) * kw, *ru = W + (base + I + r) * kw;
  __global const half *sg_ = S + (base + r) * (K / GQ), *su_ = S + (base + I + r) * (K / GQ);
  float ag = 0.0f, au = 0.0f;
  for (uint u = 0; u < kw; u += 128) {
    const uint8 wg = intel_sub_group_block_read8(rg + u);
    const uint8 wu = intel_sub_group_block_read8(ru + u);
#define STEP(J, G, U)                                                     \
  {                                                                       \
    __global const ushort *xk = x + 8 * (u + 16 * (J) + lane);            \
    const uint gi = u / 16 + (J);                                         \
    ag = fma(i4dot8(G, xk), vload_half(gi, sg_), ag);                     \
    au = fma(i4dot8(U, xk), vload_half(gi, su_), au);                     \
  }
    STEP(0, wg.s0, wu.s0) STEP(1, wg.s1, wu.s1) STEP(2, wg.s2, wu.s2) STEP(3, wg.s3, wu.s3)
    STEP(4, wg.s4, wu.s4) STEP(5, wg.s5, wu.s5) STEP(6, wg.s6, wu.s6) STEP(7, wg.s7, wu.s7)
#undef STEP
  }
  ag = sub_group_reduce_add(ag);
  au = sub_group_reduce_add(au);
  if (lane == 0) hh[e * I + r] = to_bf(rbf(silu_f(rbf(ag))) * rbf(au));
}

// down rows r0 .. r0 + rps of expert ids[e] (rows < HR): y[e][r] = bf16(bf16(row . h_e) * w_e). I == 512.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_h_i4(__global const uint *W, __global const half *S, __global const uint *ids,
                            __global const ushort *hh, __global const ushort *wts, __global ushort *y, uint H, uint I,
                            uint k, uint rps, uint HR) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = HR / rps;
  const uint e = sgid / per, r0 = (sgid % per) * rps;
  if (e >= k) return;
  const uint lane = get_sub_group_local_id();
  __global const ushort *he = hh + e * I;
  float4 hv[8];
  for (int j = 0; j < 4; j++) {
    hv[2 * j] = bf4(he + 8 * (16 * j + lane));
    hv[2 * j + 1] = bf4(he + 8 * (16 * j + lane) + 4);
  }
  const float we = bf(wts[e]);
  for (uint rr = 0; rr < rps; rr++) {
    const ulong row = (ulong)ids[e] * H + r0 + rr;
    const uint4 w = intel_sub_group_block_read4(W + row * (I / 8));
    __global const half *srow = S + row * (I / GQ);
    float acc = 0.0f;
#define STEP(J, WJ)                                                        \
  {                                                                        \
    float4 lo, hi;                                                         \
    i4x8(WJ, &lo, &hi);                                                    \
    acc = fma(dot(lo, hv[2 * (J)]) + dot(hi, hv[2 * (J) + 1]), vload_half(J, srow), acc); \
  }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3)
#undef STEP
    acc = sub_group_reduce_add(acc);
    if (lane == 0) y[e * H + r0 + rr] = to_bf(rbf(acc) * we);
  }
}

// BF16 experts: as above with bf16 rows (S unused).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_act_bf(__global const ushort *W, __global const uchar *S, __global const uint *ids,
                                 __global const ushort *x, __global ushort *hh, uint I, uint K, uint k, uint IR) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint e = sgid / IR, r = sgid % IR;
  if (e >= k) return;
  const ulong base = (ulong)ids[e] * 2 * I;
  __global const ushort *rg = W + (base + r) * K, *ru = W + (base + I + r) * K;
  float ag = 0.0f, au = 0.0f;
  for (uint kk = 0; kk < K; kk += 128) {
    const ushort8 xv = intel_sub_group_block_read_us8(x + kk);
    const ushort8 g = intel_sub_group_block_read_us8(rg + kk);
    const ushort8 u = intel_sub_group_block_read_us8(ru + kk);
#define STEP(C) ag = fma(bf(g.C), bf(xv.C), ag); au = fma(bf(u.C), bf(xv.C), au);
    STEP(s0) STEP(s1) STEP(s2) STEP(s3) STEP(s4) STEP(s5) STEP(s6) STEP(s7)
#undef STEP
  }
  ag = sub_group_reduce_add(ag);
  au = sub_group_reduce_add(au);
  if (get_sub_group_local_id() == 0) hh[e * I + r] = to_bf(rbf(silu_f(rbf(ag))) * rbf(au));
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_h_bf(__global const ushort *W, __global const uchar *S, __global const uint *ids,
                            __global const ushort *hh, __global const ushort *wts, __global ushort *y, uint H, uint I,
                            uint k, uint rps, uint HR) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = HR / rps;
  const uint e = sgid / per, r0 = (sgid % per) * rps;
  if (e >= k) return;
  const float we = bf(wts[e]);
  for (uint rr = 0; rr < rps; rr++) {
    __global const ushort *row = W + ((ulong)ids[e] * H + r0 + rr) * I;
    float acc = 0.0f;
    for (uint kk = 0; kk < I; kk += 128) {
      const ushort8 xv = intel_sub_group_block_read_us8(hh + e * I + kk);
      const ushort8 g = intel_sub_group_block_read_us8(row + kk);
#define STEP(C) acc = fma(bf(g.C), bf(xv.C), acc);
      STEP(s0) STEP(s1) STEP(s2) STEP(s3) STEP(s4) STEP(s5) STEP(s6) STEP(s7)
#undef STEP
    }
    acc = sub_group_reduce_add(acc);
    if (get_sub_group_local_id() == 0) y[e * H + r0 + rr] = to_bf(rbf(acc) * we);
  }
}

// BF16 PLE n-gram rows (scales unused).
__kernel void ple_gather_bf16(__global const ushort *table, __global const uchar *scales, __global const ulong *rows,
                              __global ushort *emb, uint width) {
  const uint i = get_global_id(0);
  const uint h = i / width, d = i % width;
  emb[i] = table[rows[h] * width + d];
}

// ---------------------------------------------------------------------------------------------------------
// Multi-row expert kernels (verify <= 4 / <= 8 rows, MTP catch-up): the active experts only (moe_group_act), every
// weight word decoded once for all of an expert's pairs; per pair the arithmetic of the decode kernels above
// (bitwise equal: MTP output == plain decoding). Generated (int4 and BF16, 4 and 8 pairs).

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_g4_i4(__global const uint *W, __global const half *S, __global const uint *eoff,
                                 __global const uint *elist, uint k, __global const ushort *x, uint ldx, __global ushort *hh,
                                 uint I, uint K, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint a = sgid / I, r = sgid % I;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const ulong base = (ulong)e * 2 * I;
  const uint kw = K / 8, lane = get_sub_group_local_id();
  __global const uint *rg = W + (base + r) * kw, *ru = W + (base + I + r) * kw;
  __global const half *sg_ = S + (base + r) * (K / GQ), *su_ = S + (base + I + r) * (K / GQ);
  __global const ushort *x0 = x + (ulong)(elist[c0 + min(np - 1, 0u)] / k) * ldx;
  __global const ushort *x1 = x + (ulong)(elist[c0 + min(np - 1, 1u)] / k) * ldx;
  __global const ushort *x2 = x + (ulong)(elist[c0 + min(np - 1, 2u)] / k) * ldx;
  __global const ushort *x3 = x + (ulong)(elist[c0 + min(np - 1, 3u)] / k) * ldx;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  for (uint u = 0; u < kw; u += 128) {
    const uint8 wg = intel_sub_group_block_read8(rg + u);
    const uint8 wu = intel_sub_group_block_read8(ru + u);
#define STEP(J, G, U) \
  { \
    const uint gi = u / 16 + (J); \
    const float sgv = vload_half(gi, sg_), suv = vload_half(gi, su_); \
    float4 glo, ghi, ulo, uhi; \
    i4x8(G, &glo, &ghi); \
    i4x8(U, &ulo, &uhi); \
    if (np > 0) { __global const ushort *xk = x0 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g0 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g0); v0 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v0); } \
    if (np > 1) { __global const ushort *xk = x1 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g1 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g1); v1 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v1); } \
    if (np > 2) { __global const ushort *xk = x2 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g2 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g2); v2 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v2); } \
    if (np > 3) { __global const ushort *xk = x3 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g3 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g3); v3 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v3); } \
  }
    STEP(0, wg.s0, wu.s0) STEP(1, wg.s1, wu.s1) STEP(2, wg.s2, wu.s2) STEP(3, wg.s3, wu.s3)
    STEP(4, wg.s4, wu.s4) STEP(5, wg.s5, wu.s5) STEP(6, wg.s6, wu.s6) STEP(7, wg.s7, wu.s7)
#undef STEP
  }
#define OUT(J, G, V) \
  { \
    const float g = sub_group_reduce_add(G), v = sub_group_reduce_add(V); \
    if (lane == 0) hh[(ulong)elist[c0 + (J)] * I + r] = to_bf(rbf(silu_f(rbf(g))) * rbf(v)); \
  }
  if (np > 0) OUT(0, g0, v0)
  if (np > 1) OUT(1, g1, v1)
  if (np > 2) OUT(2, g2, v2)
  if (np > 3) OUT(3, g3, v3)
#undef OUT
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_g4_i4(__global const uint *W, __global const half *S, __global const uint *eoff,
                              __global const uint *elist, __global const ushort *hh, __global const ushort *wts,
                              __global ushort *y, uint H, uint I, uint rps, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = H / rps;
  const uint a = sgid / per, r0 = (sgid % per) * rps;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const uint lane = get_sub_group_local_id();
  const uint p0 = elist[c0 + min(np - 1, 0u)];
  const uint p1 = elist[c0 + min(np - 1, 1u)];
  const uint p2 = elist[c0 + min(np - 1, 2u)];
  const uint p3 = elist[c0 + min(np - 1, 3u)];
  for (uint rr = 0; rr < rps; rr++) {
    const ulong row = (ulong)e * H + r0 + rr;
    const uint4 w = intel_sub_group_block_read4(W + row * (I / 8));
    __global const half *srow = S + row * (I / GQ);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#define STEP(J, WJ) \
  { \
    float4 lo, hi; \
    i4x8(WJ, &lo, &hi); \
    const float sc = vload_half(J, srow); \
    if (np > 0) { __global const ushort *hk = hh + (ulong)p0 * I + 8 * (16 * (J) + lane); a0 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a0); } \
    if (np > 1) { __global const ushort *hk = hh + (ulong)p1 * I + 8 * (16 * (J) + lane); a1 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a1); } \
    if (np > 2) { __global const ushort *hk = hh + (ulong)p2 * I + 8 * (16 * (J) + lane); a2 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a2); } \
    if (np > 3) { __global const ushort *hk = hh + (ulong)p3 * I + 8 * (16 * (J) + lane); a3 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a3); } \
  }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3)
#undef STEP
    float r;
    if (np > 0) { r = sub_group_reduce_add(a0); if (lane == 0) y[(ulong)p0 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p0])); }
    if (np > 1) { r = sub_group_reduce_add(a1); if (lane == 0) y[(ulong)p1 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p1])); }
    if (np > 2) { r = sub_group_reduce_add(a2); if (lane == 0) y[(ulong)p2 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p2])); }
    if (np > 3) { r = sub_group_reduce_add(a3); if (lane == 0) y[(ulong)p3 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p3])); }
  }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_g8_i4(__global const uint *W, __global const half *S, __global const uint *eoff,
                                 __global const uint *elist, uint k, __global const ushort *x, uint ldx, __global ushort *hh,
                                 uint I, uint K, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint a = sgid / I, r = sgid % I;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const ulong base = (ulong)e * 2 * I;
  const uint kw = K / 8, lane = get_sub_group_local_id();
  __global const uint *rg = W + (base + r) * kw, *ru = W + (base + I + r) * kw;
  __global const half *sg_ = S + (base + r) * (K / GQ), *su_ = S + (base + I + r) * (K / GQ);
  __global const ushort *x0 = x + (ulong)(elist[c0 + min(np - 1, 0u)] / k) * ldx;
  __global const ushort *x1 = x + (ulong)(elist[c0 + min(np - 1, 1u)] / k) * ldx;
  __global const ushort *x2 = x + (ulong)(elist[c0 + min(np - 1, 2u)] / k) * ldx;
  __global const ushort *x3 = x + (ulong)(elist[c0 + min(np - 1, 3u)] / k) * ldx;
  __global const ushort *x4 = x + (ulong)(elist[c0 + min(np - 1, 4u)] / k) * ldx;
  __global const ushort *x5 = x + (ulong)(elist[c0 + min(np - 1, 5u)] / k) * ldx;
  __global const ushort *x6 = x + (ulong)(elist[c0 + min(np - 1, 6u)] / k) * ldx;
  __global const ushort *x7 = x + (ulong)(elist[c0 + min(np - 1, 7u)] / k) * ldx;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f, v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
  for (uint u = 0; u < kw; u += 128) {
    const uint8 wg = intel_sub_group_block_read8(rg + u);
    const uint8 wu = intel_sub_group_block_read8(ru + u);
#define STEP(J, G, U) \
  { \
    const uint gi = u / 16 + (J); \
    const float sgv = vload_half(gi, sg_), suv = vload_half(gi, su_); \
    float4 glo, ghi, ulo, uhi; \
    i4x8(G, &glo, &ghi); \
    i4x8(U, &ulo, &uhi); \
    if (np > 0) { __global const ushort *xk = x0 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g0 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g0); v0 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v0); } \
    if (np > 1) { __global const ushort *xk = x1 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g1 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g1); v1 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v1); } \
    if (np > 2) { __global const ushort *xk = x2 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g2 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g2); v2 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v2); } \
    if (np > 3) { __global const ushort *xk = x3 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g3 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g3); v3 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v3); } \
    if (np > 4) { __global const ushort *xk = x4 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g4 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g4); v4 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v4); } \
    if (np > 5) { __global const ushort *xk = x5 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g5 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g5); v5 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v5); } \
    if (np > 6) { __global const ushort *xk = x6 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g6 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g6); v6 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v6); } \
    if (np > 7) { __global const ushort *xk = x7 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g7 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g7); v7 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v7); } \
  }
    STEP(0, wg.s0, wu.s0) STEP(1, wg.s1, wu.s1) STEP(2, wg.s2, wu.s2) STEP(3, wg.s3, wu.s3)
    STEP(4, wg.s4, wu.s4) STEP(5, wg.s5, wu.s5) STEP(6, wg.s6, wu.s6) STEP(7, wg.s7, wu.s7)
#undef STEP
  }
#define OUT(J, G, V) \
  { \
    const float g = sub_group_reduce_add(G), v = sub_group_reduce_add(V); \
    if (lane == 0) hh[(ulong)elist[c0 + (J)] * I + r] = to_bf(rbf(silu_f(rbf(g))) * rbf(v)); \
  }
  if (np > 0) OUT(0, g0, v0)
  if (np > 1) OUT(1, g1, v1)
  if (np > 2) OUT(2, g2, v2)
  if (np > 3) OUT(3, g3, v3)
  if (np > 4) OUT(4, g4, v4)
  if (np > 5) OUT(5, g5, v5)
  if (np > 6) OUT(6, g6, v6)
  if (np > 7) OUT(7, g7, v7)
#undef OUT
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_g8_i4(__global const uint *W, __global const half *S, __global const uint *eoff,
                              __global const uint *elist, __global const ushort *hh, __global const ushort *wts,
                              __global ushort *y, uint H, uint I, uint rps, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = H / rps;
  const uint a = sgid / per, r0 = (sgid % per) * rps;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const uint lane = get_sub_group_local_id();
  const uint p0 = elist[c0 + min(np - 1, 0u)];
  const uint p1 = elist[c0 + min(np - 1, 1u)];
  const uint p2 = elist[c0 + min(np - 1, 2u)];
  const uint p3 = elist[c0 + min(np - 1, 3u)];
  const uint p4 = elist[c0 + min(np - 1, 4u)];
  const uint p5 = elist[c0 + min(np - 1, 5u)];
  const uint p6 = elist[c0 + min(np - 1, 6u)];
  const uint p7 = elist[c0 + min(np - 1, 7u)];
  for (uint rr = 0; rr < rps; rr++) {
    const ulong row = (ulong)e * H + r0 + rr;
    const uint4 w = intel_sub_group_block_read4(W + row * (I / 8));
    __global const half *srow = S + row * (I / GQ);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#define STEP(J, WJ) \
  { \
    float4 lo, hi; \
    i4x8(WJ, &lo, &hi); \
    const float sc = vload_half(J, srow); \
    if (np > 0) { __global const ushort *hk = hh + (ulong)p0 * I + 8 * (16 * (J) + lane); a0 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a0); } \
    if (np > 1) { __global const ushort *hk = hh + (ulong)p1 * I + 8 * (16 * (J) + lane); a1 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a1); } \
    if (np > 2) { __global const ushort *hk = hh + (ulong)p2 * I + 8 * (16 * (J) + lane); a2 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a2); } \
    if (np > 3) { __global const ushort *hk = hh + (ulong)p3 * I + 8 * (16 * (J) + lane); a3 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a3); } \
    if (np > 4) { __global const ushort *hk = hh + (ulong)p4 * I + 8 * (16 * (J) + lane); a4 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a4); } \
    if (np > 5) { __global const ushort *hk = hh + (ulong)p5 * I + 8 * (16 * (J) + lane); a5 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a5); } \
    if (np > 6) { __global const ushort *hk = hh + (ulong)p6 * I + 8 * (16 * (J) + lane); a6 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a6); } \
    if (np > 7) { __global const ushort *hk = hh + (ulong)p7 * I + 8 * (16 * (J) + lane); a7 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a7); } \
  }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3)
#undef STEP
    float r;
    if (np > 0) { r = sub_group_reduce_add(a0); if (lane == 0) y[(ulong)p0 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p0])); }
    if (np > 1) { r = sub_group_reduce_add(a1); if (lane == 0) y[(ulong)p1 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p1])); }
    if (np > 2) { r = sub_group_reduce_add(a2); if (lane == 0) y[(ulong)p2 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p2])); }
    if (np > 3) { r = sub_group_reduce_add(a3); if (lane == 0) y[(ulong)p3 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p3])); }
    if (np > 4) { r = sub_group_reduce_add(a4); if (lane == 0) y[(ulong)p4 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p4])); }
    if (np > 5) { r = sub_group_reduce_add(a5); if (lane == 0) y[(ulong)p5 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p5])); }
    if (np > 6) { r = sub_group_reduce_add(a6); if (lane == 0) y[(ulong)p6 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p6])); }
    if (np > 7) { r = sub_group_reduce_add(a7); if (lane == 0) y[(ulong)p7 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p7])); }
  }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_g4_bf(__global const ushort *W, __global const uchar *S, __global const uint *eoff,
                                 __global const uint *elist, uint k, __global const ushort *x, uint ldx, __global ushort *hh,
                                 uint I, uint K, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint a = sgid / I, r = sgid % I;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const ulong base = (ulong)e * 2 * I;
  const uint lane = get_sub_group_local_id();
  __global const ushort *rg = W + (base + r) * K, *ru = W + (base + I + r) * K;
  __global const ushort *x0 = x + (ulong)(elist[c0 + min(np - 1, 0u)] / k) * ldx;
  __global const ushort *x1 = x + (ulong)(elist[c0 + min(np - 1, 1u)] / k) * ldx;
  __global const ushort *x2 = x + (ulong)(elist[c0 + min(np - 1, 2u)] / k) * ldx;
  __global const ushort *x3 = x + (ulong)(elist[c0 + min(np - 1, 3u)] / k) * ldx;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#define STEPC(G, V, C) G = fma(bf(gw.C), bf(xv.C), G); V = fma(bf(uw.C), bf(xv.C), V);
  for (uint kk = 0; kk < K; kk += 128) {
    const ushort8 gw = intel_sub_group_block_read_us8(rg + kk);
    const ushort8 uw = intel_sub_group_block_read_us8(ru + kk);
    if (np > 0) { const ushort8 xv = intel_sub_group_block_read_us8(x0 + kk); STEPC(g0, v0, s0) STEPC(g0, v0, s1) STEPC(g0, v0, s2) STEPC(g0, v0, s3) STEPC(g0, v0, s4) STEPC(g0, v0, s5) STEPC(g0, v0, s6) STEPC(g0, v0, s7) }
    if (np > 1) { const ushort8 xv = intel_sub_group_block_read_us8(x1 + kk); STEPC(g1, v1, s0) STEPC(g1, v1, s1) STEPC(g1, v1, s2) STEPC(g1, v1, s3) STEPC(g1, v1, s4) STEPC(g1, v1, s5) STEPC(g1, v1, s6) STEPC(g1, v1, s7) }
    if (np > 2) { const ushort8 xv = intel_sub_group_block_read_us8(x2 + kk); STEPC(g2, v2, s0) STEPC(g2, v2, s1) STEPC(g2, v2, s2) STEPC(g2, v2, s3) STEPC(g2, v2, s4) STEPC(g2, v2, s5) STEPC(g2, v2, s6) STEPC(g2, v2, s7) }
    if (np > 3) { const ushort8 xv = intel_sub_group_block_read_us8(x3 + kk); STEPC(g3, v3, s0) STEPC(g3, v3, s1) STEPC(g3, v3, s2) STEPC(g3, v3, s3) STEPC(g3, v3, s4) STEPC(g3, v3, s5) STEPC(g3, v3, s6) STEPC(g3, v3, s7) }
  }
#undef STEPC
#define OUT(J, G, V) \
  { \
    const float g = sub_group_reduce_add(G), v = sub_group_reduce_add(V); \
    if (lane == 0) hh[(ulong)elist[c0 + (J)] * I + r] = to_bf(rbf(silu_f(rbf(g))) * rbf(v)); \
  }
  if (np > 0) OUT(0, g0, v0)
  if (np > 1) OUT(1, g1, v1)
  if (np > 2) OUT(2, g2, v2)
  if (np > 3) OUT(3, g3, v3)
#undef OUT
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_g4_bf(__global const ushort *W, __global const uchar *S, __global const uint *eoff,
                              __global const uint *elist, __global const ushort *hh, __global const ushort *wts,
                              __global ushort *y, uint H, uint I, uint rps, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = H / rps;
  const uint a = sgid / per, r0 = (sgid % per) * rps;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const uint lane = get_sub_group_local_id();
  const uint p0 = elist[c0 + min(np - 1, 0u)];
  const uint p1 = elist[c0 + min(np - 1, 1u)];
  const uint p2 = elist[c0 + min(np - 1, 2u)];
  const uint p3 = elist[c0 + min(np - 1, 3u)];
#define DC(A, C) A = fma(bf(gw.C), bf(xv.C), A);
  for (uint rr = 0; rr < rps; rr++) {
    __global const ushort *row = W + ((ulong)e * H + r0 + rr) * I;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint kk = 0; kk < I; kk += 128) {
      const ushort8 gw = intel_sub_group_block_read_us8(row + kk);
      if (np > 0) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p0 * I + kk); DC(a0, s0) DC(a0, s1) DC(a0, s2) DC(a0, s3) DC(a0, s4) DC(a0, s5) DC(a0, s6) DC(a0, s7) }
      if (np > 1) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p1 * I + kk); DC(a1, s0) DC(a1, s1) DC(a1, s2) DC(a1, s3) DC(a1, s4) DC(a1, s5) DC(a1, s6) DC(a1, s7) }
      if (np > 2) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p2 * I + kk); DC(a2, s0) DC(a2, s1) DC(a2, s2) DC(a2, s3) DC(a2, s4) DC(a2, s5) DC(a2, s6) DC(a2, s7) }
      if (np > 3) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p3 * I + kk); DC(a3, s0) DC(a3, s1) DC(a3, s2) DC(a3, s3) DC(a3, s4) DC(a3, s5) DC(a3, s6) DC(a3, s7) }
    }
    float r;
    if (np > 0) { r = sub_group_reduce_add(a0); if (lane == 0) y[(ulong)p0 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p0])); }
    if (np > 1) { r = sub_group_reduce_add(a1); if (lane == 0) y[(ulong)p1 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p1])); }
    if (np > 2) { r = sub_group_reduce_add(a2); if (lane == 0) y[(ulong)p2 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p2])); }
    if (np > 3) { r = sub_group_reduce_add(a3); if (lane == 0) y[(ulong)p3 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p3])); }
  }
#undef DC
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_g8_bf(__global const ushort *W, __global const uchar *S, __global const uint *eoff,
                                 __global const uint *elist, uint k, __global const ushort *x, uint ldx, __global ushort *hh,
                                 uint I, uint K, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint a = sgid / I, r = sgid % I;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const ulong base = (ulong)e * 2 * I;
  const uint lane = get_sub_group_local_id();
  __global const ushort *rg = W + (base + r) * K, *ru = W + (base + I + r) * K;
  __global const ushort *x0 = x + (ulong)(elist[c0 + min(np - 1, 0u)] / k) * ldx;
  __global const ushort *x1 = x + (ulong)(elist[c0 + min(np - 1, 1u)] / k) * ldx;
  __global const ushort *x2 = x + (ulong)(elist[c0 + min(np - 1, 2u)] / k) * ldx;
  __global const ushort *x3 = x + (ulong)(elist[c0 + min(np - 1, 3u)] / k) * ldx;
  __global const ushort *x4 = x + (ulong)(elist[c0 + min(np - 1, 4u)] / k) * ldx;
  __global const ushort *x5 = x + (ulong)(elist[c0 + min(np - 1, 5u)] / k) * ldx;
  __global const ushort *x6 = x + (ulong)(elist[c0 + min(np - 1, 6u)] / k) * ldx;
  __global const ushort *x7 = x + (ulong)(elist[c0 + min(np - 1, 7u)] / k) * ldx;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f, v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
#define STEPC(G, V, C) G = fma(bf(gw.C), bf(xv.C), G); V = fma(bf(uw.C), bf(xv.C), V);
  for (uint kk = 0; kk < K; kk += 128) {
    const ushort8 gw = intel_sub_group_block_read_us8(rg + kk);
    const ushort8 uw = intel_sub_group_block_read_us8(ru + kk);
    if (np > 0) { const ushort8 xv = intel_sub_group_block_read_us8(x0 + kk); STEPC(g0, v0, s0) STEPC(g0, v0, s1) STEPC(g0, v0, s2) STEPC(g0, v0, s3) STEPC(g0, v0, s4) STEPC(g0, v0, s5) STEPC(g0, v0, s6) STEPC(g0, v0, s7) }
    if (np > 1) { const ushort8 xv = intel_sub_group_block_read_us8(x1 + kk); STEPC(g1, v1, s0) STEPC(g1, v1, s1) STEPC(g1, v1, s2) STEPC(g1, v1, s3) STEPC(g1, v1, s4) STEPC(g1, v1, s5) STEPC(g1, v1, s6) STEPC(g1, v1, s7) }
    if (np > 2) { const ushort8 xv = intel_sub_group_block_read_us8(x2 + kk); STEPC(g2, v2, s0) STEPC(g2, v2, s1) STEPC(g2, v2, s2) STEPC(g2, v2, s3) STEPC(g2, v2, s4) STEPC(g2, v2, s5) STEPC(g2, v2, s6) STEPC(g2, v2, s7) }
    if (np > 3) { const ushort8 xv = intel_sub_group_block_read_us8(x3 + kk); STEPC(g3, v3, s0) STEPC(g3, v3, s1) STEPC(g3, v3, s2) STEPC(g3, v3, s3) STEPC(g3, v3, s4) STEPC(g3, v3, s5) STEPC(g3, v3, s6) STEPC(g3, v3, s7) }
    if (np > 4) { const ushort8 xv = intel_sub_group_block_read_us8(x4 + kk); STEPC(g4, v4, s0) STEPC(g4, v4, s1) STEPC(g4, v4, s2) STEPC(g4, v4, s3) STEPC(g4, v4, s4) STEPC(g4, v4, s5) STEPC(g4, v4, s6) STEPC(g4, v4, s7) }
    if (np > 5) { const ushort8 xv = intel_sub_group_block_read_us8(x5 + kk); STEPC(g5, v5, s0) STEPC(g5, v5, s1) STEPC(g5, v5, s2) STEPC(g5, v5, s3) STEPC(g5, v5, s4) STEPC(g5, v5, s5) STEPC(g5, v5, s6) STEPC(g5, v5, s7) }
    if (np > 6) { const ushort8 xv = intel_sub_group_block_read_us8(x6 + kk); STEPC(g6, v6, s0) STEPC(g6, v6, s1) STEPC(g6, v6, s2) STEPC(g6, v6, s3) STEPC(g6, v6, s4) STEPC(g6, v6, s5) STEPC(g6, v6, s6) STEPC(g6, v6, s7) }
    if (np > 7) { const ushort8 xv = intel_sub_group_block_read_us8(x7 + kk); STEPC(g7, v7, s0) STEPC(g7, v7, s1) STEPC(g7, v7, s2) STEPC(g7, v7, s3) STEPC(g7, v7, s4) STEPC(g7, v7, s5) STEPC(g7, v7, s6) STEPC(g7, v7, s7) }
  }
#undef STEPC
#define OUT(J, G, V) \
  { \
    const float g = sub_group_reduce_add(G), v = sub_group_reduce_add(V); \
    if (lane == 0) hh[(ulong)elist[c0 + (J)] * I + r] = to_bf(rbf(silu_f(rbf(g))) * rbf(v)); \
  }
  if (np > 0) OUT(0, g0, v0)
  if (np > 1) OUT(1, g1, v1)
  if (np > 2) OUT(2, g2, v2)
  if (np > 3) OUT(3, g3, v3)
  if (np > 4) OUT(4, g4, v4)
  if (np > 5) OUT(5, g5, v5)
  if (np > 6) OUT(6, g6, v6)
  if (np > 7) OUT(7, g7, v7)
#undef OUT
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_g8_bf(__global const ushort *W, __global const uchar *S, __global const uint *eoff,
                              __global const uint *elist, __global const ushort *hh, __global const ushort *wts,
                              __global ushort *y, uint H, uint I, uint rps, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = H / rps;
  const uint a = sgid / per, r0 = (sgid % per) * rps;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const uint lane = get_sub_group_local_id();
  const uint p0 = elist[c0 + min(np - 1, 0u)];
  const uint p1 = elist[c0 + min(np - 1, 1u)];
  const uint p2 = elist[c0 + min(np - 1, 2u)];
  const uint p3 = elist[c0 + min(np - 1, 3u)];
  const uint p4 = elist[c0 + min(np - 1, 4u)];
  const uint p5 = elist[c0 + min(np - 1, 5u)];
  const uint p6 = elist[c0 + min(np - 1, 6u)];
  const uint p7 = elist[c0 + min(np - 1, 7u)];
#define DC(A, C) A = fma(bf(gw.C), bf(xv.C), A);
  for (uint rr = 0; rr < rps; rr++) {
    __global const ushort *row = W + ((ulong)e * H + r0 + rr) * I;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint kk = 0; kk < I; kk += 128) {
      const ushort8 gw = intel_sub_group_block_read_us8(row + kk);
      if (np > 0) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p0 * I + kk); DC(a0, s0) DC(a0, s1) DC(a0, s2) DC(a0, s3) DC(a0, s4) DC(a0, s5) DC(a0, s6) DC(a0, s7) }
      if (np > 1) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p1 * I + kk); DC(a1, s0) DC(a1, s1) DC(a1, s2) DC(a1, s3) DC(a1, s4) DC(a1, s5) DC(a1, s6) DC(a1, s7) }
      if (np > 2) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p2 * I + kk); DC(a2, s0) DC(a2, s1) DC(a2, s2) DC(a2, s3) DC(a2, s4) DC(a2, s5) DC(a2, s6) DC(a2, s7) }
      if (np > 3) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p3 * I + kk); DC(a3, s0) DC(a3, s1) DC(a3, s2) DC(a3, s3) DC(a3, s4) DC(a3, s5) DC(a3, s6) DC(a3, s7) }
      if (np > 4) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p4 * I + kk); DC(a4, s0) DC(a4, s1) DC(a4, s2) DC(a4, s3) DC(a4, s4) DC(a4, s5) DC(a4, s6) DC(a4, s7) }
      if (np > 5) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p5 * I + kk); DC(a5, s0) DC(a5, s1) DC(a5, s2) DC(a5, s3) DC(a5, s4) DC(a5, s5) DC(a5, s6) DC(a5, s7) }
      if (np > 6) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p6 * I + kk); DC(a6, s0) DC(a6, s1) DC(a6, s2) DC(a6, s3) DC(a6, s4) DC(a6, s5) DC(a6, s6) DC(a6, s7) }
      if (np > 7) { const ushort8 xv = intel_sub_group_block_read_us8(hh + (ulong)p7 * I + kk); DC(a7, s0) DC(a7, s1) DC(a7, s2) DC(a7, s3) DC(a7, s4) DC(a7, s5) DC(a7, s6) DC(a7, s7) }
    }
    float r;
    if (np > 0) { r = sub_group_reduce_add(a0); if (lane == 0) y[(ulong)p0 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p0])); }
    if (np > 1) { r = sub_group_reduce_add(a1); if (lane == 0) y[(ulong)p1 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p1])); }
    if (np > 2) { r = sub_group_reduce_add(a2); if (lane == 0) y[(ulong)p2 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p2])); }
    if (np > 3) { r = sub_group_reduce_add(a3); if (lane == 0) y[(ulong)p3 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p3])); }
    if (np > 4) { r = sub_group_reduce_add(a4); if (lane == 0) y[(ulong)p4 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p4])); }
    if (np > 5) { r = sub_group_reduce_add(a5); if (lane == 0) y[(ulong)p5 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p5])); }
    if (np > 6) { r = sub_group_reduce_add(a6); if (lane == 0) y[(ulong)p6 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p6])); }
    if (np > 7) { r = sub_group_reduce_add(a7); if (lane == 0) y[(ulong)p7 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p7])); }
  }
#undef DC
}

// BF16 PLE rows for the chunk's tokens (ple_gather_m's layout; scales unused).
__kernel void ple_gather_m_bf16(__global const ushort *table, __global const uchar *scales, __global const ulong *rows,
                                uint ldr, __global ushort *emb, uint lde, uint width, uint M) {
  const uint gi = get_global_id(0), per = 16 * width;
  if (gi >= per * M) return;
  const uint tt = gi / per, i = gi % per;
  const uint h = i / width, d = i % width;
  emb[(ulong)tt * lde + i] = table[rows[(ulong)tt * ldr + h] * width + d];
}

// SwiGLU of the fp32 gate||up rows of the DPAS int4 kernel: hs[p][r] = bf16(bf16(silu(bf16(g))) * bf16(u)).
__kernel void moe_act_f32(__global const float *gu, __global ushort *hs, uint I, uint n) {
  const uint gi = get_global_id(0);
  if (gi >= I * n) return;
  const uint p = gi / I, r = gi % I;
  hs[(ulong)p * I + r] = to_bf(rbf(silu_f(rbf(gu[(ulong)p * 2 * I + r]))) * rbf(gu[(ulong)p * 2 * I + I + r]));
}

#ifdef ETAB
// MoE offload: the same int4 kernels with the experts addressed through the layer's expert table
// E[256] (the address of each expert's record: gate||up words [2I][K/8] at 0, their fp16 scales [2I][K/GQ] at I*K
// bytes, down words [H][I/8] at I*K + 4*I*K/GQ, down scales [H][I/GQ] after them). Only the addresses and the scale
// index (per word: k / GQ, the same as the originals' for GQ = 128) differ from moe_gate_up_act_i4 / moe_down_h_i4:
// the loops, the FMA order and the reductions are the same. Built only in the offload modules (-DETAB, GQ 128 or 32).
inline __global const uchar *erec(__global const uint *W, uint e) { return (__global const uchar *)(((__global const ulong *)W)[e]); }

#ifdef ZP
// Asymmetric records (OpenVINO, GQ 128): after the down scales, 4-bit zero points of gate||up [2I][K/GQ] then of
// down [H][I/GQ], low nibble first; w = s (q - z). (q - z) is exact in fp16 as (1024 + q) - (1024 + z).
#define ZP_GU(I, K, H) ((ulong)(I) * (K) + 4ul * (I) * (K) / GQ + (ulong)(H) * (I) / 2 + 2ul * (H) * (I) / GQ)
inline float zpn(__global const uchar *zb, ulong i) { return (float)((zb[i >> 1] >> ((i & 1) << 2)) & 15); }
inline void i4x8z(uint w, float z, float4 *lo, float4 *hi) {
  const half m1 = (half)(1024.0f + z);
  const half2 m = (half2)(m1, m1);
  const half2 a = as_half2((w & 0x000F000Fu) | 0x64006400u) - m;
  const half2 b = as_half2(((w >> 4) & 0x000F000Fu) | 0x64006400u) - m;
  const half2 c = as_half2(((w >> 8) & 0x000F000Fu) | 0x64006400u) - m;
  const half2 d = as_half2(((w >> 12) & 0x000F000Fu) | 0x64006400u) - m;
  *lo = (float4)(a.x, b.x, c.x, d.x);
  *hi = (float4)(a.y, b.y, c.y, d.y);
}
inline float i4dot8z(uint w, float z, __global const ushort *xk) {
  float4 lo, hi;
  i4x8z(w, z, &lo, &hi);
  return dot(lo, bf4(xk)) + dot(hi, bf4(xk + 4));
}
// the word's dequantization for zero-point index ZI (zb: the record's zero points of that matrix)
#define I4X8(W, ZI, LO, HI) i4x8z(W, zpn(zb, ZI), LO, HI)
#define I4X8U(W, ZI, LO, HI) i4x8z(W, zpn(zbu, ZI), LO, HI)
#define I4DOT(W, ZI, XK) i4dot8z(W, zpn(zb, ZI), XK)
#define I4DOTU(W, ZI, XK) i4dot8z(W, zpn(zbu, ZI), XK)
#else
#define I4X8(W, ZI, LO, HI) i4x8(W, LO, HI)
#define I4X8U(W, ZI, LO, HI) i4x8(W, LO, HI)
#define I4DOT(W, ZI, XK) i4dot8(W, XK)
#define I4DOTU(W, ZI, XK) i4dot8(W, XK)
#endif

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_act_i4_t(__global const uint *W, __global const half *S, __global const uint *ids,
                                   __global const ushort *x, __global ushort *hh, uint I, uint K, uint k, uint IR) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint e = sgid / IR, r = sgid % IR;
  if (e >= k) return;
  __global const uchar *rec = erec(W, ids[e]);
  const uint kw = K / 8, lane = get_sub_group_local_id();
  __global const uint *rg = (__global const uint *)rec + (ulong)r * kw, *ru = (__global const uint *)rec + (ulong)(I + r) * kw;
  __global const half *s0 = (__global const half *)(rec + (ulong)I * K);
  __global const half *sg_ = s0 + (ulong)r * (K / GQ), *su_ = s0 + (ulong)(I + r) * (K / GQ);

#ifdef ZP
  __global const uchar *zb = rec + ZP_GU(I, K, K), *zbu = zb;
  const ulong zg0 = (ulong)r * (K / GQ), zu0 = (ulong)(I + r) * (K / GQ);
#endif
  float ag = 0.0f, au = 0.0f;
  for (uint u = 0; u < kw; u += 128) {
    const uint8 wg = intel_sub_group_block_read8(rg + u);
    const uint8 wu = intel_sub_group_block_read8(ru + u);
#define STEP(J, G, U)                                                     \
  {                                                                       \
    __global const ushort *xk = x + 8 * (u + 16 * (J) + lane);            \
    const uint gi = (u + 16 * (J) + lane) * 8 / GQ;                                   \
    ag = fma(I4DOT(G, zg0 + gi, xk), vload_half(gi, sg_), ag);                     \
    au = fma(I4DOTU(U, zu0 + gi, xk), vload_half(gi, su_), au);                     \
  }
    STEP(0, wg.s0, wu.s0) STEP(1, wg.s1, wu.s1) STEP(2, wg.s2, wu.s2) STEP(3, wg.s3, wu.s3)
    STEP(4, wg.s4, wu.s4) STEP(5, wg.s5, wu.s5) STEP(6, wg.s6, wu.s6) STEP(7, wg.s7, wu.s7)
#undef STEP
  }
  ag = sub_group_reduce_add(ag);
  au = sub_group_reduce_add(au);
  if (lane == 0) hh[e * I + r] = to_bf(rbf(silu_f(rbf(ag))) * rbf(au));
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_h_i4_t(__global const uint *W, __global const half *S, __global const uint *ids,
                              __global const ushort *hh, __global const ushort *wts, __global ushort *y, uint H, uint I,
                              uint k, uint rps, uint HR) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = HR / rps;
  const uint e = sgid / per, r0 = (sgid % per) * rps;
  if (e >= k) return;
  const uint lane = get_sub_group_local_id();
  __global const ushort *he = hh + e * I;
  float4 hv[8];
  for (int j = 0; j < 4; j++) {
    hv[2 * j] = bf4(he + 8 * (16 * j + lane));
    hv[2 * j + 1] = bf4(he + 8 * (16 * j + lane) + 4);
  }
  const float we = bf(wts[e]);
  __global const uchar *rec = erec(W, ids[e]);
  const ulong dn_off = (ulong)I * H + 4ul * I * H / GQ;
  __global const uint *d0 = (__global const uint *)(rec + dn_off);
  __global const half *ds0 = (__global const half *)(rec + dn_off + (ulong)H * I / 2);

#ifdef ZP
  __global const uchar *zb = rec + ZP_GU(I, H, H) + (ulong)I * H / GQ;
#endif
  for (uint rr = 0; rr < rps; rr++) {
    const ulong row = r0 + rr;
    const uint4 w = intel_sub_group_block_read4(d0 + row * (I / 8));
    __global const half *srow = ds0 + row * (I / GQ);
    float acc = 0.0f;
#define STEP(J, WJ)                                                        \
  {                                                                        \
    float4 lo, hi;                                                         \
    I4X8(WJ, row * (I / GQ) + (16 * (J) + lane) * 8 / GQ, &lo, &hi);                                                    \
    acc = fma(dot(lo, hv[2 * (J)]) + dot(hi, hv[2 * (J) + 1]), vload_half((16 * (J) + lane) * 8 / GQ, srow), acc); \
  }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3)
#undef STEP
    acc = sub_group_reduce_add(acc);
    if (lane == 0) y[e * H + r0 + rr] = to_bf(rbf(acc) * we);
  }
}
#endif

#ifdef ETAB
// Verify / batch rows (<= 8) through the expert table: moe_{gate_up,down}_g{4,8}_i4 with the record address from the
// table and the scale index per word, as the decode _t kernels (bitwise equal to them, as the originals to decode).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_g4_i4_t(__global const uint *W, __global const half *S, __global const uint *eoff,
                                 __global const uint *elist, uint k, __global const ushort *x, uint ldx, __global ushort *hh,
                                 uint I, uint K, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint a = sgid / I, r = sgid % I;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  __global const uchar *rec = erec(W, e);
  const uint kw = K / 8, lane = get_sub_group_local_id();
  __global const uint *rg = (__global const uint *)rec + (ulong)r * kw, *ru = (__global const uint *)rec + (ulong)(I + r) * kw;
  __global const half *s0_ = (__global const half *)(rec + (ulong)I * K);
  __global const half *sg_ = s0_ + (ulong)r * (K / GQ), *su_ = s0_ + (ulong)(I + r) * (K / GQ);

#ifdef ZP
  __global const uchar *zb = rec + ZP_GU(I, K, K), *zbu = zb;
  const ulong zg0 = (ulong)r * (K / GQ), zu0 = (ulong)(I + r) * (K / GQ);
#endif
  __global const ushort *x0 = x + (ulong)(elist[c0 + min(np - 1, 0u)] / k) * ldx;
  __global const ushort *x1 = x + (ulong)(elist[c0 + min(np - 1, 1u)] / k) * ldx;
  __global const ushort *x2 = x + (ulong)(elist[c0 + min(np - 1, 2u)] / k) * ldx;
  __global const ushort *x3 = x + (ulong)(elist[c0 + min(np - 1, 3u)] / k) * ldx;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  for (uint u = 0; u < kw; u += 128) {
    const uint8 wg = intel_sub_group_block_read8(rg + u);
    const uint8 wu = intel_sub_group_block_read8(ru + u);
#define STEP(J, G, U) \
  { \
    const uint gi = (u + 16 * (J) + lane) * 8 / GQ; \
    const float sgv = vload_half(gi, sg_), suv = vload_half(gi, su_); \
    float4 glo, ghi, ulo, uhi; \
    I4X8(G, zg0 + gi, &glo, &ghi); \
    I4X8U(U, zu0 + gi, &ulo, &uhi); \
    if (np > 0) { __global const ushort *xk = x0 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g0 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g0); v0 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v0); } \
    if (np > 1) { __global const ushort *xk = x1 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g1 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g1); v1 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v1); } \
    if (np > 2) { __global const ushort *xk = x2 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g2 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g2); v2 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v2); } \
    if (np > 3) { __global const ushort *xk = x3 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g3 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g3); v3 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v3); } \
  }
    STEP(0, wg.s0, wu.s0) STEP(1, wg.s1, wu.s1) STEP(2, wg.s2, wu.s2) STEP(3, wg.s3, wu.s3)
    STEP(4, wg.s4, wu.s4) STEP(5, wg.s5, wu.s5) STEP(6, wg.s6, wu.s6) STEP(7, wg.s7, wu.s7)
#undef STEP
  }
#define OUT(J, G, V) \
  { \
    const float g = sub_group_reduce_add(G), v = sub_group_reduce_add(V); \
    if (lane == 0) hh[(ulong)elist[c0 + (J)] * I + r] = to_bf(rbf(silu_f(rbf(g))) * rbf(v)); \
  }
  if (np > 0) OUT(0, g0, v0)
  if (np > 1) OUT(1, g1, v1)
  if (np > 2) OUT(2, g2, v2)
  if (np > 3) OUT(3, g3, v3)
#undef OUT
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_g4_i4_t(__global const uint *W, __global const half *S, __global const uint *eoff,
                              __global const uint *elist, __global const ushort *hh, __global const ushort *wts,
                              __global ushort *y, uint H, uint I, uint rps, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = H / rps;
  const uint a = sgid / per, r0 = (sgid % per) * rps;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const uint lane = get_sub_group_local_id();
  __global const uchar *rec = erec(W, e);
  const ulong dn_off = (ulong)I * H + 4ul * I * H / GQ;
  __global const uint *d0 = (__global const uint *)(rec + dn_off);
  __global const half *ds0 = (__global const half *)(rec + dn_off + (ulong)H * I / 2);

#ifdef ZP
  __global const uchar *zb = rec + ZP_GU(I, H, H) + (ulong)I * H / GQ;
#endif
  const uint p0 = elist[c0 + min(np - 1, 0u)];
  const uint p1 = elist[c0 + min(np - 1, 1u)];
  const uint p2 = elist[c0 + min(np - 1, 2u)];
  const uint p3 = elist[c0 + min(np - 1, 3u)];
  for (uint rr = 0; rr < rps; rr++) {
    const ulong row = r0 + rr;
    const uint4 w = intel_sub_group_block_read4(d0 + row * (I / 8));
    __global const half *srow = ds0 + row * (I / GQ);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#define STEP(J, WJ) \
  { \
    float4 lo, hi; \
    I4X8(WJ, row * (I / GQ) + (16 * (J) + lane) * 8 / GQ, &lo, &hi); \
    const float sc = vload_half((16 * (J) + lane) * 8 / GQ, srow); \
    if (np > 0) { __global const ushort *hk = hh + (ulong)p0 * I + 8 * (16 * (J) + lane); a0 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a0); } \
    if (np > 1) { __global const ushort *hk = hh + (ulong)p1 * I + 8 * (16 * (J) + lane); a1 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a1); } \
    if (np > 2) { __global const ushort *hk = hh + (ulong)p2 * I + 8 * (16 * (J) + lane); a2 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a2); } \
    if (np > 3) { __global const ushort *hk = hh + (ulong)p3 * I + 8 * (16 * (J) + lane); a3 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a3); } \
  }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3)
#undef STEP
    float r;
    if (np > 0) { r = sub_group_reduce_add(a0); if (lane == 0) y[(ulong)p0 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p0])); }
    if (np > 1) { r = sub_group_reduce_add(a1); if (lane == 0) y[(ulong)p1 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p1])); }
    if (np > 2) { r = sub_group_reduce_add(a2); if (lane == 0) y[(ulong)p2 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p2])); }
    if (np > 3) { r = sub_group_reduce_add(a3); if (lane == 0) y[(ulong)p3 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p3])); }
  }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_g8_i4_t(__global const uint *W, __global const half *S, __global const uint *eoff,
                                 __global const uint *elist, uint k, __global const ushort *x, uint ldx, __global ushort *hh,
                                 uint I, uint K, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint a = sgid / I, r = sgid % I;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  __global const uchar *rec = erec(W, e);
  const uint kw = K / 8, lane = get_sub_group_local_id();
  __global const uint *rg = (__global const uint *)rec + (ulong)r * kw, *ru = (__global const uint *)rec + (ulong)(I + r) * kw;
  __global const half *s0_ = (__global const half *)(rec + (ulong)I * K);
  __global const half *sg_ = s0_ + (ulong)r * (K / GQ), *su_ = s0_ + (ulong)(I + r) * (K / GQ);

#ifdef ZP
  __global const uchar *zb = rec + ZP_GU(I, K, K), *zbu = zb;
  const ulong zg0 = (ulong)r * (K / GQ), zu0 = (ulong)(I + r) * (K / GQ);
#endif
  __global const ushort *x0 = x + (ulong)(elist[c0 + min(np - 1, 0u)] / k) * ldx;
  __global const ushort *x1 = x + (ulong)(elist[c0 + min(np - 1, 1u)] / k) * ldx;
  __global const ushort *x2 = x + (ulong)(elist[c0 + min(np - 1, 2u)] / k) * ldx;
  __global const ushort *x3 = x + (ulong)(elist[c0 + min(np - 1, 3u)] / k) * ldx;
  __global const ushort *x4 = x + (ulong)(elist[c0 + min(np - 1, 4u)] / k) * ldx;
  __global const ushort *x5 = x + (ulong)(elist[c0 + min(np - 1, 5u)] / k) * ldx;
  __global const ushort *x6 = x + (ulong)(elist[c0 + min(np - 1, 6u)] / k) * ldx;
  __global const ushort *x7 = x + (ulong)(elist[c0 + min(np - 1, 7u)] / k) * ldx;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f, v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
  for (uint u = 0; u < kw; u += 128) {
    const uint8 wg = intel_sub_group_block_read8(rg + u);
    const uint8 wu = intel_sub_group_block_read8(ru + u);
#define STEP(J, G, U) \
  { \
    const uint gi = (u + 16 * (J) + lane) * 8 / GQ; \
    const float sgv = vload_half(gi, sg_), suv = vload_half(gi, su_); \
    float4 glo, ghi, ulo, uhi; \
    I4X8(G, zg0 + gi, &glo, &ghi); \
    I4X8U(U, zu0 + gi, &ulo, &uhi); \
    if (np > 0) { __global const ushort *xk = x0 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g0 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g0); v0 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v0); } \
    if (np > 1) { __global const ushort *xk = x1 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g1 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g1); v1 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v1); } \
    if (np > 2) { __global const ushort *xk = x2 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g2 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g2); v2 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v2); } \
    if (np > 3) { __global const ushort *xk = x3 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g3 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g3); v3 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v3); } \
    if (np > 4) { __global const ushort *xk = x4 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g4 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g4); v4 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v4); } \
    if (np > 5) { __global const ushort *xk = x5 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g5 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g5); v5 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v5); } \
    if (np > 6) { __global const ushort *xk = x6 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g6 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g6); v6 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v6); } \
    if (np > 7) { __global const ushort *xk = x7 + 8 * (u + 16 * (J) + lane); const float4 x0 = bf4(xk), x1 = bf4(xk + 4); g7 = fma(dot(glo, x0) + dot(ghi, x1), sgv, g7); v7 = fma(dot(ulo, x0) + dot(uhi, x1), suv, v7); } \
  }
    STEP(0, wg.s0, wu.s0) STEP(1, wg.s1, wu.s1) STEP(2, wg.s2, wu.s2) STEP(3, wg.s3, wu.s3)
    STEP(4, wg.s4, wu.s4) STEP(5, wg.s5, wu.s5) STEP(6, wg.s6, wu.s6) STEP(7, wg.s7, wu.s7)
#undef STEP
  }
#define OUT(J, G, V) \
  { \
    const float g = sub_group_reduce_add(G), v = sub_group_reduce_add(V); \
    if (lane == 0) hh[(ulong)elist[c0 + (J)] * I + r] = to_bf(rbf(silu_f(rbf(g))) * rbf(v)); \
  }
  if (np > 0) OUT(0, g0, v0)
  if (np > 1) OUT(1, g1, v1)
  if (np > 2) OUT(2, g2, v2)
  if (np > 3) OUT(3, g3, v3)
  if (np > 4) OUT(4, g4, v4)
  if (np > 5) OUT(5, g5, v5)
  if (np > 6) OUT(6, g6, v6)
  if (np > 7) OUT(7, g7, v7)
#undef OUT
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_g8_i4_t(__global const uint *W, __global const half *S, __global const uint *eoff,
                              __global const uint *elist, __global const ushort *hh, __global const ushort *wts,
                              __global ushort *y, uint H, uint I, uint rps, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = H / rps;
  const uint a = sgid / per, r0 = (sgid % per) * rps;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const uint lane = get_sub_group_local_id();
  __global const uchar *rec = erec(W, e);
  const ulong dn_off = (ulong)I * H + 4ul * I * H / GQ;
  __global const uint *d0 = (__global const uint *)(rec + dn_off);
  __global const half *ds0 = (__global const half *)(rec + dn_off + (ulong)H * I / 2);

#ifdef ZP
  __global const uchar *zb = rec + ZP_GU(I, H, H) + (ulong)I * H / GQ;
#endif
  const uint p0 = elist[c0 + min(np - 1, 0u)];
  const uint p1 = elist[c0 + min(np - 1, 1u)];
  const uint p2 = elist[c0 + min(np - 1, 2u)];
  const uint p3 = elist[c0 + min(np - 1, 3u)];
  const uint p4 = elist[c0 + min(np - 1, 4u)];
  const uint p5 = elist[c0 + min(np - 1, 5u)];
  const uint p6 = elist[c0 + min(np - 1, 6u)];
  const uint p7 = elist[c0 + min(np - 1, 7u)];
  for (uint rr = 0; rr < rps; rr++) {
    const ulong row = r0 + rr;
    const uint4 w = intel_sub_group_block_read4(d0 + row * (I / 8));
    __global const half *srow = ds0 + row * (I / GQ);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#define STEP(J, WJ) \
  { \
    float4 lo, hi; \
    I4X8(WJ, row * (I / GQ) + (16 * (J) + lane) * 8 / GQ, &lo, &hi); \
    const float sc = vload_half((16 * (J) + lane) * 8 / GQ, srow); \
    if (np > 0) { __global const ushort *hk = hh + (ulong)p0 * I + 8 * (16 * (J) + lane); a0 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a0); } \
    if (np > 1) { __global const ushort *hk = hh + (ulong)p1 * I + 8 * (16 * (J) + lane); a1 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a1); } \
    if (np > 2) { __global const ushort *hk = hh + (ulong)p2 * I + 8 * (16 * (J) + lane); a2 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a2); } \
    if (np > 3) { __global const ushort *hk = hh + (ulong)p3 * I + 8 * (16 * (J) + lane); a3 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a3); } \
    if (np > 4) { __global const ushort *hk = hh + (ulong)p4 * I + 8 * (16 * (J) + lane); a4 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a4); } \
    if (np > 5) { __global const ushort *hk = hh + (ulong)p5 * I + 8 * (16 * (J) + lane); a5 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a5); } \
    if (np > 6) { __global const ushort *hk = hh + (ulong)p6 * I + 8 * (16 * (J) + lane); a6 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a6); } \
    if (np > 7) { __global const ushort *hk = hh + (ulong)p7 * I + 8 * (16 * (J) + lane); a7 = fma(dot(lo, bf4(hk)) + dot(hi, bf4(hk + 4)), sc, a7); } \
  }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3)
#undef STEP
    float r;
    if (np > 0) { r = sub_group_reduce_add(a0); if (lane == 0) y[(ulong)p0 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p0])); }
    if (np > 1) { r = sub_group_reduce_add(a1); if (lane == 0) y[(ulong)p1 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p1])); }
    if (np > 2) { r = sub_group_reduce_add(a2); if (lane == 0) y[(ulong)p2 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p2])); }
    if (np > 3) { r = sub_group_reduce_add(a3); if (lane == 0) y[(ulong)p3 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p3])); }
    if (np > 4) { r = sub_group_reduce_add(a4); if (lane == 0) y[(ulong)p4 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p4])); }
    if (np > 5) { r = sub_group_reduce_add(a5); if (lane == 0) y[(ulong)p5 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p5])); }
    if (np > 6) { r = sub_group_reduce_add(a6); if (lane == 0) y[(ulong)p6 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p6])); }
    if (np > 7) { r = sub_group_reduce_add(a7); if (lane == 0) y[(ulong)p7 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p7])); }
  }
}

#endif
