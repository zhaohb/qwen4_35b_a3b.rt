// Prefill (chunk) experts on DPAS for the GPTQ int4 and BF16 formats, 256 registers per thread (as the MXFP8
// moe_*_dpas3 kernels): the expert's pair tile (<= 64 rows of sorted activations) times 16 weight rows per
// sub-group, 32 k per step. int4: B = bf16(q - 8) (exact), per 128-group partial sums scaled into the totals
// (acc += s_r * partial; the weights are never rounded); gate and up rows as 2I rows with fp32 out (moe_act_f32
// applies SwiGLU). BF16: B = the bf16 rows.
#include "q4common.h"

#define SG 16
#ifndef GQ
#define GQ 128
#endif

#define M3_DECL(P) float8 P##0 = 0, P##1 = 0, P##2 = 0, P##3 = 0, P##4 = 0, P##5 = 0, P##6 = 0, P##7 = 0;
#define M3_DP(P, i, A, B) P##i = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, A)), B, P##i);
#define M3_ALL(P, A, B) M3_DP(P, 0, A, B) M3_DP(P, 1, A, B) M3_DP(P, 2, A, B) M3_DP(P, 3, A, B) \
  M3_DP(P, 4, A, B) M3_DP(P, 5, A, B) M3_DP(P, 6, A, B) M3_DP(P, 7, A, B)
#define M3_SCALE(C, Q, i, s) C##i += Q##i * (s); Q##i = 0;
#define M3_SCALE_ALL(C, Q, s) M3_SCALE(C, Q, 0, s) M3_SCALE(C, Q, 1, s) M3_SCALE(C, Q, 2, s) M3_SCALE(C, Q, 3, s) \
  M3_SCALE(C, Q, 4, s) M3_SCALE(C, Q, 5, s) M3_SCALE(C, Q, 6, s) M3_SCALE(C, Q, 7, s)

// bf16(n - 8) of nibbles 2i, 2i + 1 of w, packed (low = k even).
inline uint i4bfpair(uint w, uint i) {
  const int n0 = (int)((w >> (8 * i)) & 15u) - 8, n1 = (int)((w >> (8 * i + 4)) & 15u) - 8;
  return (as_uint((float)n0) >> 16) | (as_uint((float)n1) & 0xffff0000u);
}
// The 32 k of 4 words as the two k16 B operands.
inline void i4_unit_b(uint4 w, int8 *b0, int8 *b1) {
  *b0 = (int8)(i4bfpair(w.s0, 0), i4bfpair(w.s0, 1), i4bfpair(w.s0, 2), i4bfpair(w.s0, 3),
               i4bfpair(w.s1, 0), i4bfpair(w.s1, 1), i4bfpair(w.s1, 2), i4bfpair(w.s1, 3));
  *b1 = (int8)(i4bfpair(w.s2, 0), i4bfpair(w.s2, 1), i4bfpair(w.s2, 2), i4bfpair(w.s2, 3),
               i4bfpair(w.s3, 0), i4bfpair(w.s3, 1), i4bfpair(w.s3, 2), i4bfpair(w.s3, 3));
}

#define A_READ(SRC, K, u)                                                                                             \
  ushort a0[64], a1[64];                                                                                              \
  intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)SRC, (K) * 2, tl.y + tl.z, (K) * 2, (int2)(32 * u, tl.y), a0);      \
  intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)SRC, (K) * 2, tl.y + tl.z, (K) * 2, (int2)(32 * u, tl.y + 32), a0 + 32); \
  intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)SRC, (K) * 2, tl.y + tl.z, (K) * 2, (int2)(32 * u + 16, tl.y), a1); \
  intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)SRC, (K) * 2, tl.y + tl.z, (K) * 2, (int2)(32 * u + 16, tl.y + 32), a1 + 32);

#define F_OUT(i)                                                                                                      \
  {                                                                                                                   \
    float v[8];                                                                                                       \
    vstore8(c##i, 0, v);                                                                                              \
    for (uint m = 0; m < 8; m++)                                                                                      \
      if (8 * i + m < tl.z) out[(ulong)(tl.y + 8 * i + m) * 2 * I + r] = v[m];                                        \
  }

// gate||up rows (2I per expert) -> fp32 out[pair][2I] (pairs in sorted order).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gu_dpas_i4(__global const uint *W, __global const half *S, __global const uint4 *tiles,
                             __global const uint *ntiles, __global const ushort *Xs, __global float *out, uint I, uint K) {
  const uint rgs = 2 * I / 64;
  const uint ti = get_group_id(0) / rgs, rg = get_group_id(0) % rgs;
  if (ti >= *ntiles) return;
  const uint4 tl = tiles[ti];
  const uint lane = get_sub_group_local_id();
  const uint r = rg * 64 + get_sub_group_id() * 16 + lane;
  const ulong row = (ulong)tl.x * 2 * I + r;
  const uint kw = K / 8;
  M3_DECL(c)
  M3_DECL(q)
  for (uint u = 0; u < K / 32; u++) {
    A_READ(Xs, K, u)
    int8 b0, b1;
    i4_unit_b(vload4(0, W + row * kw + 4 * u), &b0, &b1);
    M3_ALL(q, a0, b0)
    M3_ALL(q, a1, b1)
    if ((u & 3u) == 3u) {
      const float s = vload_half(u / 4, S + row * (K / GQ));
      M3_SCALE_ALL(c, q, s)
    }
  }
  F_OUT(0) F_OUT(1) F_OUT(2) F_OUT(3) F_OUT(4) F_OUT(5) F_OUT(6) F_OUT(7)
}

#define DN_OUT(i)                                                                                                     \
  {                                                                                                                   \
    float v[8];                                                                                                       \
    vstore8(c##i, 0, v);                                                                                              \
    for (uint m = 0; m < 8; m++)                                                                                      \
      if (8 * i + m < tl.z) {                                                                                         \
        const uint pair = elist[tl.y + 8 * i + m];                                                                    \
        y[(ulong)pair * H + r] = to_bf(rbf(v[m]) * bf(wts[pair]));                                                    \
      }                                                                                                               \
  }

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_dpas_i4(__global const uint *W, __global const half *S, __global const uint4 *tiles,
                               __global const uint *ntiles, __global const uint *elist, __global const ushort *hs,
                               __global const ushort *wts, __global ushort *y, uint H, uint I) {
  const uint rgs = H / 64;
  const uint ti = get_group_id(0) / rgs, rg = get_group_id(0) % rgs;
  if (ti >= *ntiles) return;
  const uint4 tl = tiles[ti];
  const uint lane = get_sub_group_local_id();
  const uint r = rg * 64 + get_sub_group_id() * 16 + lane;
  const ulong row = (ulong)tl.x * H + r;
  const uint kw = I / 8;
  M3_DECL(c)
  M3_DECL(q)
  for (uint u = 0; u < I / 32; u++) {
    A_READ(hs, I, u)
    int8 b0, b1;
    i4_unit_b(vload4(0, W + row * kw + 4 * u), &b0, &b1);
    M3_ALL(q, a0, b0)
    M3_ALL(q, a1, b1)
    if ((u & 3u) == 3u) {
      const float s = vload_half(u / 4, S + row * (I / GQ));
      M3_SCALE_ALL(c, q, s)
    }
  }
  DN_OUT(0) DN_OUT(1) DN_OUT(2) DN_OUT(3) DN_OUT(4) DN_OUT(5) DN_OUT(6) DN_OUT(7)
}

// BF16 experts: as moe_gate_up_dpas3 / moe_down_dpas3 with the bf16 rows as B.
#define GU_OUT(i)                                                                                                     \
  {                                                                                                                   \
    float g[8], v[8];                                                                                                 \
    vstore8(ag##i, 0, g);                                                                                             \
    vstore8(au##i, 0, v);                                                                                             \
    for (uint m = 0; m < 8; m++)                                                                                      \
      if (8 * i + m < tl.z) hs[(ulong)(tl.y + 8 * i + m) * I + r] = to_bf(rbf(silu_f(rbf(g[m]))) * rbf(v[m]));        \
  }

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_dpas_bf(__global const ushort *W, __global const uchar *S, __global const uint4 *tiles,
                                  __global const uint *ntiles, __global const ushort *Xs, __global ushort *hs, uint I, uint K) {
  const uint rgs = I / 64;
  const uint ti = get_group_id(0) / rgs, rg = get_group_id(0) % rgs;
  if (ti >= *ntiles) return;
  const uint4 tl = tiles[ti];
  const uint lane = get_sub_group_local_id();
  const uint r = rg * 64 + get_sub_group_id() * 16 + lane;
  __global const uint *wg = (__global const uint *)(W + ((ulong)tl.x * 2 * I + r) * K);
  __global const uint *wu = (__global const uint *)(W + ((ulong)tl.x * 2 * I + I + r) * K);
  M3_DECL(ag)
  M3_DECL(au)
  for (uint u = 0; u < K / 32; u++) {
    A_READ(Xs, K, u)
    const int8 g0 = as_int8(vload8(0, wg + 16 * u)), g1 = as_int8(vload8(1, wg + 16 * u));
    const int8 u0 = as_int8(vload8(0, wu + 16 * u)), u1 = as_int8(vload8(1, wu + 16 * u));
    M3_ALL(ag, a0, g0)
    M3_ALL(ag, a1, g1)
    M3_ALL(au, a0, u0)
    M3_ALL(au, a1, u1)
  }
  GU_OUT(0) GU_OUT(1) GU_OUT(2) GU_OUT(3) GU_OUT(4) GU_OUT(5) GU_OUT(6) GU_OUT(7)
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_dpas_bf(__global const ushort *W, __global const uchar *S, __global const uint4 *tiles,
                               __global const uint *ntiles, __global const uint *elist, __global const ushort *hs,
                               __global const ushort *wts, __global ushort *y, uint H, uint I) {
  const uint rgs = H / 64;
  const uint ti = get_group_id(0) / rgs, rg = get_group_id(0) % rgs;
  if (ti >= *ntiles) return;
  const uint4 tl = tiles[ti];
  const uint lane = get_sub_group_local_id();
  const uint r = rg * 64 + get_sub_group_id() * 16 + lane;
  __global const uint *w = (__global const uint *)(W + ((ulong)tl.x * H + r) * I);
  M3_DECL(c)
  for (uint u = 0; u < I / 32; u++) {
    A_READ(hs, I, u)
    const int8 b0 = as_int8(vload8(0, w + 16 * u)), b1 = as_int8(vload8(1, w + 16 * u));
    M3_ALL(c, a0, b0)
    M3_ALL(c, a1, b1)
  }
  DN_OUT(0) DN_OUT(1) DN_OUT(2) DN_OUT(3) DN_OUT(4) DN_OUT(5) DN_OUT(6) DN_OUT(7)
}

#ifdef ETAB
// MoE offload: moe_gu_dpas_i4 / moe_down_dpas_i4 with the experts addressed through the layer's
// expert table E[256] (record layout as in qwen4moe.cl). Only the addresses differ; built only with -DETAB.
inline __global const uchar *erec(__global const uint *W, uint e) { return (__global const uchar *)(((__global const ulong *)W)[e]); }

#ifdef ZP
// asymmetric records (OpenVINO): the zero points after the down scales (gate||up [2I][K/GQ], then down [H][I/GQ])
#define ZP_GU(I, K, H) ((ulong)(I) * (K) + 4ul * (I) * (K) / GQ + (ulong)(H) * (I) / 2 + 2ul * (H) * (I) / GQ)
inline int zpn(__global const uchar *zb, ulong i) { return (int)((zb[i >> 1] >> ((i & 1) << 2)) & 15); }
// bf16(n - z) pairs (exact) for the B operands
inline uint i4zbfpair(uint w, uint i, int z) {
  const int n0 = (int)((w >> (8 * i)) & 15u) - z, n1 = (int)((w >> (8 * i + 4)) & 15u) - z;
  return (as_uint((float)n0) >> 16) | (as_uint((float)n1) & 0xffff0000u);
}
inline void i4z_unit_b(uint4 w, int z, int8 *b0, int8 *b1) {
  *b0 = (int8)(i4zbfpair(w.s0, 0, z), i4zbfpair(w.s0, 1, z), i4zbfpair(w.s0, 2, z), i4zbfpair(w.s0, 3, z),
               i4zbfpair(w.s1, 0, z), i4zbfpair(w.s1, 1, z), i4zbfpair(w.s1, 2, z), i4zbfpair(w.s1, 3, z));
  *b1 = (int8)(i4zbfpair(w.s2, 0, z), i4zbfpair(w.s2, 1, z), i4zbfpair(w.s2, 2, z), i4zbfpair(w.s2, 3, z),
               i4zbfpair(w.s3, 0, z), i4zbfpair(w.s3, 1, z), i4zbfpair(w.s3, 2, z), i4zbfpair(w.s3, 3, z));
}
#define UNIT_B(W, ZI, B0, B1) i4z_unit_b(W, zpn(zb, ZI), B0, B1)
#else
#define UNIT_B(W, ZI, B0, B1) i4_unit_b(W, B0, B1)
#endif

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gu_dpas_i4_t(__global const uint *W, __global const half *S, __global const uint4 *tiles,
                               __global const uint *ntiles, __global const ushort *Xs, __global float *out, uint I, uint K) {
  const uint rgs = 2 * I / 64;
  const uint ti = get_group_id(0) / rgs, rg = get_group_id(0) % rgs;
  if (ti >= *ntiles) return;
  const uint4 tl = tiles[ti];
  const uint lane = get_sub_group_local_id();
  const uint r = rg * 64 + get_sub_group_id() * 16 + lane;
  __global const uchar *rec = erec(W, tl.x);
  const uint kw = K / 8;
  __global const uint *wrow = (__global const uint *)rec + (ulong)r * kw;
  __global const half *srow = (__global const half *)(rec + (ulong)I * K) + (ulong)r * (K / GQ);
#ifdef ZP
  __global const uchar *zb = rec + ZP_GU(I, K, K);
  const ulong zr = (ulong)r * (K / GQ);
#endif
  M3_DECL(c)
  M3_DECL(q)
  for (uint u = 0; u < K / 32; u++) {
    A_READ(Xs, K, u)
    int8 b0, b1;
    UNIT_B(vload4(0, wrow + 4 * u), zr + u * 32 / GQ, &b0, &b1);
    M3_ALL(q, a0, b0)
    M3_ALL(q, a1, b1)
    if ((u + 1) * 32 % GQ == 0) {
      const float s = vload_half(u * 32 / GQ, srow);
      M3_SCALE_ALL(c, q, s)
    }
  }
  F_OUT(0) F_OUT(1) F_OUT(2) F_OUT(3) F_OUT(4) F_OUT(5) F_OUT(6) F_OUT(7)
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_dpas_i4_t(__global const uint *W, __global const half *S, __global const uint4 *tiles,
                                 __global const uint *ntiles, __global const uint *elist, __global const ushort *hs,
                                 __global const ushort *wts, __global ushort *y, uint H, uint I) {
  const uint rgs = H / 64;
  const uint ti = get_group_id(0) / rgs, rg = get_group_id(0) % rgs;
  if (ti >= *ntiles) return;
  const uint4 tl = tiles[ti];
  const uint lane = get_sub_group_local_id();
  const uint r = rg * 64 + get_sub_group_id() * 16 + lane;
  __global const uchar *rec = erec(W, tl.x);
  const ulong dn_off = (ulong)I * H + 4ul * I * H / GQ;
  const uint kw = I / 8;
  __global const uint *wrow = (__global const uint *)(rec + dn_off) + (ulong)r * kw;
  __global const half *srow = (__global const half *)(rec + dn_off + (ulong)H * I / 2) + (ulong)r * (I / GQ);
#ifdef ZP
  __global const uchar *zb = rec + ZP_GU(I, H, H) + (ulong)I * H / GQ;
  const ulong zr = (ulong)r * (I / GQ);
#endif
  M3_DECL(c)
  M3_DECL(q)
  for (uint u = 0; u < I / 32; u++) {
    A_READ(hs, I, u)
    int8 b0, b1;
    UNIT_B(vload4(0, wrow + 4 * u), zr + u * 32 / GQ, &b0, &b1);
    M3_ALL(q, a0, b0)
    M3_ALL(q, a1, b1)
    if ((u + 1) * 32 % GQ == 0) {
      const float s = vload_half(u * 32 / GQ, srow);
      M3_SCALE_ALL(c, q, s)
    }
  }
  DN_OUT(0) DN_OUT(1) DN_OUT(2) DN_OUT(3) DN_OUT(4) DN_OUT(5) DN_OUT(6) DN_OUT(7)
}
#endif
