// Qwen4-35B-A3B prefill kernels (P4), own module: the decode module is not touched.
// M1: M-row GEMMs whose per-lane arithmetic is exactly that of the decode GEMVs (same k order per lane, same
// sub-group reduction, same bf16 rounding), so a prefilled chunk is bitwise equal to token-by-token decode.
#include "q4common.h"

#define SG 16

#ifdef WQ4A
#include "q4a.h"

// PLE n-gram rows (int8, one fp16 scale per row) for M tokens.
__kernel void ple_gather_m_i8(__global const uchar *table, __global const uchar *scales, __global const ulong *rows,
                              uint ldr, __global ushort *emb, uint lde, uint width, uint M) {
  const uint gi = get_global_id(0), per = 16 * width;
  if (gi >= per * M) return;
  const uint tt = gi / per, i = gi % per;
  const uint h = i / width, d = i % width;
  const ulong r = rows[(ulong)tt * ldr + h];
  emb[(ulong)tt * lde + i] = to_bf((float)as_char(table[r * width + d]) * vload_half(r, (__global const half *)scales));
}

// DPAS GEMM on Q4A weights: out[t][n] = sum_k W[n][k] X[t][k] over k in [k0, k1) for a tile of 64 rows t x 256
// columns n per work-group (16 sub-groups of 16 columns; a lane's column is its weight row). B = bf16(q - z), exact;
// each group's 4 steps of 32 k accumulate in q, then c += q * s (s: the lane's row scale). The structure of the int4
// expert DPAS kernels (moe_gu_dpas_i4).
#define QD_DECL(P) float8 P##0 = 0, P##1 = 0, P##2 = 0, P##3 = 0, P##4 = 0, P##5 = 0, P##6 = 0, P##7 = 0;
#define QD_DP(P, i, A, B) P##i = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, A)), B, P##i);
#define QD_ALL(P, A, B) QD_DP(P, 0, A, B) QD_DP(P, 1, A, B) QD_DP(P, 2, A, B) QD_DP(P, 3, A, B) \
  QD_DP(P, 4, A, B) QD_DP(P, 5, A, B) QD_DP(P, 6, A, B) QD_DP(P, 7, A, B)
#define QD_SC(i, sc) c##i += q##i * (sc); q##i = 0;
#define QD_SCALE(sc) QD_SC(0, sc) QD_SC(1, sc) QD_SC(2, sc) QD_SC(3, sc) QD_SC(4, sc) QD_SC(5, sc) QD_SC(6, sc) QD_SC(7, sc)

#define QD_BODY(K0, K1)                                                                                       \
  const uint gnn = (N + 255) / 256;                                                                           \
  const uint lane = get_sub_group_local_id();                                                                 \
  const uint n = gn * 256 + get_sub_group_id() * 16 + lane;                                                   \
  const uint t0 = gt * 64;                                                                                    \
  __global const uchar *row = q4a_row(W, min(n, N - 1), K);                                                   \
  __global const uint *wq = (__global const uint *)row;                                                       \
  __global const half *ws = (__global const half *)(row + K / 2);                                             \
  __global const uchar *wz = row + K / 2 + K / 64;                                                            \
  QD_DECL(c)                                                                                                  \
  QD_DECL(q)                                                                                                  \
  for (uint k = (K0); k < (K1); k += 32) {                                                                    \
    ushort a0[64], a1[64];                                                                                    \
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)X, K * 2, T, ldx * 2, (int2)(k, t0), a0);      \
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)X, K * 2, T, ldx * 2, (int2)(k, t0 + 32), a0 + 32); \
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)X, K * 2, T, ldx * 2, (int2)(k + 16, t0), a1); \
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)X, K * 2, T, ldx * 2, (int2)(k + 16, t0 + 32), a1 + 32); \
    const uint g = k / 128;                                                                                   \
    int8 b0, b1;                                                                                              \
    q4a_unit_b(vload4(0, wq + k / 8), (int)q4a_zero(wz, g), &b0, &b1);                                        \
    QD_ALL(q, a0, b0)                                                                                         \
    QD_ALL(q, a1, b1)                                                                                         \
    if ((k + 32) % 128 == 0) {                                                                                \
      const float sc = vload_half(g, ws);                                                                     \
      QD_SCALE(sc)                                                                                            \
    }                                                                                                         \
  }

#define QD_OUT_BF(i)                                                                                          \
  {                                                                                                           \
    float v[8];                                                                                               \
    vstore8(c##i, 0, v);                                                                                      \
    for (uint m = 0; m < 8; m++) {                                                                            \
      const uint t = t0 + 8 * (i) + m;                                                                        \
      if (t < T && n < N) Y[(ulong)t * ldy + n] = to_bf(v[m]);                                                \
    }                                                                                                         \
  }
#define QD_OUT_SK(i)                                                                                          \
  {                                                                                                           \
    float v[8];                                                                                               \
    vstore8(c##i, 0, v);                                                                                      \
    for (uint m = 0; m < 8; m++) {                                                                            \
      const uint t = t0 + 8 * (i) + m;                                                                        \
      if (t < T && n < N) ps[(ulong)t * ldp + n] = v[m];                                                      \
    }                                                                                                         \
  }

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_q4a_dpas(__global const uchar *W, uint N, uint K, __global const ushort *X, uint ldx, uint T,
                            __global ushort *Y, uint ldy) {
  const uint gnn0 = (N + 255) / 256;
  const uint gn = get_group_id(0) % gnn0, gt = get_group_id(0) / gnn0;
  QD_BODY(0, K)
  QD_OUT_BF(0) QD_OUT_BF(1) QD_OUT_BF(2) QD_OUT_BF(3) QD_OUT_BF(4) QD_OUT_BF(5) QD_OUT_BF(6) QD_OUT_BF(7)
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_q4a_dpas_sk(__global const uchar *W, uint N, uint K, uint S, __global const ushort *X, uint ldx,
                               uint T, __global float *part, uint ldp) {
  const uint gnn0 = (N + 255) / 256, gtt = (T + 63) / 64;
  const uint g0 = get_group_id(0);
  const uint sl = g0 / (gnn0 * gtt), r = g0 % (gnn0 * gtt);
  const uint gn = r % gnn0, gt = r / gnn0;
  const uint kl = K / S;
  QD_BODY(sl * kl, (sl + 1) * kl)
  __global float *ps = part + (ulong)sl * N;
  QD_OUT_SK(0) QD_OUT_SK(1) QD_OUT_SK(2) QD_OUT_SK(3) QD_OUT_SK(4) QD_OUT_SK(5) QD_OUT_SK(6) QD_OUT_SK(7)
}
#endif
#define MB 16  // activation rows per pass (accumulators per lane)

// Same as the decode module's: the S split-K partials of element i summed in slice order.
inline float sum_parts(__global const float *part, uint S, uint N, uint i) {
  float v = 0.0f;
  for (uint s = 0; s < S; s++) v += part[(ulong)s * N + i];
  return v;
}

// Y[m * ldy + n] = bf16(sum_k W[n][k] X[m * ldx + k]) for m < M (gemv_bf16 per row m). One sub-group per row n;
// each 128-column block of the weight row is read once and applied to MB activation rows.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_bf16_m(__global const ushort *W, __global const ushort *X, __global ushort *Y, uint N, uint K,
                          uint M, uint ldx, uint ldy) {
  const uint n = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (n >= N) return;
  __global const ushort *w = W + (ulong)n * K;
  for (uint m0 = 0; m0 < M; m0 += MB) {
    const uint mb = min((uint)MB, M - m0);
    float acc[MB];
    for (uint j = 0; j < MB; j++) acc[j] = 0.0f;
    for (uint k = 0; k < K; k += 128) {
      const ushort8 wv = intel_sub_group_block_read_us8(w + k);
      for (uint j = 0; j < mb; j++) {
        const ushort8 xv = intel_sub_group_block_read_us8(X + (ulong)(m0 + j) * ldx + k);
        float a = acc[j];
        a = fma(bf(wv.s0), bf(xv.s0), a);
        a = fma(bf(wv.s1), bf(xv.s1), a);
        a = fma(bf(wv.s2), bf(xv.s2), a);
        a = fma(bf(wv.s3), bf(xv.s3), a);
        a = fma(bf(wv.s4), bf(xv.s4), a);
        a = fma(bf(wv.s5), bf(xv.s5), a);
        a = fma(bf(wv.s6), bf(xv.s6), a);
        a = fma(bf(wv.s7), bf(xv.s7), a);
        acc[j] = a;
      }
    }
    for (uint j = 0; j < mb; j++) {
      const float r = sub_group_reduce_add(acc[j]);
      if (get_sub_group_local_id() == 0) Y[(ulong)(m0 + j) * ldy + n] = to_bf(r);
    }
  }
}

// Split-K partials for M rows (gemv_bf16_sk per row m): part[m * ldp + s * N + n] over k in slice s, rows n < NR.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_bf16_sk_m(__global const ushort *W, __global const ushort *X, __global float *part, uint N, uint K,
                             uint S, uint NR, uint M, uint ldx, uint ldp) {
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (sg >= NR * S) return;
  const uint n = sg % NR, s = sg / NR;
  const uint kl = K / S, k0 = s * kl;
  __global const ushort *w = W + (ulong)n * K;
  for (uint m0 = 0; m0 < M; m0 += MB) {
    const uint mb = min((uint)MB, M - m0);
    float acc[MB];
    for (uint j = 0; j < MB; j++) acc[j] = 0.0f;
    for (uint k = k0; k < k0 + kl; k += 128) {
      const ushort8 wv = intel_sub_group_block_read_us8(w + k);
      for (uint j = 0; j < mb; j++) {
        const ushort8 xv = intel_sub_group_block_read_us8(X + (ulong)(m0 + j) * ldx + k);
        float a = acc[j];
        a = fma(bf(wv.s0), bf(xv.s0), a);
        a = fma(bf(wv.s1), bf(xv.s1), a);
        a = fma(bf(wv.s2), bf(xv.s2), a);
        a = fma(bf(wv.s3), bf(xv.s3), a);
        a = fma(bf(wv.s4), bf(xv.s4), a);
        a = fma(bf(wv.s5), bf(xv.s5), a);
        a = fma(bf(wv.s6), bf(xv.s6), a);
        a = fma(bf(wv.s7), bf(xv.s7), a);
        acc[j] = a;
      }
    }
    for (uint j = 0; j < mb; j++) {
      const float r = sub_group_reduce_add(acc[j]);
      if (get_sub_group_local_id() == 0) part[(ulong)(m0 + j) * ldp + (ulong)s * N + n] = r;
    }
  }
}

// hc_up_mix_sk for M rows (identical per-row arithmetic): every 128-column block of a W_up row is read once and
// applied to up to MB rows. Rows m: part at part + m ldp (stride NS, S slices), n at n + m ldn, mixed at
// mixed + m ldm, inj at inj + m ldi. Work-group = 16 output columns (64 W_up rows, 4 per sub-group).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_up_mix_sk_m(__global const ushort *Wup, __global const float *part, uint S, uint ldp,
                             __global const ushort *n, uint ldn, __global ushort *mixed, uint ldm, __global ushort *inj,
                             uint ldi, uint H, uint hc, uint lr, uint ninj, uint NS, uint M) {
  __local float tl[MB][256];
  __local float g[MB][4][16];
  const uint lid = get_local_id(0), nl = get_local_size(0);
  const uint i0 = get_group_id(0) * 16;
  const uint sgi = get_sub_group_id(), lane = get_sub_group_local_id();
  for (uint m0 = 0; m0 < M; m0 += MB) {
    const uint mb = min((uint)MB, M - m0);
    for (uint e = lid; e < mb * lr; e += nl) {
      const uint j = e / lr, i = e % lr;
      tl[j][i] = bf(to_bf(silu_f(rbf(rbf(sum_parts(part + (ulong)(m0 + j) * ldp, S, NS, i)) / hc))));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint rr = 0; rr < 4; rr++) {
      const uint q = sgi * 4 + rr;  // 0..63
      const uint s = q / 16, ii = q % 16;
      if (s < hc) {
        float acc[MB];
        for (uint j = 0; j < MB; j++) acc[j] = 0.0f;
#ifdef WQ4A
        __global const uchar *qrow = q4a_row(Wup, s * H + i0 + ii, lr);
        for (uint k = 0; k < lr; k += 128) {
          const uint w = intel_sub_group_block_read((__global const uint *)qrow + k / 8);
          const uint gq = k / 128;
          float4 lo, hi;
          q4z_x8(w, q4a_zero(qrow + lr / 2 + lr / 64, gq), &lo, &hi);
          const float sc = vload_half(gq, (__global const half *)(qrow + lr / 2));
          for (uint j = 0; j < mb; j++) {
            __local const float *xk = &tl[j][k + 8 * lane];
            acc[j] = fma(dot(lo, vload4(0, xk)) + dot(hi, vload4(0, xk + 4)), sc, acc[j]);
          }
        }
        {
#else
        __global const ushort *w = Wup + (ulong)(s * H + i0 + ii) * lr;
        for (uint k = 0; k < lr; k += 128) {
          const ushort8 wv = intel_sub_group_block_read_us8(w + k);
          for (uint j = 0; j < mb; j++) {
            __local const float *xk = &tl[j][k + lane];
            float a = acc[j];
            a = fma(bf(wv.s0), xk[0], a);
            a = fma(bf(wv.s1), xk[16], a);
            a = fma(bf(wv.s2), xk[32], a);
            a = fma(bf(wv.s3), xk[48], a);
            a = fma(bf(wv.s4), xk[64], a);
            a = fma(bf(wv.s5), xk[80], a);
            a = fma(bf(wv.s6), xk[96], a);
            a = fma(bf(wv.s7), xk[112], a);
            acc[j] = a;
          }
#endif
        }
        for (uint j = 0; j < mb; j++) {
          const float r = sub_group_reduce_add(acc[j]);
          if (lane == 0) g[j][s][ii] = rbf(sigmoid_f(rbf(r)));
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint e = lid; e < mb * 16; e += nl) {
      const uint j = e / 16, col = e % 16, i = i0 + col;
      __global const ushort *nr = n + (ulong)(m0 + j) * ldn;
      float acc = 0.0f;
      for (uint s = 0; s < hc; s++) acc += rbf(g[j][s][col] * bf(nr[s * H + i]));
      mixed[(ulong)(m0 + j) * ldm + i] = to_bf(acc / (float)hc);
    }
    if (get_group_id(0) == 0) {
      for (uint e = lid; e < mb * ninj; e += nl) {
        const uint j = e / ninj, s = e % ninj;
        const float raw = rbf(sum_parts(part + (ulong)(m0 + j) * ldp, S, NS, lr + s));
        const float a = rbf(raw / (float)hc);
        inj[(ulong)(m0 + j) * ldi + s] = to_bf(2.0f * rbf(sigmoid_f(a)));
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// ---------------------------------------------------------------------------------------------------------
// M2: routed experts grouped by expert. Same FP8 helpers as the decode module (exact E4M3 -> fp16 x 2^-8 shift
// decode, E8M0 x 256 scale); per-lane arithmetic identical to moe_gate_up_act / moe_down_h.
inline float4 fp8x4(uint w) {
  const uint lo = w & 0x00FF00FFu;
  const uint hi = (w >> 8) & 0x00FF00FFu;
  const uint hlo = ((lo & 0x007F007Fu) << 7) | ((lo & 0x00800080u) << 8);
  const uint hhi = ((hi & 0x007F007Fu) << 7) | ((hi & 0x00800080u) << 8);
  const float2 a = convert_float2(as_half2(hlo));
  const float2 b = convert_float2(as_half2(hhi));
  return (float4)(a.x, b.x, a.y, b.y);
}
inline float e8m0_x256(uint s) { return as_float((s + 8u) << 23); }
inline float4 bf4(__global const ushort *p) {
  const ushort4 v = vload4(0, p);
  return (float4)(bf(v.x), bf(v.y), bf(v.z), bf(v.w));
}

// Counting sort of the chunk's (token, slot) pairs (pair = token * k + slot, ids[pair] = expert) by expert, pairs of
// an expert in pair order: elist[eoff[e] .. eoff[e + 1]). One thread (n = M k <= a few thousand).
__kernel void moe_group(__global const uint *ids, uint n, uint ne, __global uint *eoff, __global uint *elist) {
  if (get_global_id(0) != 0) return;
  for (uint e = 0; e <= ne; e++) eoff[e] = 0;
  for (uint p = 0; p < n; p++) eoff[ids[p] + 1]++;
  for (uint e = 0; e < ne; e++) eoff[e + 1] += eoff[e];
  for (uint e = 0; e < ne; e++) elist[n + e] = eoff[e];  // fill cursors after the list
  for (uint p = 0; p < n; p++) elist[elist[n + ids[p]]++] = p;
}

// gate||up + SwiGLU, sub-group (expert e, row r): the rows are read once and applied to the expert's pairs.
// hh[pair * I + r]; x row of a pair = x + (pair / k) * ldx.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_g(__global const uint *W, __global const uchar *S, __global const uint *eoff,
                            __global const uint *elist, uint k, __global const ushort *x, uint ldx, __global ushort *hh,
                            uint I, uint K, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint e = sgid / I, r = sgid % I;
  if (e >= ne) return;
  const uint c0 = eoff[e], c1 = eoff[e + 1];
  if (c0 == c1) return;
  const ulong base = (ulong)e * 2 * I;
  const uint kw = K / 4, lane = get_sub_group_local_id();
  __global const uchar *sg_ = S + (base + r) * (K / 32);
  __global const uchar *su_ = S + (base + I + r) * (K / 32);
  for (uint p0 = c0; p0 < c1; p0 += MB) {
    const uint mb = min((uint)MB, c1 - p0);
    float ag[MB], au[MB];
    for (uint j = 0; j < MB; j++) ag[j] = au[j] = 0.0f;
    for (uint u = 0; u < kw; u += 128) {
      const uint8 wg = intel_sub_group_block_read8(W + (base + r) * kw + u);
      const uint8 wu = intel_sub_group_block_read8(W + (base + I + r) * kw + u);
      const uint b = u + lane;
      for (uint j = 0; j < mb; j++) {
        __global const ushort *xr = x + (ulong)(elist[p0 + j] / k) * ldx;
        float g = ag[j], v = au[j];
#define STEP(J, G, U) { const uint q = b + 16 * (J); const float4 xv = bf4(xr + 4 * q); \
        g = fma(dot(fp8x4(G), xv), e8m0_x256(sg_[q / 8]), g); v = fma(dot(fp8x4(U), xv), e8m0_x256(su_[q / 8]), v); }
        STEP(0, wg.s0, wu.s0) STEP(1, wg.s1, wu.s1) STEP(2, wg.s2, wu.s2) STEP(3, wg.s3, wu.s3)
        STEP(4, wg.s4, wu.s4) STEP(5, wg.s5, wu.s5) STEP(6, wg.s6, wu.s6) STEP(7, wg.s7, wu.s7)
#undef STEP
        ag[j] = g;
        au[j] = v;
      }
    }
    for (uint j = 0; j < mb; j++) {
      const float g = sub_group_reduce_add(ag[j]);
      const float v = sub_group_reduce_add(au[j]);
      if (lane == 0) hh[(ulong)elist[p0 + j] * I + r] = to_bf(rbf(silu_f(rbf(g))) * rbf(v));
    }
  }
}

// down, sub-group (expert e, rows r0 .. r0 + rps): y[pair * H + r] = bf16(bf16(row . hh[pair]) * wts[pair]).
// I == 512 (one block-read step), as moe_down_h.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_g(__global const uint *W, __global const uchar *S, __global const uint *eoff,
                         __global const uint *elist, __global const ushort *hh, __global const ushort *wts,
                         __global ushort *y, uint H, uint I, uint rps, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = H / rps;
  const uint e = sgid / per, r0 = (sgid % per) * rps;
  if (e >= ne) return;
  const uint c0 = eoff[e], c1 = eoff[e + 1];
  if (c0 == c1) return;
  const uint lane = get_sub_group_local_id();
  for (uint p = c0; p < c1; p++) {
    const uint pair = elist[p];
    float4 hv[8];
    for (int j = 0; j < 8; j++) hv[j] = bf4(hh + (ulong)pair * I + 4 * (16 * j + lane));
    const float we = bf(wts[pair]);
    for (uint rr = 0; rr < rps; rr++) {
      const ulong row = (ulong)e * H + r0 + rr;
      const uint8 w = intel_sub_group_block_read8(W + row * (I / 4));
      __global const uchar *srow = S + row * (I / 32);
      float acc = 0.0f;
#define STEP(J, WJ) { const uint q = 16 * (J) + lane; acc = fma(dot(fp8x4(WJ), hv[J]), e8m0_x256(srow[q / 8]), acc); }
      STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3) STEP(4, w.s4) STEP(5, w.s5) STEP(6, w.s6) STEP(7, w.s7)
#undef STEP
      acc = sub_group_reduce_add(acc);
      if (lane == 0) y[(ulong)pair * H + r0 + rr] = to_bf(rbf(acc) * we);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------
// M4a: the per-token decode kernels batched over the chunk (one launch, grid x M). Each (token, ...) work item
// does exactly the decode kernel arithmetic; rows are base + t * ld.

__kernel void embed_m(__global const ushort *emb, __global ushort *R, uint ldr, uint H, uint hc, __global const Ctl *ctl,
                      uint M) {
  const uint gi = get_global_id(0);
  if (gi >= H * M) return;
  const uint t = gi / H, i = gi % H;
  const ushort v = emb[(ulong)ctl[t].token * H + i];
  for (uint s = 0; s < hc; s++) R[(ulong)t * ldr + s * H + i] = v;
}

// attn_decode per (token tt, q head h): work-group tt * nh + h; p scratch per (tt, h).
__kernel void attn_decode_m(__global const ushort *q, uint ldq, KVCP Kc, KVCP Vc,
                            __global const uint *sel, uint ldsel, __global float *p_scratch, __global const ushort *gate,
                            uint ldg, __global ushort *out, uint ldo, uint hd, uint nkv, uint group, float scale,
                            __global const Ctl *ctl, uint nh) {
  const uint tt = get_group_id(0) / nh, h = get_group_id(0) % nh;
  q += (ulong)tt * ldq;
  sel += (ulong)tt * ldsel;
  gate += (ulong)tt * ldg;
  out += (ulong)tt * ldo;
  const uint t = get_local_id(0);
  const uint nt = get_local_size(0);
  const uint kvh = h / group;
  const uint n = ctl[tt].nsel;
  __global float *ph = p_scratch + ((ulong)tt * nh + h) * 4096;
  __local float qs[256];
  for (uint d = t; d < hd; d += nt) qs[d] = bf(q[h * hd + d]);
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = attn_scores(qs, Kc, Vc, (group << 16) | (h % group), sel, ph, n, hd, nkv, kvh, scale, t, nt, ph);
  mx = work_group_reduce_max(mx);
  float sum = 0.0f;
  for (uint c = t; c < n; c += nt) {
    const float e = exp(ph[c] - mx);
    ph[c] = e;
    sum += e;
  }
  sum = work_group_reduce_add(sum);
  barrier(CLK_GLOBAL_MEM_FENCE);
  for (uint c = t; c < n; c += nt) ph[c] = rbf(ph[c] / sum);
}

// attn_pv per token tt: work-group (tt * nh + h) * (hd / 64) + column group.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_pv_m(KVCP Vc, __global const uint *sel, uint ldsel, __global const float *p_scratch,
                        __global const ushort *gate, uint ldg, __global ushort *out, uint ldo, uint hd, uint nkv,
                        uint group, __global const Ctl *ctl, uint nh) {
  const uint cg = hd / 64;
  const uint th = get_group_id(0) / cg, d = (get_group_id(0) % cg) * 64 + get_local_id(0);
  const uint tt = th / nh, h = th % nh;
  const float a = rbf(attn_pv_col(p_scratch + (ulong)th * 4096, Vc, sel + (ulong)tt * ldsel, ctl[tt].nsel, hd, nkv, h / group, d));
  out[(ulong)tt * ldo + h * hd + d] = to_bf(a * rbf(sigmoid_f(bf(gate[(ulong)tt * ldg + h * hd + d]))));
}

#ifdef WQ4A
// q.k scores over QK_S work-groups per head (Q4A builds): group s scores cells s * nt + t, step QK_S * nt (as
// attn_decode, V rows of its share read ahead for P.V), its max stored at p_scratch[head * 4096 + 2560 + s];
// attn_softmax then runs attn_decode's softmax loops (256 threads) from the max of the QK_S maxima.
#define QK_S 32
// Per token tt: work-group (tt * nh + h) * QK_S + s; attn_softmax_m: work-group tt * nh + h.
// q.k scores (Q4A builds, KV8, hd 256): work-group per (kv head, range s of QK_S) for its `group` (<= 8) q heads, a
// sub-group per cell (lane l: the 16 dims of block l / 2 half l % 2), so a K row is read once for the q heads;
// sub-group sum, score bf16(bf16(q.k) * scale); each q head's group max at p_scratch[head * 4096 + 2560 + s].
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_qk_part_m(__global const ushort *q, uint ldq, KVCP Kc, KVCP Vc, __global const uint *sel,
                             uint ldsel, __global float *p_scratch, uint hd, uint nkv, uint group, float scale,
                             __global const Ctl *ctl, uint nh) {
  const uint tk = get_group_id(0) / QK_S, s = get_group_id(0) % QK_S;
  const uint tt = tk / nkv, kvh = tk % nkv;
  const uint n = ctl[tt].nsel;
  q += (ulong)tt * ldq;
  sel += (ulong)tt * ldsel;
#define PH(h) (p_scratch + ((ulong)tt * nh + kvh * group + (h)) * 4096)
  const uint l = get_sub_group_local_id(), sg = get_sub_group_id(), nsg = get_num_sub_groups();
  const uint t = get_local_id(0), nt = get_local_size(0);
  __local float qs[8 * 256];
  for (uint i = t; i < group * hd; i += nt) qs[i] = bf(q[kvh * group * hd + i]);
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx[8];
  for (uint h = 0; h < 8; h++) mx[h] = -INFINITY;
  uint vsum = 0;
  const ulong rb = hd / 32 * 34;  // KV8 row: hd / 32 blocks of (fp16 scale, 32 int8)
  for (uint c = s * nsg + sg; c < n; c += QK_S * nsg) {
    const ulong kr = (ulong)sel[c] * nkv + kvh;
    KVCP kb = Kc + kr * rb + (l / 2) * 34;
    const float sc = vload_half(0, (__global const half *)kb);
    const char16 kq = vload16(0, (__global const char *)(kb + 2 + 16 * (l % 2)));
    vsum ^= vload4(0, (__global const uint *)(Vc + kr * rb + 16 * l)).s0;
    const float k[16] = {sc * (float)kq.s0, sc * (float)kq.s1, sc * (float)kq.s2, sc * (float)kq.s3,
                         sc * (float)kq.s4, sc * (float)kq.s5, sc * (float)kq.s6, sc * (float)kq.s7,
                         sc * (float)kq.s8, sc * (float)kq.s9, sc * (float)kq.sa, sc * (float)kq.sb,
                         sc * (float)kq.sc, sc * (float)kq.sd, sc * (float)kq.se, sc * (float)kq.sf};
    for (uint h = 0; h < group; h++) {
      __local const float *qh = qs + h * hd + 16 * l;
      float a = 0.0f;
      __attribute__((opencl_unroll_hint(16))) for (uint j = 0; j < 16; j++) a = fma(qh[j], k[j], a);
      a = sub_group_reduce_add(a);
      const float sv = rbf(rbf(a) * scale);
      if (l == 0) PH(h)[c] = sv;
      mx[h] = fmax(mx[h], sv);
    }
  }
  if (vsum == 0x7fc00123u && n == 0xffffffffu) PH(0)[0] = as_float(vsum);
  for (uint h = 0; h < group; h++) {
    const float m = work_group_reduce_max(mx[h]);
    if (t == 0) PH(h)[2560 + s] = m;
  }
}
#undef PH

__kernel void attn_softmax_m(__global float *p_scratch, __global const Ctl *ctl, uint nh) {
  const uint t = get_local_id(0), nt = get_local_size(0), n = ctl[get_group_id(0) / nh].nsel;
  __global float *ph = p_scratch + (ulong)get_group_id(0) * 4096;
  float mx = ph[2560];
  for (uint s = 1; s < QK_S; s++) mx = fmax(mx, ph[2560 + s]);
  float sum = 0.0f;
  for (uint c = t; c < n; c += nt) {
    const float e = exp(ph[c] - mx);
    ph[c] = e;
    sum += e;
  }
  sum = work_group_reduce_add(sum);
  barrier(CLK_GLOBAL_MEM_FENCE);
  for (uint c = t; c < n; c += nt) ph[c] = rbf(ph[c] / sum);
}

// P.V over 4 cell ranges (Q4A builds): range s of a head's selected cells (multiples of 32 long) per work-group, its
// fp32 partial stored at p_scratch[head * 4096 + 3072 + s * hd + d] (the probabilities use < 2560 of the 4096);
// attn_pv_fin sums the 4 partials in order and applies the gate as attn_pv does.
inline uint pv_range(uint n, uint s, uint *c1) {
  const uint per = ((n + 3) / 4 + 31) / 32 * 32;
  const uint c0 = min(s * per, n);
  *c1 = min(c0 + per, n);
  return c0;
}
// Per token tt: work-group ((tt * nh + h) * (hd / 64) + column group) * 4 + s.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_pv_part_m(KVCP Vc, __global const uint *sel, uint ldsel, __global float *p_scratch, uint hd, uint nkv,
                             uint group, __global const Ctl *ctl, uint nh) {
  const uint cg = hd / 64, g = get_group_id(0);
  const uint s = g % 4, q = g / 4;
  const uint th = q / cg, d = (q % cg) * 64 + get_local_id(0);
  const uint tt = th / nh, h = th % nh;
  uint c1;
  const uint c0 = pv_range(ctl[tt].nsel, s, &c1);
  __global float *ph = p_scratch + (ulong)th * 4096;
  __global const uint *st = sel + (ulong)tt * ldsel;
  ph[3072 + s * hd + d] = attn_pv_col(ph + c0, Vc, st + c0, c1 - c0, hd, nkv, h / group, d);
}

__kernel void attn_pv_fin_m(__global const float *p_scratch, __global const ushort *gate, uint ldg, __global ushort *out,
                            uint ldo, uint hd, uint nh) {
  const uint i = get_global_id(0);
  const uint th = i / hd, d = i % hd;
  const uint tt = th / nh, h = th % nh;
  __global const float *pp = p_scratch + (ulong)th * 4096 + 3072 + d;
  const float a = rbf(((pp[0] + pp[hd]) + pp[2 * hd]) + pp[3 * hd]);
  out[(ulong)tt * ldo + h * hd + d] = to_bf(a * rbf(sigmoid_f(bf(gate[(ulong)tt * ldg + h * hd + d]))));
}
#endif

// gdn_conv_recur_v2 over the M tokens of the chunk in order, one work-group per (value head, column chunk): the
// state rows and the conv windows stay in registers across tokens; the windows are committed at the end to the
// parity buffer the next position reads ((pos_last + 1) & 1), as the per-token kernel leaves them.
// Row tok of gdn_in at g + tok ldg: qkv at 0, b at ob, a at oa.
__kernel void gdn_conv_recur_v2_m(__global const ushort *g, uint ldg, uint ob, uint oa, __global ushort *cstate,
                                  __global const ushort *cw, __global const ushort *A_log, __global const ushort *dt_bias,
                                  __global float *S, __global ushort *o, uint ldo, uint nk, uint nv,
                                  __global const Ctl *ctl, uint M) {
  const uint h = get_group_id(0) / 4, chunk = get_group_id(0) % 4;
  const uint t = get_local_id(0);  // 0..127
  const uint jj = t % 32, rg = t / 32, c0 = chunk * 32;
  const uint kh = h / (nv / nk);
  const uint D = 128;
  const uint C = 2 * nk * D + nv * D;
  __global const ushort *A = cstate + (ulong)(ctl[0].pos & 1u) * 3 * C;
  __global ushort *B = cstate + (ulong)((ctl[M - 1].pos + 1u) & 1u) * 3 * C;
  __local float qn[128], kn[128], vl[32], red[4][32];
  const uint cq = kh * D + t, ck = nk * D + kh * D + t, cvv = 2 * nk * D + h * D + c0 + t;
  // conv windows (bf16 bits): channel q, k (every thread), v (t < 32)
  ushort wq0 = A[cq], wq1 = A[C + cq], wq2 = A[2 * C + cq];
  ushort wk0 = A[ck], wk1 = A[C + ck], wk2 = A[2 * C + ck];
  ushort wv0 = 0, wv1 = 0, wv2 = 0;
  if (t < 32) { wv0 = A[cvv]; wv1 = A[C + cvv]; wv2 = A[2 * C + cvv]; }
  const float cq0 = bf(cw[cq * 4 + 0]), cq1 = bf(cw[cq * 4 + 1]), cq2 = bf(cw[cq * 4 + 2]), cq3 = bf(cw[cq * 4 + 3]);
  const float ck0 = bf(cw[ck * 4 + 0]), ck1 = bf(cw[ck * 4 + 1]), ck2 = bf(cw[ck * 4 + 2]), ck3 = bf(cw[ck * 4 + 3]);
  float cv0 = 0.0f, cv1 = 0.0f, cv2 = 0.0f, cv3 = 0.0f;
  if (t < 32) { cv0 = bf(cw[cvv * 4 + 0]); cv1 = bf(cw[cvv * 4 + 1]); cv2 = bf(cw[cvv * 4 + 2]); cv3 = bf(cw[cvv * 4 + 3]); }
  __global float *Sh = S + (ulong)h * D * D + c0 + jj;
  const uint i0 = rg * 32;
  float s[32];
  for (uint i = 0; i < 32; i++) s[i] = Sh[(i0 + i) * D];
  for (uint tok = 0; tok < M; tok++) {
    __global const ushort *qkv = g + (ulong)tok * ldg;
    const ushort x3 = qkv[cq];
    float acc = cq0 * bf(wq0);
    acc = fma(cq1, bf(wq1), acc);
    acc = fma(cq2, bf(wq2), acc);
    acc = fma(cq3, bf(x3), acc);
    const float q = rbf(silu_f(rbf(acc)));
    wq0 = wq1; wq1 = wq2; wq2 = x3;
    const ushort y3 = qkv[ck];
    float acck = ck0 * bf(wk0);
    acck = fma(ck1, bf(wk1), acck);
    acck = fma(ck2, bf(wk2), acck);
    acck = fma(ck3, bf(y3), acck);
    const float k = rbf(silu_f(rbf(acck)));
    wk0 = wk1; wk1 = wk2; wk2 = y3;
    if (t < 32) {
      const ushort z3 = qkv[cvv];
      float accv = cv0 * bf(wv0);
      accv = fma(cv1, bf(wv1), accv);
      accv = fma(cv2, bf(wv2), accv);
      accv = fma(cv3, bf(z3), accv);
      vl[t] = rbf(silu_f(rbf(accv)));
      wv0 = wv1; wv1 = wv2; wv2 = z3;
    }
    const float qq = work_group_reduce_add(q * q);
    const float kk = work_group_reduce_add(k * k);
    qn[t] = q * rsqrt(qq + 1e-6f) / sqrt(128.0f);
    kn[t] = k * rsqrt(kk + 1e-6f);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float beta = rbf(sigmoid_f(bf(qkv[ob + h])));
    const float av = bf(qkv[oa + h]) + bf(dt_bias[h]);
    const float sp = av > 20.0f ? av : log1p(exp(av));
    const float decay = exp(-exp(bf(A_log[h])) * sp);
    float kv = 0.0f;
    for (uint i = 0; i < 32; i++) {
      s[i] = s[i] * decay;
      kv = fma(s[i], kn[i0 + i], kv);
    }
    red[rg][jj] = kv;
    barrier(CLK_LOCAL_MEM_FENCE);
    kv = ((red[0][jj] + red[1][jj]) + red[2][jj]) + red[3][jj];
    const float delta = (vl[jj] - kv) * beta;
    float out = 0.0f;
    for (uint i = 0; i < 32; i++) {
      s[i] = fma(kn[i0 + i], delta, s[i]);
      out = fma(s[i], qn[i0 + i], out);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    red[rg][jj] = out;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (rg == 0) o[(ulong)tok * ldo + h * D + c0 + jj] = to_bf(((red[0][jj] + red[1][jj]) + red[2][jj]) + red[3][jj]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  for (uint i = 0; i < 32; i++) Sh[(i0 + i) * D] = s[i];
  if (chunk == 0) {
    B[cq] = wq0; B[C + cq] = wq1; B[2 * C + cq] = wq2;
    B[ck] = wk0; B[C + ck] = wk1; B[2 * C + ck] = wk2;
  }
  if (t < 32) { B[cvv] = wv0; B[C + cvv] = wv1; B[2 * C + cvv] = wv2; }
}

// gdn_gated_norm per (token, value head): work-group tt * nv + h.
__kernel void gdn_gated_norm_m(__global const ushort *o, uint ldo, __global const ushort *z, uint ldz,
                               __global const ushort *w, __global ushort *y, uint ldy, float eps, uint nv) {
  const uint tt = get_group_id(0) / nv, h = get_group_id(0) % nv;
  const uint j = get_local_id(0);  // 0..127
  const float x = bf(o[(ulong)tt * ldo + h * 128 + j]);
  const float var = work_group_reduce_add(x * x) / 128.0f;
  const float xn = rbf(x * rsqrt(var + eps));
  const float wx = rbf(bf(w[j]) * xn);
  y[(ulong)tt * ldy + h * 128 + j] = to_bf(wx * sigmoid_f(bf(z[(ulong)tt * ldz + h * 128 + j])));
}

// hc_inject_norm_ws (split-K input) per (token, stream): work-group tt * hc + s.
__kernel void hc_inject_norm_ws_m(__global ushort *R, uint ldr, __global const float *part, uint ldp, uint S,
                                  __global const ushort *inj, uint ldi, __global const ushort *wnext, __global ushort *nout,
                                  uint ldn, uint H, float eps, uint hc) {
  const uint tt = get_group_id(0) / hc, s = get_group_id(0) % hc;
  R += (ulong)tt * ldr;
  part += (ulong)tt * ldp;
  nout += (ulong)tt * ldn;
  const uint t = get_local_id(0), nt = get_local_size(0);
  const float is = bf(inj[(ulong)tt * ldi + s]);
  float vals[8];
  float ss = 0.0f;
  uint j = 0;
  for (uint i = t; i < H; i += nt, j++) {
    const ulong e = (ulong)s * H + i;
    const float ov = rbf(sum_parts(part, S, H, i));
    const float r = rbf(bf(R[e]) + rbf(ov * is));
    R[e] = to_bf(r);
    vals[j] = r;
    ss = fma(r, r, ss);
  }
  if (!wnext) return;
  const float rs = rsqrt(work_group_reduce_add(ss) / (float)H + eps);
  j = 0;
  for (uint i = t; i < H; i += nt, j++) {
    const ulong e = (ulong)s * H + i;
    nout[e] = to_bf(vals[j] * rs * (1.0f + bf(wnext[e])));
  }
}

// hc_inject_norm_moe per (token, stream): work-group tt * hc + s; y rows of k * H, ids rows of k.
__kernel void hc_inject_norm_moe_m(__global ushort *R, uint ldr, __global const ushort *y, uint ldy,
                                   __global const uint *ids, uint ldids, __global const ushort *shared, uint ldsh,
                                   __global const ushort *sg, uint ldsg, uint k, __global const ushort *inj, uint ldi,
                                   __global const ushort *wnext, __global ushort *nout, uint ldn, uint H, float eps,
                                   uint hc) {
  const uint tt = get_group_id(0) / hc, s = get_group_id(0) % hc;
  R += (ulong)tt * ldr;
  y += (ulong)tt * ldy;
  ids += (ulong)tt * ldids;
  shared += (ulong)tt * ldsh;
  nout += (ulong)tt * ldn;
  const uint t = get_local_id(0), nt = get_local_size(0);
  uint order[16];
  for (uint e = 0; e < k; e++) order[e] = e;
  for (uint a = 1; a < k; a++)
    for (uint b = a; b > 0 && ids[order[b - 1]] > ids[order[b]]; b--) {
      const uint tmp = order[b];
      order[b] = order[b - 1];
      order[b - 1] = tmp;
    }
  const float sgv = rbf(sigmoid_f(bf(sg[(ulong)tt * ldsg])));
  const float is = bf(inj[(ulong)tt * ldi + s]);
  float vals[8];
  float ss = 0.0f;
  uint j = 0;
  for (uint i = t; i < H; i += nt, j++) {
    const ulong e = (ulong)s * H + i;
    float acc = 0.0f;
    for (uint q = 0; q < k; q++) acc = rbf(acc + bf(y[order[q] * H + i]));
    const float ov = rbf(acc + rbf(sgv * bf(shared[i])));
    const float r = rbf(bf(R[e]) + rbf(ov * is));
    R[e] = to_bf(r);
    vals[j] = r;
    ss = fma(r, r, ss);
  }
  if (!wnext) return;
  const float rs = rsqrt(work_group_reduce_add(ss) / (float)H + eps);
  j = 0;
  for (uint i = t; i < H; i += nt, j++) {
    const ulong e = (ulong)s * H + i;
    nout[e] = to_bf(vals[j] * rs * (1.0f + bf(wnext[e])));
  }
}

// moe_route_v2 per token: work-group tt of ne threads.
__kernel void moe_route_v2_m(__global const ushort *logits, uint ldl, __global uint *ids, __global ushort *wts, uint k,
                             __global uint *nanf, uint tag) {
  __local uint sel_id[16];
  __local float sel_p[16];
  const uint tt = get_group_id(0);
  logits += (ulong)tt * ldl;
  ids += (ulong)tt * k;
  wts += (ulong)tt * k;
  const uint t = get_local_id(0);
  const float l = bf(logits[t]);
  NAN_NOTE(l, tag | (get_group_id(0) << 8))
  const float mx = work_group_reduce_max(l);
  const float e = exp(l - mx);
  const float sum = work_group_reduce_add(e);
  float p = e / sum;
  for (uint r = 0; r < k; r++) {
    const float best = work_group_reduce_max(p);
    uint who = work_group_reduce_min(p == best ? t : 0xffffffffu);
    // NaN chances (a NaN hidden state): no maximum matches; take the lowest unchosen id so the ids stay < ne (out
    // of range ids sent the expert kernels out of bounds: GPU page faults / never-ending kernels)
    if (who == 0xffffffffu) who = work_group_reduce_min(p != -1.0f ? t : 0xffffffffu);
    if (t == who) {
      sel_id[r] = t;
      sel_p[r] = p;
      p = -1.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (t == 0) {
    float tot = 0.0f;
    for (uint r = 0; r < k; r++) tot += sel_p[r];
    for (uint r = 0; r < k; r++) {
      ids[r] = sel_id[r];
      wts[r] = to_bf(sel_p[r] / tot);
    }
  }
}

// silu_mul per token row: element i of row tt = global id (tt * n + i).
__kernel void silu_mul_m(__global const ushort *g, __global const ushort *u, uint ldgu, __global ushort *y, uint ldy,
                         uint n, uint M) {
  const uint gi = get_global_id(0);
  if (gi >= n * M) return;
  const uint tt = gi / n, i = gi % n;
  y[(ulong)tt * ldy + i] = to_bf(rbf(silu_f(bf(g[(ulong)tt * ldgu + i]))) * bf(u[(ulong)tt * ldgu + i]));
}

// ---------------------------------------------------------------------------------------------------------
// M3: dense GEMMs on DPAS (bf16 x bf16 -> fp32), operands straight from the row-major layouts (no re-layout):
// A = activations X[t][k] by 2D block reads of 32 rows x 16 k, B = weights W[n][k] by transposed 2D block reads
// of 16 rows x 8 k-pairs (the VNNI pair layout DPAS wants). Derived from c0ven 1d3a73c kernels/gemm.cl (MIT,
// avra-m3): same operand roles and tile shape (8 TM tokens x 16 TN rows per sub-group, GSG sub-groups along n).
// bf16 activations into DPAS as in c0ven / arc-server prefill. Not bitwise equal to the decode GEMVs (the DPAS
// accumulation order differs); gated by the golden flip rule.
#ifndef TM
#define TM 8
#endif
#ifndef TN
#define TN 2
#endif
#ifndef GSG
#define GSG 4
#endif
#ifndef PF_DIST
#define PF_DIST 2
#endif
#ifndef DPAS_K32
#define DPAS_K32 0
#endif
#ifndef DPAS_DB
#define DPAS_DB 1
#endif
#ifndef GEMM_T_FASTEST
#define GEMM_T_FASTEST 0
#endif

__attribute__((always_inline)) static inline void dpas_tile(__global const ushort *W, uint N, uint K, uint ldw, __global const ushort *X, uint ldx,
                             uint T, uint n0, uint t0, uint k0, uint k1, float8 acc[TM][TN]) {
  for (uint i = 0; i < TM; i++)
    for (uint j = 0; j < TN; j++) acc[i][j] = (float8)0.0f;
#if DPAS_K32
  // 32 k per step: A by 32-row x 32-column reads (two 16-column blocks, block-major in the destination), B by
  // two transposed reads; A and B are prefetched two steps ahead. (k1 - k0) % 32 == 0.
  for (uint k = k0; k < k1; k += 32) {
    if (k + 32 * PF_DIST < k1) {
      for (uint i = 0; i < TM / 4; i++)
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)X, K * 2, T, ldx * 2, (int2)(k + 32 * PF_DIST, t0 + 32 * i));
      for (uint j = 0; j < TN; j++)
        intel_sub_group_2d_block_prefetch_32b_16r8x1c((__global void *)W, K * 2, N, ldw * 2, (int2)((k + 32 * PF_DIST) / 2, n0 + 16 * j));
    }
    ushort a[TM / 4][64];
    for (uint i = 0; i < TM / 4; i++)
      intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)X, K * 2, T, ldx * 2, (int2)(k, t0 + 32 * i), a[i]);
    uint b0[TN][8], b1[TN][8];
    for (uint j = 0; j < TN; j++) {
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, ldw * 2, (int2)(k / 2, n0 + 16 * j), b0[j]);
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, ldw * 2, (int2)(k / 2 + 8, n0 + 16 * j), b1[j]);
    }
    for (uint i = 0; i < TM; i++)
      for (uint j = 0; j < TN; j++) acc[i][j] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i % 4, a[i / 4])), as_int8(vload8(0, b0[j])), acc[i][j]);
    for (uint i = 0; i < TM; i++)
      for (uint j = 0; j < TN; j++) acc[i][j] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(4 + i % 4, a[i / 4])), as_int8(vload8(0, b1[j])), acc[i][j]);
  }
  return;
#endif
#if DPAS_DB
  // double-buffered, unrolled by two (static register indices): the next k step's A and B are requested before
  // this step's products. (k1 - k0) is a multiple of 32 for every shape here; a 16 tail is handled.
#define LD(BA, BB, KK)   for (uint i = 0; i < TM / 4; i++)     intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)X, K * 2, T, ldx * 2, (int2)((KK), t0 + 32 * i), BA + 32 * i);   for (uint j = 0; j < TN; j++)     intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, ldw * 2, (int2)((KK) / 2, n0 + 16 * j), BB[j]);
#define MM(BA, BB)   for (uint i = 0; i < TM; i++) {     const short8 av = as_short8(vload8(i, BA));     for (uint j = 0; j < TN; j++) acc[i][j] = intel_sub_group_bf16_bf16_matrix_mad_k16(av, as_int8(vload8(0, BB[j])), acc[i][j]);   }
  ushort a0[8 * TM], a1[8 * TM];
  uint b0[TN][8], b1[TN][8];
  LD(a0, b0, k0)
  uint k = k0;
  for (; k + 32 <= k1; k += 32) {
    LD(a1, b1, k + 16)
    MM(a0, b0)
    if (k + 32 < k1) { LD(a0, b0, k + 32) }
    MM(a1, b1)
  }
  if (k < k1) { MM(a0, b0) }
#undef LD
#undef MM
  return;
#endif
  for (uint k = k0; k < k1; k += 16) {
    ushort a[8 * TM];
    for (uint i = 0; i < TM / 4; i++)
      intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)X, K * 2, T, ldx * 2, (int2)(k, t0 + 32 * i), a + 32 * i);
    uint b[TN][8];
    for (uint j = 0; j < TN; j++)
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, ldw * 2, (int2)(k / 2, n0 + 16 * j), b[j]);
    for (uint i = 0; i < TM; i++) {
      const short8 av = as_short8(vload8(i, a));
      for (uint j = 0; j < TN; j++) acc[i][j] = intel_sub_group_bf16_bf16_matrix_mad_k16(av, as_int8(vload8(0, b[j])), acc[i][j]);
    }
  }
}

// Y[t * ldy + n] = bf16(sum_k X[t][k] W[n][k]), t < T, n < N. Groups: ceil(N / (16 TN GSG)) x ceil(T / (8 TM)),
// flattened (n fastest); work-group 16 GSG.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_dpas_bf16(__global const ushort *W, uint N, uint K, __global const ushort *X, uint ldx, uint T,
                             __global ushort *Y, uint ldy) {
  const uint gnn = (N + 16 * TN * GSG - 1) / (16 * TN * GSG);
  const uint gtt = (T + 8 * TM - 1) / (8 * TM);
#if GEMM_T_FASTEST
  // token tiles fastest: a weight tile is fetched from memory once and reused by every token tile (the
  // activations, much smaller, are the re-read operand)
  const uint gt = get_group_id(0) % gtt, gn = get_group_id(0) / gtt;
#else
  const uint gn = get_group_id(0) % gnn, gt = get_group_id(0) / gnn;
#endif
  const uint lane = get_sub_group_local_id();
  const uint n0 = (gn * GSG + get_sub_group_id()) * (16 * TN), t0 = gt * (8 * TM);
  if (n0 >= N || t0 >= T) return;
  float8 acc[TM][TN];
  dpas_tile(W, N, K, K, X, ldx, T, n0, t0, 0, K, acc);
  for (uint i = 0; i < TM; i++)
    for (uint j = 0; j < TN; j++) {
      const uint n = n0 + 16 * j + lane;
      float r[8];
      vstore8(acc[i][j], 0, r);
      for (uint m = 0; m < 8; m++) {
        const uint t = t0 + 8 * i + m;
        if (t < T && n < N) Y[(ulong)t * ldy + n] = to_bf(r[m]);
      }
    }
}

// Split-K partials part[t * ldp + s * N + n] over k in slice s (K / S columns). Groups: S x the gemm_dpas_bf16 grid.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_dpas_sk(__global const ushort *W, uint N, uint K, uint S, __global const ushort *X, uint ldx, uint T,
                           __global float *part, uint ldp) {
  const uint gnn = (N + 16 * TN * GSG - 1) / (16 * TN * GSG);
  const uint gtt = (T + 8 * TM - 1) / (8 * TM);
  const uint g = get_group_id(0);
  const uint s = g / (gnn * gtt), r = g % (gnn * gtt);
#if GEMM_T_FASTEST
  const uint gt = r % gtt, gn = r / gtt;
#else
  const uint gn = r % gnn, gt = r / gnn;
#endif
  const uint lane = get_sub_group_local_id();
  const uint n0 = (gn * GSG + get_sub_group_id()) * (16 * TN), t0 = gt * (8 * TM);
  if (n0 >= N || t0 >= T) return;
  const uint kl = K / S;
  float8 acc[TM][TN];
  dpas_tile(W, N, K, K, X, ldx, T, n0, t0, s * kl, (s + 1) * kl, acc);
  __global float *ps = part + (ulong)s * N;
  const bool blk = ((ldp * 4) % 64) == 0 && ((ulong)ps % 64) == 0;
  for (uint i = 0; i < TM; i++)
    for (uint j = 0; j < TN; j++) {
      const uint n = n0 + 16 * j + lane;
      float rr[8];
      vstore8(acc[i][j], 0, rr);
      if (blk) {
        uint v[8];
        for (uint m = 0; m < 8; m++) v[m] = as_uint(rr[m]);
        if (t0 + 8 * i < T && n0 + 16 * j < N)
          intel_sub_group_2d_block_write_32b_8r16x1c((__global void *)ps, N * 4, T, ldp * 4, (int2)(n0 + 16 * j, t0 + 8 * i), v);
        continue;
      }
      for (uint m = 0; m < 8; m++) {
        const uint t = t0 + 8 * i + m;
        if (t < T && n < N) part[(ulong)t * ldp + (ulong)s * N + n] = rr[m];
      }
    }
}

// ---------------------------------------------------------------------------------------------------------
// M4b: attention prep and the indexer batched over the chunk (decode arithmetic per token).
inline float rope1(__local const float *x, uint d, uint rot, __global const ushort *cs, __global const ushort *sn) {
  const uint half_ = rot / 2;
  const float c = bf(cs[d]), s = bf(sn[d]);
  const float rot_x = d < half_ ? -x[d + half_] : x[d - half_];
  return rbf(rbf(x[d] * c) + rbf(rot_x * s));
}

// attn_q_prep per (token, q head): work-group tt * nh + h.
__kernel void attn_q_prep_m(__global const ushort *qg, uint ldqg, __global const ushort *qnw, __global ushort *qout,
                            uint ldq, __global ushort *gate, uint ldg, __global const ushort *cs, __global const ushort *sn,
                            uint ldcs, uint hd, uint rot, float eps, uint nh) {
  const uint tt = get_group_id(0) / nh, h = get_group_id(0) % nh;
  qg += (ulong)tt * ldqg;
  qout += (ulong)tt * ldq;
  gate += (ulong)tt * ldg;
  cs += (ulong)tt * ldcs;
  sn += (ulong)tt * ldcs;
  const uint d = get_local_id(0);
  __local float xs[256];
  const float x = bf(qg[h * 2 * hd + d]);
  gate[h * hd + d] = qg[h * 2 * hd + hd + d];
  const float ss = work_group_reduce_add(x * x);
  xs[d] = rbf(x * rsqrt(ss / (float)hd + eps) * (1.0f + bf(qnw[d])));
  barrier(CLK_LOCAL_MEM_FENCE);
  qout[h * hd + d] = to_bf(d < rot ? rope1(xs, d, rot, cs, sn) : xs[d]);
}

// attn_kv_prep per (token, kv head): work-group tt * nkv + h; k / v rows at kv + tt ldkv (+ ok, + ov).
__kernel void attn_kv_prep_m(__global const ushort *kv, uint ldkv, uint ok, uint ov, __global const ushort *knw,
                             KVP Kc, KVP Vc, __global const ushort *cs,
                             __global const ushort *sn, uint ldcs, uint hd, uint rot, uint nkv, float eps,
                             __global const Ctl *ctl) {
  const uint tt = get_group_id(0) / nkv, h = get_group_id(0) % nkv;
  __global const ushort *kraw = kv + (ulong)tt * ldkv + ok;
  __global const ushort *vraw = kv + (ulong)tt * ldkv + ov;
  cs += (ulong)tt * ldcs;
  sn += (ulong)tt * ldcs;
  const uint d = get_local_id(0);
  __local float xs[256], ks[256], vs[256];
  const float x = bf(kraw[h * hd + d]);
  const float ss = work_group_reduce_add(x * x);
  xs[d] = rbf(x * rsqrt(ss / (float)hd + eps) * (1.0f + bf(knw[d])));
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong row = (ulong)ctl[tt].pos * nkv + h;
  ks[d] = rbf(d < rot ? rope1(xs, d, rot, cs, sn) : xs[d]);
  vs[d] = bf(vraw[h * hd + d]);
  barrier(CLK_LOCAL_MEM_FENCE);
  kv_put(Kc, row, hd, ks, d);
  kv_put(Vc, row, hd, vs, d);
}

// idx_prep, first half per (token, head): heads < nh -> iq rows; head nh -> the raw key at ikraw[pos].
__kernel void idx_prep_m(__global const ushort *qkb, uint ldqk, uint oqk, __global const ushort *qnw,
                         __global ushort *iq, uint ldiq, __global ushort *ikraw, __global const ushort *cs,
                         __global const ushort *sn, uint ldcs, uint nh, uint rot, float eps, __global const Ctl *ctl) {
  const uint tt = get_group_id(0) / (nh + 1), h = get_group_id(0) % (nh + 1);
  __global const ushort *qk = qkb + (ulong)tt * ldqk + oqk;
  const uint d = get_local_id(0);  // 0..127
  const uint D = 128;
  __local float xs[128];
  if (h < nh) {
    cs += (ulong)tt * ldcs;
    sn += (ulong)tt * ldcs;
    const float x = bf(qk[h * D + d]);
    const float ss = work_group_reduce_add(x * x);
    xs[d] = rbf(x * rsqrt(ss / (float)D + eps) * (1.0f + bf(qnw[d])));
    barrier(CLK_LOCAL_MEM_FENCE);
    iq[(ulong)tt * ldiq + h * D + d] = to_bf(d < rot ? rope1(xs, d, rot, cs, sn) : xs[d]);
    return;
  }
  ikraw[(ulong)IKR(ctl[tt].pos) * D + d] = qk[nh * D + d];
}

// idx_prep, second half per token: when pos closes a block, its compressed key (mean of the block's raw keys,
// norm, RoPE at the block position) into ikc.
__kernel void idx_compress_m(__global const ushort *ikraw, __global ushort *ikc, __global const ushort *knw,
                             __global const ushort *cs_blk, __global const ushort *sn_blk, uint ldcs, uint ratio,
                             uint rot, float eps, __global const Ctl *ctl) {
  const uint tt = get_group_id(0);
  const uint pos = ctl[tt].pos;
  if (pos % ratio != ratio - 1) return;
  cs_blk += (ulong)tt * ldcs;
  sn_blk += (ulong)tt * ldcs;
  const uint d = get_local_id(0);
  const uint D = 128;
  __local float xs[128];
  float m = 0.0f;
  for (uint t = 0; t < ratio; t++) m += bf(ikraw[(ulong)IKR(pos + 1 - ratio + t) * D + d]);
  const float mean = rbf(m / (float)ratio);
  const float ss = work_group_reduce_add(mean * mean);
  xs[d] = rbf(mean * rsqrt(ss / (float)D + eps) * (1.0f + bf(knw[d])));
  barrier(CLK_LOCAL_MEM_FENCE);
  ikc[(ulong)(pos / ratio) * D + d] = to_bf(d < rot ? rope1(xs, d, rot, cs_blk, sn_blk) : xs[d]);
}

// idx_score per token: work-group tt * nbg + g scores blocks 16 g .. 16 g + 15 (< the token's nb).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void idx_score_m(__global const ushort *iq, uint ldiq, __global const ushort *ikc, __global float *score,
                          uint lds, uint nh, uint ratio, __global const Ctl *ctl, uint nbg) {
  const uint tt = get_group_id(0) / nbg;
  const uint b = (get_group_id(0) % nbg) * get_num_sub_groups() + get_sub_group_id();
  const uint nb = (ctl[tt].pos + 1) / ratio;
  if (b >= nb) return;
  iq += (ulong)tt * ldiq;
  const uint lane = get_sub_group_local_id();
  float total = 0.0f;
  for (uint h = 0; h < nh; h++) {
    float acc = 0.0f;
    for (uint d = lane; d < 128; d += SG) acc = fma(bf(iq[h * 128 + d]), bf(ikc[(ulong)b * 128 + d]), acc);
    acc = sub_group_reduce_add(acc);
    total += fmax(acc, 0.0f);
  }
  if (lane == 0) score[(ulong)tt * lds + b] = total / sqrt(128.0f);
}

// idx_score_m on DPAS for prefill chunks: sub-group per (8 tokens, 16 blocks); per indexer head the 8 x 16 dot
// products over the 128 dims are one bf16 DPAS chain (exact products, fp32 sums in DPAS order), relu per head, summed
// over the heads in order, / sqrt(128). Work-group = 16 sub-groups along the blocks (256 blocks). Rows / blocks past
// a token's own block count are not written (as idx_score_m). Verify keeps the scalar kernel (== decode).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void idx_score_dpas_m(__global const ushort *iq, uint ldiq, __global const ushort *ikc, __global float *score,
                               uint lds, uint nh, uint ratio, __global const Ctl *ctl, uint nbg, uint M) {
  const uint t0 = (get_group_id(0) / nbg) * 8;
  const uint b0 = ((get_group_id(0) % nbg) * get_num_sub_groups() + get_sub_group_id()) * 16;
  const uint tl = min(t0 + 7, M - 1);
  const uint nbmax = (ctl[tl].pos + 1) / ratio;  // the tile's last row has the most blocks
  if (b0 >= nbmax) return;
  const uint lane = get_sub_group_local_id();
  const uint b = b0 + lane;
  // a lane past the blocks reads block b0 (a valid row; its score is not written)
  __global const uint *krow = (__global const uint *)(ikc + (ulong)(b < nbmax ? b : b0) * 128);
  float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint h = 0; h < nh; h++) {
    float8 acc = (float8)0.0f;
    for (uint ks = 0; ks < 8; ks++) {
      short8 a;
      for (uint m = 0; m < 8; m++) a[m] = (short)iq[(ulong)min(t0 + m, M - 1) * ldiq + h * 128 + 16 * ks + lane];
      acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a, as_int8(vload8(0, krow + 8 * ks)), acc);
    }
    float r[8];
    vstore8(acc, 0, r);
    for (uint m = 0; m < 8; m++) tot[m] += fmax(r[m], 0.0f);
  }
  for (uint m = 0; m < 8; m++) {
    const uint tt = t0 + m;
    if (tt < M && b < (ctl[tt].pos + 1) / ratio) score[(ulong)tt * lds + b] = tot[m] / sqrt(128.0f);
  }
}

// Selection v2 (same result and order as idx_select): the top kb = budget / ratio complete blocks by score, ties
// to the lower block, listed in that order (score descending, block ascending), expanded to their tokens, then
// the open block's tokens up to pos. Radix select of the kb-th largest key (4 passes of 8-bit histograms over the
// order-preserving uint image of the scores), deterministic compaction (per-thread contiguous ranges + work-group
// scans), then a bitonic sort of the kb chosen (key, block) pairs in SLM. Scores are >= +0 (sums of fmax(., 0)).
#define SEL_MAXK 2048
inline uint score_key(float v) {
  const uint u = as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// idx_select_v2 per token: work-group tt (score / sel rows lds / ldsel apart, control block tt).
__kernel void idx_select_v2_m(__global const float *score, uint lds, __global uint *sel, uint ldsel, uint ratio,
                              uint budget, __global Ctl *ctl) {
  score += (ulong)get_group_id(0) * lds;
  sel += (ulong)get_group_id(0) * ldsel;
  ctl += get_group_id(0);
  __local uint hist[256];
  __local uint sh_prefix, sh_need;
  __local ulong sk[SEL_MAXK];
  const uint t = get_local_id(0);
  const uint nt = get_local_size(0);
  const uint pos = ctl->pos;
  const uint nb = (pos + 1) / ratio;
  const uint kb = budget / ratio;
  uint n = 0;
  if (nb <= kb) {
    for (uint i = t; i < nb * ratio; i += nt) sel[i] = i;
    n = nb * ratio;
  } else {
    uint prefix = 0, mask = 0;
    if (t == 0) sh_need = kb;
    for (int pass = 0; pass < 4; pass++) {
      const uint shift = 24 - 8 * pass;
      for (uint b = t; b < 256; b += nt) hist[b] = 0;
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint i = t; i < nb; i += nt) {
        const uint k = score_key(score[i]);
        if ((k & mask) == prefix) atomic_inc(&hist[(k >> shift) & 255u]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (t == 0) {
        uint need = sh_need, acc = 0;
        int b = 255;
        for (; b > 0; b--) {
          if (acc + hist[b] >= need) break;
          acc += hist[b];
        }
        sh_need = need - acc;
        sh_prefix = prefix | ((uint)b << shift);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      prefix = sh_prefix;
      mask |= 0xffu << shift;
    }
    const uint T = prefix, need_eq = sh_need;  // take every key > T and the need_eq lowest blocks with key == T
    const uint chunk = (nb + nt - 1) / nt, i0 = t * chunk, i1 = min(nb, i0 + chunk);
    uint cgt = 0, ceq = 0;
    for (uint i = i0; i < i1; i++) {
      const uint k = score_key(score[i]);
      cgt += k > T;
      ceq += k == T;
    }
    const uint ogt = work_group_scan_exclusive_add(cgt);
    const uint oeq = work_group_scan_exclusive_add(ceq);
    const uint ngt = work_group_reduce_add(cgt);
    uint wgt = ogt, weq = oeq;
    for (uint i = i0; i < i1; i++) {
      const uint k = score_key(score[i]);
      const ulong c = ((ulong)k << 32) | (ulong)(0xffffffffu - i);
      if (k > T) sk[wgt++] = c;
      else if (k == T) {
        if (weq < need_eq) sk[ngt + weq] = c;
        weq++;
      }
    }
    uint np2 = 1;
    while (np2 < kb) np2 <<= 1;
    for (uint i = kb + t; i < np2; i += nt) sk[i] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    // bitonic sort, descending
    for (uint size = 2; size <= np2; size <<= 1)
      for (uint stride = size >> 1; stride > 0; stride >>= 1) {
        for (uint i = t; i < np2; i += nt) {
          const uint j = i ^ stride;
          if (j > i) {
            const ulong a = sk[i], b = sk[j];
            const bool desc = (i & size) == 0;
            if ((a < b) == desc) { sk[i] = b; sk[j] = a; }
          }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
      }
    for (uint e = t; e < kb * ratio; e += nt) {
      const uint r = e / ratio, q = e % ratio;
      const uint blk = 0xffffffffu - (uint)(sk[r] & 0xffffffffu);
      sel[e] = blk * ratio + q;
    }
    n = kb * ratio;
  }
  barrier(CLK_GLOBAL_MEM_FENCE);
  // Open-block tail: positions nb*ratio .. pos.
  for (uint p = nb * ratio + t; p <= pos; p += nt) sel[n + p - nb * ratio] = p;
  if (t == 0) ctl->nsel = n + pos + 1 - nb * ratio;
}

// ---------------------------------------------------------------------------------------------------------
// HC up/mix for the chunk in three steps so the up projection runs on DPAS: (1) t and the inject gates from
// the down||inject split-K partials (hc_up_mix_sk's prologue expressions), (2) U = W_up t by gemm_dpas_bf16
// (bf16 out = rbf(acc)), (3) mixed = mean_s(bf16(sigmoid(U_s)) * n_s) (its epilogue expressions).
__kernel void hc_down_act_m(__global const float *part, uint S, uint ldp, uint NS, __global ushort *t, uint ldt,
                            __global ushort *inj, uint ldi, uint lr, uint ninj, uint hc, uint M) {
  const uint gi = get_global_id(0), w = lr + ninj;
  if (gi >= w * M) return;
  const uint tt = gi / w, i = gi % w;
  const float v = rbf(sum_parts(part + (ulong)tt * ldp, S, NS, i));
  if (i < lr) t[(ulong)tt * ldt + i] = to_bf(silu_f(rbf(v / hc)));
  else inj[(ulong)tt * ldi + (i - lr)] = to_bf(2.0f * rbf(sigmoid_f(rbf(v / (float)hc))));
}

__kernel void hc_mix_m(__global const ushort *U, uint ldu, __global const ushort *n, uint ldn, __global ushort *mixed,
                       uint ldm, uint H, uint hc, uint M) {
  const uint gi = get_global_id(0);
  if (gi >= H * M) return;
  const uint tt = gi / H, i = gi % H;
  float acc = 0.0f;
  for (uint s = 0; s < hc; s++)
    acc += rbf(rbf(sigmoid_f(bf(U[(ulong)tt * ldu + s * H + i]))) * bf(n[(ulong)tt * ldn + s * H + i]));
  mixed[(ulong)tt * ldm + i] = to_bf(acc / (float)hc);
}

// ---------------------------------------------------------------------------------------------------------
// M3: routed experts on DPAS (bf16). Pairs sorted by expert (moe_group) are cut into tiles of up to 64 pairs of
// one expert; their activation rows are copied into contiguous rows (c0ven scatters rather than gathers) and read
// as the A operand by 2D block reads. Each lane owns one weight row and decodes it 32 values at a time into the B
// operand: E4M3 -> fp16 x 2^-8 by shifts (exact), times the E8M0 scale x 2^8 in fp32 (exact), bf16 (exact: at most
// 4 significant bits). c0ven qgemm.cl / arc-server pf_moe ideas (per-lane decode into B registers).
#define MOE_MT 8  // dpas tiles of 8 pairs: 64 pairs per tile

// Tiles of up to 64 pairs per expert: tiles[i] = (expert, first sorted pair, count). One thread.
__kernel void moe_tiles(__global const uint *eoff, uint ne, __global uint4 *tiles, __global uint *ntiles) {
  if (get_global_id(0) != 0) return;
  uint n = 0;
  for (uint e = 0; e < ne; e++)
    for (uint s = eoff[e]; s < eoff[e + 1]; s += 8 * MOE_MT) tiles[n++] = (uint4)(e, s, min(8u * MOE_MT, eoff[e + 1] - s), 0);
  *ntiles = n;
}

// Xs[i] = x[elist[i] / k] for the n sorted pairs (rows of K, ldx / K elements).
__kernel void moe_scatter_m(__global const ushort *x, uint ldx, __global const uint *elist, uint k, __global ushort *Xs,
                            uint K, uint n) {
  const uint gi = get_global_id(0);
  if (gi >= n * K) return;
  const uint i = gi / K, c = gi % K;
  Xs[(ulong)i * K + c] = x[(ulong)(elist[i] / k) * ldx + c];
}

// 32 values of a weight row (32 E4M3 bytes as 8 uints, E8M0 scale s) as the two DPAS B operands (k 0-15, 16-31).
__attribute__((always_inline)) inline void fp8_unit_b(uint8 w, uchar s, int8 *b0, int8 *b1) {
  const float sc = e8m0_x256(s);
  uint p[16];
  const uint wv[8] = {w.s0, w.s1, w.s2, w.s3, w.s4, w.s5, w.s6, w.s7};
  for (uint j = 0; j < 8; j++) {
    const float4 f = fp8x4(wv[j]) * sc;
    p[2 * j] = (as_uint(f.x) >> 16) | (as_uint(f.y) & 0xffff0000u);
    p[2 * j + 1] = (as_uint(f.z) >> 16) | (as_uint(f.w) & 0xffff0000u);
  }
  *b0 = as_int8((uint8)(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]));
  *b1 = as_int8((uint8)(p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]));
}

// A operands of one 32-wide unit: rows y0 .. y0 + 63 of Xs (zeros past `height`), k halves h = 0, 1.
__attribute__((always_inline)) inline void moe_load_a(__global const ushort *Xs, uint K, uint height, uint x0, uint y0, ushort a[2][8 * MOE_MT]) {
  for (uint h = 0; h < 2; h++)
    for (uint q = 0; q < MOE_MT / 4; q++)
      intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)Xs, K * 2, height, K * 2, (int2)(x0 + 16 * h, y0 + 32 * q), a[h] + 32 * q);
}

// gate||up + SwiGLU: work-group (tile, 64 rows): hs[sorted pair][r] = bf16(bf16(silu(bf16(g))) * bf16(u)).
// Groups (I / 64) x max tiles (flattened, row group fastest), 64 work-items.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_dpas(__global const uint *W, __global const uchar *S, __global const uint4 *tiles,
                               __global const uint *ntiles, __global const ushort *Xs, __global ushort *hs, uint I, uint K) {
  const uint rgs = I / 64;
  const uint ti = get_group_id(0) / rgs, rg = get_group_id(0) % rgs;
  if (ti >= *ntiles) return;
  const uint4 tl = tiles[ti];
  const uint lane = get_sub_group_local_id();
  const uint r = rg * 64 + get_sub_group_id() * 16 + lane;
  const ulong rowg = (ulong)tl.x * 2 * I + r, rowu = rowg + I;
  const uint kw = K / 4;
  float8 ag[MOE_MT], au[MOE_MT];
  for (uint i = 0; i < MOE_MT; i++) ag[i] = au[i] = (float8)0.0f;
  for (uint u = 0; u < K / 32; u++) {
    ushort a[2][8 * MOE_MT];
    moe_load_a(Xs, K, tl.y + tl.z, 32 * u, tl.y, a);
    int8 b0, b1;
    fp8_unit_b(vload8(0, W + rowg * kw + 8 * u), S[rowg * (K / 32) + u], &b0, &b1);
    for (uint i = 0; i < MOE_MT; i++) ag[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, a[0])), b0, ag[i]);
    for (uint i = 0; i < MOE_MT; i++) ag[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, a[1])), b1, ag[i]);
    fp8_unit_b(vload8(0, W + rowu * kw + 8 * u), S[rowu * (K / 32) + u], &b0, &b1);
    for (uint i = 0; i < MOE_MT; i++) au[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, a[0])), b0, au[i]);
    for (uint i = 0; i < MOE_MT; i++) au[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, a[1])), b1, au[i]);
  }
  for (uint i = 0; i < MOE_MT; i++) {
    float g[8], v[8];
    vstore8(ag[i], 0, g);
    vstore8(au[i], 0, v);
    for (uint m = 0; m < 8; m++)
      if (8 * i + m < tl.z) hs[(ulong)(tl.y + 8 * i + m) * I + r] = to_bf(rbf(silu_f(rbf(g[m]))) * rbf(v[m]));
  }
}

// down: work-group (tile, 64 output rows): y[pair * H + r] = bf16(bf16(row . hs[sorted]) * wts[pair]).
// Groups (H / 64) x max tiles, 64 work-items.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_dpas(__global const uint *W, __global const uchar *S, __global const uint4 *tiles,
                            __global const uint *ntiles, __global const uint *elist, __global const ushort *hs,
                            __global const ushort *wts, __global ushort *y, uint H, uint I) {
  const uint rgs = H / 64;
  const uint ti = get_group_id(0) / rgs, rg = get_group_id(0) % rgs;
  if (ti >= *ntiles) return;
  const uint4 tl = tiles[ti];
  const uint lane = get_sub_group_local_id();
  const uint r = rg * 64 + get_sub_group_id() * 16 + lane;
  const ulong row = (ulong)tl.x * H + r;
  const uint kw = I / 4;
  float8 acc[MOE_MT];
  for (uint i = 0; i < MOE_MT; i++) acc[i] = (float8)0.0f;
  for (uint u = 0; u < I / 32; u++) {
    ushort a[2][8 * MOE_MT];
    moe_load_a(hs, I, tl.y + tl.z, 32 * u, tl.y, a);
    int8 b0, b1;
    fp8_unit_b(vload8(0, W + row * kw + 8 * u), S[row * (I / 32) + u], &b0, &b1);
    for (uint i = 0; i < MOE_MT; i++) acc[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, a[0])), b0, acc[i]);
    for (uint i = 0; i < MOE_MT; i++) acc[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, a[1])), b1, acc[i]);
  }
  for (uint i = 0; i < MOE_MT; i++) {
    float v[8];
    vstore8(acc[i], 0, v);
    for (uint m = 0; m < 8; m++)
      if (8 * i + m < tl.z) {
        const uint pair = elist[tl.y + 8 * i + m];
        y[(ulong)pair * H + r] = to_bf(rbf(v[m]) * bf(wts[pair]));
      }
  }
}

// ---------------------------------------------------------------------------------------------------------
// M4c: the PLE layer batched over the chunk (per-token arithmetic of the decode kernels; the projections are
// GEMMs). The causal conv reads normed rows of earlier chunk tokens or, before the chunk, the history ring.

__kernel void ple_gather_m(__global const uchar *table, __global const uchar *scales, __global const ulong *rows,
                           uint ldr, __global ushort *emb, uint lde, uint width, uint M) {
  const uint gi = get_global_id(0), per = 16 * width;
  if (gi >= per * M) return;
  const uint tt = gi / per, i = gi % per;
  const uint h = i / width, d = i % width;
  const ulong r = rows[(ulong)tt * ldr + h];
  emb[(ulong)tt * lde + i] = to_bf(e4m3(table[r * width + d]) * e8m0(scales[r * (width / 32) + d / 32]));
}

// rmsnorm per (token, group): work-group tt * gpr + g; weight per element of the token's tensor unless shared.
__kernel void rmsnorm_m(__global const ushort *x, uint ldx, __global const ushort *w, __global ushort *y, uint ldy,
                        uint group, uint gpr, float eps, uint w_shared) {
  const uint tt = get_group_id(0) / gpr, g = get_group_id(0) % gpr;
  const uint t = get_local_id(0);
  const ulong base = (ulong)g * group;
  x += (ulong)tt * ldx;
  y += (ulong)tt * ldy;
  float ss = 0.0f;
  for (uint i = t; i < group; i += get_local_size(0)) {
    const float v = bf(x[base + i]);
    ss = fma(v, v, ss);
  }
  ss = work_group_reduce_add(ss);
  const float r = rsqrt(ss / (float)group + eps);
  for (uint i = t; i < group; i += get_local_size(0)) {
    const float wv = 1.0f + bf(w[w_shared ? i : base + i]);
    y[base + i] = to_bf(bf(x[base + i]) * r * wv);
  }
}

// ple_gate per (token, stream): work-group tt * hc + s.
__kernel void ple_gate_m(__global const ushort *kn, uint ldk, __global const ushort *qn, uint ldq,
                         __global const ushort *value, uint ldv, __global ushort *gated, uint ldg, uint H, uint hc) {
  const uint tt = get_group_id(0) / hc, s = get_group_id(0) % hc;
  kn += (ulong)tt * ldk;
  qn += (ulong)tt * ldq;
  value += (ulong)tt * ldv;
  gated += (ulong)tt * ldg;
  const uint t = get_local_id(0);
  float acc = 0.0f;
  for (uint i = t; i < H; i += get_local_size(0)) acc += rbf(bf(kn[s * H + i]) * bf(qn[s * H + i]));
  acc = work_group_reduce_add(acc);
  float g = rbf(rbf(acc) / sqrt((float)H));
  const float mag = rbf(sqrt(rbf(fmax(fabs(g), 1e-6f))));
  g = rbf(mag * (g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f)));
  const float sg = rbf(sigmoid_f(g));
  for (uint i = t; i < H; i += get_local_size(0)) gated[s * H + i] = to_bf(sg * bf(value[i]));
}

// ple_conv for every chunk token in parallel: tap q = tt - 9 + 3a from the chunk (q >= 0) or the ring
// (hist[q + 9], hist[8] = the token before the chunk). The ring is advanced afterwards by ple_hist_m.
__kernel void ple_conv_m(__global const ushort *normed, uint ldn, __global const ushort *gated, uint ldg,
                         __global const ushort *hist, __global const ushort *w, __global ushort *R, uint ldr, uint C,
                         uint M) {
  const uint gi = get_global_id(0);
  if (gi >= C * M) return;
  const uint tt = gi / C, c = gi % C;
  float x[3];
  for (int a = 0; a < 3; a++) {
    const int q = (int)tt - 9 + 3 * a;
    x[a] = q >= 0 ? bf(normed[(ulong)q * ldn + c]) : bf(hist[(ulong)(q + 9) * C + c]);
  }
  const float x0 = bf(normed[(ulong)tt * ldn + c]);
  float acc = bf(w[c * 4 + 0]) * x[0];
  acc = fma(bf(w[c * 4 + 1]), x[1], acc);
  acc = fma(bf(w[c * 4 + 2]), x[2], acc);
  acc = fma(bf(w[c * 4 + 3]), x0, acc);
  const float conv = rbf(silu_f(rbf(acc)));
  const float out = rbf(bf(gated[(ulong)tt * ldg + c]) + conv);
  R[(ulong)tt * ldr + c] = to_bf(bf(R[(ulong)tt * ldr + c]) + out);
}

// Ring after the chunk: hist[j] = token (M - 9 + j): the chunk's normed row, or the old ring shifted by M.
__kernel void ple_hist_m(__global const ushort *normed, uint ldn, __global ushort *hist, uint C, uint M) {
  const uint c = get_global_id(0);
  if (c >= C) return;
  for (uint j = 0; j < 9; j++) {
    const int q = (int)M - 9 + (int)j;
    hist[(ulong)j * C + c] = q >= 0 ? normed[(ulong)q * ldn + c] : hist[(ulong)(j + M) * C + c];
  }
}

// ---------------------------------------------------------------------------------------------------------
// Prefill attention on DPAS: one sub-group per (token, kv head); its GQA group of 8 q heads is the DPAS M. Same
// per-element rounding as attn_decode (scores bf16(bf16(q.k) * scale), p = bf16(exp(s - max) / sum), output
// bf16(bf16(P.V) * bf16(sigmoid(gate)))); only the dot-product / sum orders differ. Pass 1: S = Q K^T with each lane
// reading one cell's K row (any selection order); pass 2: P (exact bf16) times V with each lane one dimension.
// Requires group == 8, hd % 16 == 0, hd <= 256.
// KV8: K and V from the Q8_0 cells as fp16 (d q rounded to fp16) with Q and P in fp16 and fp16 DPAS, as c0ven's
// prompt attention on its 8-bit KV (c0ven kernels/models/qwen4exp/prompt.cl: the cells are dequantised with
// convert_half(d * q) for its fp16 XMX attention).
#if KV8
inline uint kv8_h2(KVCP row, uint d0) {  // dims d0, d0 + 1 of a Q8_0 row as two fp16 (low = d0)
  KVCP b = row + (d0 / 32) * 34;
  const float sc = vload_half(0, (__global const half *)b);
  __global const char *qv = (__global const char *)(b + 2) + d0 % 32;
  return (uint)as_ushort(convert_half(sc * (float)qv[0])) | ((uint)as_ushort(convert_half(sc * (float)qv[1])) << 16);
}
inline ushort kv8_h1(KVCP row, uint d) {
  KVCP b = row + (d / 32) * 34;
  return as_ushort(convert_half(vload_half(0, (__global const half *)b) * (float)((__global const char *)(b + 2))[d % 32]));
}
#define DPAS_KV(a, b, acc) intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc)
#define KV_A(x) as_short(convert_half(x))
#else
#define DPAS_KV(a, b, acc) intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc)
#define KV_A(x) (short)to_bf(x)
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_prefill_dpas(__global const ushort *q, uint ldq, KVCP Kc, KVCP Vc,
                                __global const uint *sel, uint ldsel, __global float *p_scratch, __global const ushort *gate,
                                uint ldg, __global ushort *out, uint ldo, uint hd, uint nkv, float scale,
                                __global const Ctl *ctl, uint nh) {
  const uint tt = get_group_id(0) / nkv, g = get_group_id(0) % nkv;
  const uint lane = get_sub_group_local_id();
  const uint h0 = g * 8;
  q += (ulong)tt * ldq;
  sel += (ulong)tt * ldsel;
  gate += (ulong)tt * ldg;
  out += (ulong)tt * ldo;
  const uint n = ctl[tt].nsel;
  __global float *ph = p_scratch + ((ulong)tt * nh + h0) * 4096;  // head m at ph + m * 4096
  // hd == 256 (checked by the host): constant trip counts so the P.V accumulators stay in registers (a runtime
  // count indexed acc[] in private memory, the only kernel that needed the driver's private surface)
  const uint nd = 16;
  // pass 1: scores and their maxima
  float mx[8];
  for (uint m = 0; m < 8; m++) mx[m] = -INFINITY;
  for (uint c0 = 0; c0 < n; c0 += 16) {
    const uint cell = c0 + lane;
    const bool valid = cell < n;
#if KV8
    KVCP krow = Kc + ((ulong)sel[valid ? cell : c0] * nkv + g) * (hd / 32 * 34);
#else
    __global const uint *krow = (__global const uint *)(Kc + ((ulong)sel[valid ? cell : c0] * nkv + g) * hd);
#endif
    float8 acc = (float8)0.0f;
    for (uint ds = 0; ds < nd; ds++) {
      short8 a;
#if KV8
      for (uint m = 0; m < 8; m++) a[m] = KV_A(bf(q[(h0 + m) * hd + 16 * ds + lane]));
      int8 b;
      for (uint j = 0; j < 8; j++) b[j] = (int)kv8_h2(krow, 16 * ds + 2 * j);
#else
      for (uint m = 0; m < 8; m++) a[m] = (short)q[(h0 + m) * hd + 16 * ds + lane];
      const int8 b = as_int8(vload8(0, krow + 8 * ds));
#endif
      acc = DPAS_KV(a, b, acc);
    }
    float r[8];
    vstore8(acc, 0, r);
    for (uint m = 0; m < 8; m++) {
      const float s = rbf(rbf(r[m]) * scale);
      if (valid) {
        ph[m * 4096 + cell] = s;
        mx[m] = fmax(mx[m], s);
      }
    }
  }
  float sum[8];
  for (uint m = 0; m < 8; m++) {
    mx[m] = sub_group_reduce_max(mx[m]);
    float a = 0.0f;
    for (uint c = lane; c < n; c += 16) a += exp(ph[m * 4096 + c] - mx[m]);
    sum[m] = sub_group_reduce_add(a);
  }
  // pass 2: P V
  float8 acc[16];
  __attribute__((opencl_unroll_hint(16))) for (uint dt = 0; dt < 16; dt++) acc[dt] = (float8)0.0f;
  for (uint c0 = 0; c0 < n; c0 += 16) {
    const uint cell = c0 + lane;
    const bool valid = cell < n;
    short8 a;
    for (uint m = 0; m < 8; m++) a[m] = valid ? KV_A(rbf(exp(ph[m * 4096 + cell] - mx[m]) / sum[m])) : (short)0;
    uint rows[16];
    for (uint j = 0; j < 16; j++) rows[j] = sel[min(c0 + j, n - 1)];
    __attribute__((opencl_unroll_hint(16))) for (uint dt = 0; dt < 16; dt++) {
      const uint d = 16 * dt + lane;
      int8 b;
      for (uint j = 0; j < 8; j++) {
#if KV8
        const uint v0 = kv8_h1(Vc + ((ulong)rows[2 * j] * nkv + g) * (hd / 32 * 34), d);
        const uint v1 = kv8_h1(Vc + ((ulong)rows[2 * j + 1] * nkv + g) * (hd / 32 * 34), d);
#else
        const uint v0 = Vc[((ulong)rows[2 * j] * nkv + g) * hd + d];
        const uint v1 = Vc[((ulong)rows[2 * j + 1] * nkv + g) * hd + d];
#endif
        b[j] = (int)(v0 | (v1 << 16));
      }
      acc[dt] = DPAS_KV(a, b, acc[dt]);
    }
  }
  __attribute__((opencl_unroll_hint(16))) for (uint dt = 0; dt < 16; dt++) {
    const uint d = 16 * dt + lane;
    float r[8];
    vstore8(acc[dt], 0, r);
    for (uint m = 0; m < 8; m++) {
      const uint h = h0 + m;
      out[h * hd + d] = to_bf(rbf(r[m]) * rbf(sigmoid_f(bf(gate[h * hd + d]))));
    }
  }
}

// ---------------------------------------------------------------------------------------------------------
// GDN v3 for prefill: the token-parallel parts (conv + SiLU, q/k l2 norms, beta, decay) for every chunk token at
// once, then a scan that only carries the state. Same expressions and reduction shapes as gdn_conv_recur_v2
// (bitwise equal). Conv window of token tt: inputs x(tt - 3 .. tt) from the chunk's qkv rows or, before the chunk,
// from the conv state the chunk starts from (parity pos0 & 1).
inline ushort conv_x(__global const ushort *g, uint ldg, __global const ushort *A, uint C, int q, uint c) {
  return q >= 0 ? g[(ulong)q * ldg + c] : A[(ulong)(q + 3) * C + c];
}

// Work-group (tt, key head kh) for kh < nk: qn / kn rows (fp32, 128); work-group (tt, nk + h): v (fp32, 128),
// beta, decay. 128 work-items.
__kernel void gdn_prep_m(__global const ushort *g, uint ldg, uint ob, uint oa, __global const ushort *cstate,
                         __global const ushort *cw, __global const ushort *A_log, __global const ushort *dt_bias,
                         __global float *qn, __global float *kn, __global float *vv, __global float *bd, uint nk, uint nv,
                         __global const Ctl *ctl) {
  const uint per = nk + nv;
  const uint tt = get_group_id(0) / per, w = get_group_id(0) % per;
  const uint t = get_local_id(0);
  const uint D = 128, C = 2 * nk * D + nv * D;
  __global const ushort *A = cstate + (ulong)(ctl[0].pos & 1u) * 3 * C;
  if (w < nk) {
    const uint kh = w;
    float cvv[2];
    for (int u = 0; u < 2; u++) {
      const uint c = u == 0 ? kh * D + t : nk * D + kh * D + t;
      float acc = bf(cw[c * 4 + 0]) * bf(conv_x(g, ldg, A, C, (int)tt - 3, c));
      acc = fma(bf(cw[c * 4 + 1]), bf(conv_x(g, ldg, A, C, (int)tt - 2, c)), acc);
      acc = fma(bf(cw[c * 4 + 2]), bf(conv_x(g, ldg, A, C, (int)tt - 1, c)), acc);
      acc = fma(bf(cw[c * 4 + 3]), bf(g[(ulong)tt * ldg + c]), acc);
      cvv[u] = rbf(silu_f(rbf(acc)));
    }
    const float q = cvv[0], k = cvv[1];
    const float qq = work_group_reduce_add(q * q);
    const float kk = work_group_reduce_add(k * k);
    qn[((ulong)tt * nk + kh) * D + t] = q * rsqrt(qq + 1e-6f) / sqrt(128.0f);
    kn[((ulong)tt * nk + kh) * D + t] = k * rsqrt(kk + 1e-6f);
    return;
  }
  const uint h = w - nk;
  const uint c = 2 * nk * D + h * D + t;
  float acc = bf(cw[c * 4 + 0]) * bf(conv_x(g, ldg, A, C, (int)tt - 3, c));
  acc = fma(bf(cw[c * 4 + 1]), bf(conv_x(g, ldg, A, C, (int)tt - 2, c)), acc);
  acc = fma(bf(cw[c * 4 + 2]), bf(conv_x(g, ldg, A, C, (int)tt - 1, c)), acc);
  acc = fma(bf(cw[c * 4 + 3]), bf(g[(ulong)tt * ldg + c]), acc);
  vv[((ulong)tt * nv + h) * D + t] = rbf(silu_f(rbf(acc)));
  if (t == 0) {
    __global const ushort *row = g + (ulong)tt * ldg;
    const float beta = rbf(sigmoid_f(bf(row[ob + h])));
    const float av = bf(row[oa + h]) + bf(dt_bias[h]);
    const float sp = av > 20.0f ? av : log1p(exp(av));
    bd[((ulong)tt * nv + h) * 2 + 0] = beta;
    bd[((ulong)tt * nv + h) * 2 + 1] = exp(-exp(bf(A_log[h])) * sp);
  }
}

// The state scan: work-group (value head h, 32-column chunk) of 128 (4 row groups x 32 columns), rows in
// registers, two barriers per token (double-buffered partials).
__kernel void gdn_scan_m(__global const float *qn, __global const float *kn, __global const float *vv,
                         __global const float *bd, __global float *S, __global ushort *o, uint ldo, uint nk, uint nv,
                         uint M) {
  const uint h = get_group_id(0) / 4, chunk = get_group_id(0) % 4;
  const uint t = get_local_id(0);
  const uint jj = t % 32, rg = t / 32, c0 = chunk * 32;
  const uint kh = h / (nv / nk);
  const uint D = 128;
  __local float red[2][2][4][32];
  __global float *Sh = S + (ulong)h * D * D + c0 + jj;
  const uint i0 = rg * 32;
  float s[32];
  for (uint i = 0; i < 32; i++) s[i] = Sh[(i0 + i) * D];
  for (uint tok = 0; tok < M; tok++) {
    const uint pb = tok & 1;
    __global const float *knr = kn + ((ulong)tok * nk + kh) * D + i0;
    __global const float *qnr = qn + ((ulong)tok * nk + kh) * D + i0;
    const float beta = bd[((ulong)tok * nv + h) * 2 + 0];
    const float decay = bd[((ulong)tok * nv + h) * 2 + 1];
    float kv = 0.0f;
    for (uint i = 0; i < 32; i++) {
      s[i] = s[i] * decay;
      kv = fma(s[i], knr[i], kv);
    }
    red[pb][0][rg][jj] = kv;
    barrier(CLK_LOCAL_MEM_FENCE);
    kv = ((red[pb][0][0][jj] + red[pb][0][1][jj]) + red[pb][0][2][jj]) + red[pb][0][3][jj];
    const float delta = (vv[((ulong)tok * nv + h) * D + c0 + jj] - kv) * beta;
    float out = 0.0f;
    for (uint i = 0; i < 32; i++) {
      s[i] = fma(knr[i], delta, s[i]);
      out = fma(s[i], qnr[i], out);
    }
    red[pb][1][rg][jj] = out;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (rg == 0)
      o[(ulong)tok * ldo + h * D + c0 + jj] = to_bf(((red[pb][1][0][jj] + red[pb][1][1][jj]) + red[pb][1][2][jj]) + red[pb][1][3][jj]);
  }
  for (uint i = 0; i < 32; i++) Sh[(i0 + i) * D] = s[i];
}

// gdn_scan_m plus the state after each row r < nsnap into snap[r] (verify with Q4_GDN_DEFER=0); its own kernel, as
// the per-row snapshot branch doubled gdn_scan_m's time in prefill.
__kernel void gdn_scan_snap_m(__global const float *qn, __global const float *kn, __global const float *vv,
                         __global const float *bd, __global float *S, __global ushort *o, uint ldo, uint nk, uint nv,
                              uint M, __global float *snap, uint nsnap) {
  const uint h = get_group_id(0) / 4, chunk = get_group_id(0) % 4;
  const uint t = get_local_id(0);
  const uint jj = t % 32, rg = t / 32, c0 = chunk * 32;
  const uint kh = h / (nv / nk);
  const uint D = 128;
  __local float red[2][2][4][32];
  __global float *Sh = S + (ulong)h * D * D + c0 + jj;
  const uint i0 = rg * 32;
  float s[32];
  for (uint i = 0; i < 32; i++) s[i] = Sh[(i0 + i) * D];
  for (uint tok = 0; tok < M; tok++) {
    const uint pb = tok & 1;
    __global const float *knr = kn + ((ulong)tok * nk + kh) * D + i0;
    __global const float *qnr = qn + ((ulong)tok * nk + kh) * D + i0;
    const float beta = bd[((ulong)tok * nv + h) * 2 + 0];
    const float decay = bd[((ulong)tok * nv + h) * 2 + 1];
    float kv = 0.0f;
    for (uint i = 0; i < 32; i++) {
      s[i] = s[i] * decay;
      kv = fma(s[i], knr[i], kv);
    }
    red[pb][0][rg][jj] = kv;
    barrier(CLK_LOCAL_MEM_FENCE);
    kv = ((red[pb][0][0][jj] + red[pb][0][1][jj]) + red[pb][0][2][jj]) + red[pb][0][3][jj];
    const float delta = (vv[((ulong)tok * nv + h) * D + c0 + jj] - kv) * beta;
    float out = 0.0f;
    for (uint i = 0; i < 32; i++) {
      s[i] = fma(knr[i], delta, s[i]);
      out = fma(s[i], qnr[i], out);
    }
    red[pb][1][rg][jj] = out;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (rg == 0)
      o[(ulong)tok * ldo + h * D + c0 + jj] = to_bf(((red[pb][1][0][jj] + red[pb][1][1][jj]) + red[pb][1][2][jj]) + red[pb][1][3][jj]);
    if (tok < nsnap) {  // state after this row (verify: rollback point)
      __global float *sn = snap + (ulong)tok * nv * D * D + (ulong)h * D * D + c0 + jj;
      for (uint i = 0; i < 32; i++) sn[(i0 + i) * D] = s[i];
    }
  }
  for (uint i = 0; i < 32; i++) Sh[(i0 + i) * D] = s[i];
}

// gdn_scan_m's outputs without any state write (verify with the deferred state: gdn_scan_state_m replays the kept
// rows). Same arithmetic per row (bitwise equal outputs); its own kernel, as a runtime commit flag in gdn_scan_m
// doubled its time.
__kernel void gdn_scan_out_m(__global const float *qn, __global const float *kn, __global const float *vv,
                             __global const float *bd, __global const float *S, __global ushort *o, uint ldo, uint nk,
                             uint nv, uint M) {
  const uint h = get_group_id(0) / 4, chunk = get_group_id(0) % 4;
  const uint t = get_local_id(0);
  const uint jj = t % 32, rg = t / 32, c0 = chunk * 32;
  const uint kh = h / (nv / nk);
  const uint D = 128;
  __local float red[2][2][4][32];
  __global const float *Sh = S + (ulong)h * D * D + c0 + jj;
  const uint i0 = rg * 32;
  float s[32];
  for (uint i = 0; i < 32; i++) s[i] = Sh[(i0 + i) * D];
  for (uint tok = 0; tok < M; tok++) {
    const uint pb = tok & 1;
    __global const float *knr = kn + ((ulong)tok * nk + kh) * D + i0;
    __global const float *qnr = qn + ((ulong)tok * nk + kh) * D + i0;
    const float beta = bd[((ulong)tok * nv + h) * 2 + 0];
    const float decay = bd[((ulong)tok * nv + h) * 2 + 1];
    float kv = 0.0f;
    for (uint i = 0; i < 32; i++) {
      s[i] = s[i] * decay;
      kv = fma(s[i], knr[i], kv);
    }
    red[pb][0][rg][jj] = kv;
    barrier(CLK_LOCAL_MEM_FENCE);
    kv = ((red[pb][0][0][jj] + red[pb][0][1][jj]) + red[pb][0][2][jj]) + red[pb][0][3][jj];
    const float delta = (vv[((ulong)tok * nv + h) * D + c0 + jj] - kv) * beta;
    float out = 0.0f;
    for (uint i = 0; i < 32; i++) {
      s[i] = fma(knr[i], delta, s[i]);
      out = fma(s[i], qnr[i], out);
    }
    red[pb][1][rg][jj] = out;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (rg == 0)
      o[(ulong)tok * ldo + h * D + c0 + jj] = to_bf(((red[pb][1][0][jj] + red[pb][1][1][jj]) + red[pb][1][2][jj]) + red[pb][1][3][jj]);
  }
}

// The state part of gdn_scan_m over rows 0 .. M - 1 (same arithmetic and reduction order, bitwise equal state),
// no output: the deferred GDN state of a verify chunk, replayed over the kept rows.
__kernel void gdn_scan_state_m(__global const float *qn, __global const float *kn, __global const float *vv,
                               __global const float *bd, __global float *S, uint nk, uint nv, uint M) {
  const uint h = get_group_id(0) / 4, chunk = get_group_id(0) % 4;
  const uint t = get_local_id(0);
  const uint jj = t % 32, rg = t / 32, c0 = chunk * 32;
  const uint kh = h / (nv / nk);
  const uint D = 128;
  __local float red[2][4][32];
  __global float *Sh = S + (ulong)h * D * D + c0 + jj;
  const uint i0 = rg * 32;
  float s[32];
  for (uint i = 0; i < 32; i++) s[i] = Sh[(i0 + i) * D];
  for (uint tok = 0; tok < M; tok++) {
    const uint pb = tok & 1;
    __global const float *knr = kn + ((ulong)tok * nk + kh) * D + i0;
    const float beta = bd[((ulong)tok * nv + h) * 2 + 0];
    const float decay = bd[((ulong)tok * nv + h) * 2 + 1];
    float kv = 0.0f;
    for (uint i = 0; i < 32; i++) {
      s[i] = s[i] * decay;
      kv = fma(s[i], knr[i], kv);
    }
    red[pb][rg][jj] = kv;
    barrier(CLK_LOCAL_MEM_FENCE);
    kv = ((red[pb][0][jj] + red[pb][1][jj]) + red[pb][2][jj]) + red[pb][3][jj];
    const float delta = (vv[((ulong)tok * nv + h) * D + c0 + jj] - kv) * beta;
    for (uint i = 0; i < 32; i++) s[i] = fma(knr[i], delta, s[i]);
  }
  for (uint i = 0; i < 32; i++) Sh[(i0 + i) * D] = s[i];
}

// Conv state after the chunk into parity (pos_last + 1) & 1: rows x(M - 3 + j), j = 0..2 (in place when the
// parities coincide: row j reads the old row j + M > j or a chunk row).
__kernel void gdn_conv_state_m(__global const ushort *g, uint ldg, __global ushort *cstate, uint C,
                               __global const Ctl *ctl, uint M) {
  const uint c = get_global_id(0);
  if (c >= C) return;
  __global const ushort *A = cstate + (ulong)(ctl[0].pos & 1u) * 3 * C;
  __global ushort *B = cstate + (ulong)((ctl[M - 1].pos + 1u) & 1u) * 3 * C;
  for (uint j = 0; j < 3; j++) B[(ulong)j * C + c] = conv_x(g, ldg, A, C, (int)M - 3 + (int)j, c);
}

// ---------------------------------------------------------------------------------------------------------
// DPAS GEMM v2: a 256 (tokens) x 256 (rows) work-group tile of 32 sub-groups (8 along tokens x 4 along rows),
// each 32 tokens x 64 rows; the 4 row sub-groups share every A read and the 8 token sub-groups every B read
// through L1, kept in step by a split barrier per k step; 32 k per step, 2D block prefetch two steps ahead
// (arc-server pf_gemm idea, reimplemented). Same products and fp32 accumulation per k step as gemm_dpas.
#ifndef G2_NOA
#define G2_NOA 0
#endif
#ifndef G2_NOB
#define G2_NOB 0
#endif
#define G2T 256
#define G2N 256
__attribute__((always_inline)) inline void dpas2_tile(__global const ushort *W, uint N, uint K, __global const ushort *X, uint ldx, uint T, uint n0,
                       uint t0, uint k0, uint k1, float8 acc[4][4]) {
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++) acc[i][j] = (float8)0.0f;
  for (uint k = k0; k < k1; k += 32) {
    if (k + 64 < k1) {
      intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)X, K * 2, T, ldx * 2, (int2)(k + 64, t0));
      for (uint j = 0; j < 4; j++)
        intel_sub_group_2d_block_prefetch_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)((k + 64) / 2, n0 + 16 * j));
    }
    ushort a[64];
#if G2_NOA  // timing experiment only (wrong results): no A reads
    for (uint q = 0; q < 64; q++) a[q] = (ushort)(0x3f80 + q + k);
#else
    intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)X, K * 2, T, ldx * 2, (int2)(k, t0), a);
#endif
    uint b0[4][8], b1[4][8];
#if G2_NOB  // timing experiment only (wrong results): no B reads
    for (uint j = 0; j < 4; j++)
      for (uint q = 0; q < 8; q++) { b0[j][q] = 0x3f803f80u + q + k; b1[j][q] = 0x3f803f81u + q + k; }
#else
    for (uint j = 0; j < 4; j++) {
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)(k / 2, n0 + 16 * j), b0[j]);
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)(k / 2 + 8, n0 + 16 * j), b1[j]);
    }
#endif
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
    // all 16 accumulators' first-half products, then the second half: 16 independent DPAS between dependent ones
    for (uint i = 0; i < 4; i++)
      for (uint j = 0; j < 4; j++) acc[i][j] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, a)), as_int8(vload8(0, b0[j])), acc[i][j]);
    for (uint i = 0; i < 4; i++)
      for (uint j = 0; j < 4; j++) acc[i][j] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(4 + i, a)), as_int8(vload8(0, b1[j])), acc[i][j]);
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
  }
}

// Y[t * ldy + n] = bf16(X W^T). Groups ceil(N / 256) x ceil(T / 256) (rows fastest), 512 work-items.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm2_dpas_bf16(__global const ushort *W, uint N, uint K, __global const ushort *X, uint ldx, uint T,
                              __global ushort *Y, uint ldy) {
  const uint gnn = (N + G2N - 1) / G2N;
  const uint gn = get_group_id(0) % gnn, gt = get_group_id(0) / gnn;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint t0 = gt * G2T + (sg / 4) * 32, n0 = gn * G2N + (sg % 4) * 64;
  float8 acc[4][4];
  dpas2_tile(W, N, K, X, ldx, T, n0, t0, 0, K, acc);  // every sub-group runs the loop (barriers), stores masked
  // 8 x 16 tiles by 2D block writes (out-of-bounds rows / columns dropped) when the layout allows them
  const bool blk = (N % 2) == 0 && ((ldy * 2) % 64) == 0 && ((ulong)Y % 64) == 0;
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++) {
      const uint n = n0 + 16 * j + lane;
      float r[8];
      vstore8(acc[i][j], 0, r);
      if (blk) {
        ushort hv[8];
        for (uint m = 0; m < 8; m++) hv[m] = to_bf(r[m]);
        if (t0 + 8 * i < T && n0 + 16 * j < N)
          intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, N * 2, T, ldy * 2, (int2)(n0 + 16 * j, t0 + 8 * i), hv);
        continue;
      }
      for (uint m = 0; m < 8; m++) {
        const uint t = t0 + 8 * i + m;
        if (t < T && n < N) Y[(ulong)t * ldy + n] = to_bf(r[m]);
      }
    }
}

// Split-K partials part[t * ldp + s * N + n]. Groups S x ceil(N / 256) x ceil(T / 256), 512 work-items.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm2_dpas_sk(__global const ushort *W, uint N, uint K, uint S, __global const ushort *X, uint ldx, uint T,
                            __global float *part, uint ldp) {
  const uint gnn = (N + G2N - 1) / G2N, gtt = (T + G2T - 1) / G2T;
  const uint g = get_group_id(0);
  const uint s = g / (gnn * gtt), r = g % (gnn * gtt);
  const uint gn = r % gnn, gt = r / gnn;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint t0 = gt * G2T + (sg / 4) * 32, n0 = gn * G2N + (sg % 4) * 64;
  const uint kl = K / S;
  float8 acc[4][4];
  dpas2_tile(W, N, K, X, ldx, T, n0, t0, s * kl, (s + 1) * kl, acc);
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++) {
      const uint n = n0 + 16 * j + lane;
      float rr[8];
      vstore8(acc[i][j], 0, rr);
      for (uint m = 0; m < 8; m++) {
        const uint t = t0 + 8 * i + m;
        if (t < T && n < N) part[(ulong)t * ldp + (ulong)s * N + n] = rr[m];
      }
    }
}

// moe_group_par in three parallel steps (same eoff / elist): pairs in blocks of 256 (work-group per block).
// 1) per-block expert counts gcnt[b][e].
__kernel void moe_group_cnt(__global const uint *ids, uint n, uint ne, __global uint *gcnt) {
  __local uint cnt[1024];
  const uint b = get_group_id(0), t = get_local_id(0);
  for (uint e = t; e < ne; e += 256) cnt[e] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint p = b * 256 + t;
  if (p < n && ids[p] < ne) atomic_inc(&cnt[ids[p]]);  // an out-of-range id is never listed (as moe_group_par)
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint e = t; e < ne; e += 256) gcnt[b * ne + e] = cnt[e];
}
// 2) one work-group of ne threads: eoff (exclusive scan of the expert totals) and gcnt[b][e] -> the block's first
// slot for expert e (eoff[e] + the pairs of e in earlier blocks).
__kernel void moe_group_off(__global uint *gcnt, uint nb, uint ne, __global uint *eoff) {
  const uint e = get_local_id(0);
  uint tot = 0;
  for (uint b = 0; b < nb; b++) tot += gcnt[b * ne + e];
  const uint off = work_group_scan_exclusive_add(tot);
  eoff[e] = off;
  if (e == ne - 1) eoff[ne] = off + tot;
  uint run = off;
  for (uint b = 0; b < nb; b++) {
    const uint c = gcnt[b * ne + e];
    gcnt[b * ne + e] = run;
    run += c;
  }
}
// 3) each pair at its block's slot for its expert plus its rank among the block's earlier pairs of that expert.
__kernel void moe_group_put(__global const uint *ids, uint n, uint ne, __global const uint *gcnt, __global uint *elist) {
  __local uint li[256];
  const uint b = get_group_id(0), t = get_local_id(0);
  const uint p = b * 256 + t;
  li[t] = p < n ? ids[p] : 0xffffffffu;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (p >= n || li[t] >= ne) return;
  const uint e = li[t];
  uint r = 0;
  for (uint j = 0; j < t; j++) r += li[j] == e;
  elist[gcnt[b * ne + e] + r] = p;
}

// moe_group with one work-group: thread e counts and lists the pairs of expert e in pair order (the same result
// as the single-thread counting sort). n pairs, ids[pair] = expert.
__kernel void moe_group_par(__global const uint *ids, uint n, uint ne, __global uint *eoff, __global uint *elist) {
  __local uint cnt[1024];
  const uint t = get_local_id(0), nt = get_local_size(0);
  for (uint e = t; e < ne; e += nt) {
    uint c = 0;
    for (uint p = 0; p < n; p++) c += ids[p] == e;
    cnt[e] = c;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0) {
    uint acc = 0;
    for (uint e = 0; e < ne; e++) {
      const uint c = cnt[e];
      cnt[e] = acc;
      eoff[e] = acc;
      acc += c;
    }
    eoff[ne] = acc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint e = t; e < ne; e += nt) {
    uint w = cnt[e];
    for (uint p = 0; p < n; p++)
      if (ids[p] == e) elist[w++] = p;
  }
}

// ---------------------------------------------------------------------------------------------------------
// Inject without the per-stream recomputation: the token's output vector o is formed once (MoE combine or the
// split-K partial sum, bf16), then every stream's work-group injects it (hc_inject_norm_ws with S = 0). Same
// expressions as the fused kernels (bitwise equal).

// o[t][i] = bf16(sum of the S split-K partials) (rows of part ldp apart, stride N = H).
__kernel void part_sum_m(__global const float *part, uint ldp, uint S, __global ushort *o, uint ldo, uint H, uint M) {
  const uint gi = get_global_id(0);
  if (gi >= H * M) return;
  const uint tt = gi / H, i = gi % H;
  o[(ulong)tt * ldo + i] = to_bf(sum_parts(part + (ulong)tt * ldp, S, H, i));
}

// moe_combine per token: o[t][i] = bf16(sum_e(y_e[i] in expert-id order, bf16 steps) + bf16(bf16(sigmoid(sg)) * sh[i])).
__kernel void moe_combine_m(__global const ushort *y, uint ldy, __global const uint *ids, uint ldids,
                            __global const ushort *shared, uint ldsh, __global const ushort *sg, uint ldsg, uint k,
                            __global ushort *o, uint ldo, uint H, uint M) {
  const uint gi = get_global_id(0);
  if (gi >= H * M) return;
  const uint tt = gi / H, i = gi % H;
  __global const uint *id = ids + (ulong)tt * ldids;
  uint order[16];
  for (uint e = 0; e < k; e++) order[e] = e;
  for (uint a = 1; a < k; a++)
    for (uint b = a; b > 0 && id[order[b - 1]] > id[order[b]]; b--) {
      const uint tmp = order[b];
      order[b] = order[b - 1];
      order[b - 1] = tmp;
    }
  __global const ushort *yr = y + (ulong)tt * ldy;
  float acc = 0.0f;
  for (uint e = 0; e < k; e++) acc = rbf(acc + bf(yr[order[e] * H + i]));
  const float sh = rbf(rbf(sigmoid_f(bf(sg[(ulong)tt * ldsg]))) * bf(shared[(ulong)tt * ldsh + i]));
  o[(ulong)tt * ldo + i] = to_bf(acc + sh);
}

// hc_inject_norm_ws with a bf16 input vector per token: work-group tt * hc + s.
__kernel void hc_inject_o_m(__global ushort *R, uint ldr, __global const ushort *o, uint ldo, __global const ushort *inj,
                            uint ldi, __global const ushort *wnext, __global ushort *nout, uint ldn, uint H, float eps,
                            uint hc) {
  const uint tt = get_group_id(0) / hc, s = get_group_id(0) % hc;
  R += (ulong)tt * ldr;
  o += (ulong)tt * ldo;
  nout += (ulong)tt * ldn;
  const uint t = get_local_id(0), nt = get_local_size(0);
  const float is = bf(inj[(ulong)tt * ldi + s]);
  float vals[8];
  float ss = 0.0f;
  uint j = 0;
  for (uint i = t; i < H; i += nt, j++) {
    const ulong e = (ulong)s * H + i;
    const float ov = bf(o[i]);
    const float r = rbf(bf(R[e]) + rbf(ov * is));
    R[e] = to_bf(r);
    vals[j] = r;
    ss = fma(r, r, ss);
  }
  if (!wnext) return;
  const float rs = rsqrt(work_group_reduce_add(ss) / (float)H + eps);
  j = 0;
  for (uint i = t; i < H; i += nt, j++) {
    const ulong e = (ulong)s * H + i;
    nout[e] = to_bf(vals[j] * rs * (1.0f + bf(wnext[e])));
  }
}

// ---------------------------------------------------------------------------------------------------------
// DPAS GEMM v3: v2's 256 x 256 work-group tile with the 16 accumulators as scalar float8 variables (IGC kept the
// float8 acc[4][4] array of v1/v2 in scratch memory: 16 loads + 16 stores per k step). Same products/order as v2.
#define G3_ACC(i, j) float8 c##i##j = (float8)0.0f;
#define G3_DP(i, j, AV, BV) c##i##j = intel_sub_group_bf16_bf16_matrix_mad_k16(AV, BV, c##i##j);
#define G3_ROW(i, AV, B0, B1, B2, B3) G3_DP(i, 0, AV, B0) G3_DP(i, 1, AV, B1) G3_DP(i, 2, AV, B2) G3_DP(i, 3, AV, B3)

#define G3_BODY(K0, K1)                                                                                              \
  G3_ACC(0, 0) G3_ACC(0, 1) G3_ACC(0, 2) G3_ACC(0, 3) G3_ACC(1, 0) G3_ACC(1, 1) G3_ACC(1, 2) G3_ACC(1, 3)             \
  G3_ACC(2, 0) G3_ACC(2, 1) G3_ACC(2, 2) G3_ACC(2, 3) G3_ACC(3, 0) G3_ACC(3, 1) G3_ACC(3, 2) G3_ACC(3, 3)             \
  for (uint k = (K0); k < (K1); k += 32) {                                                                           \
    if (k + 64 < (K1)) {                                                                                             \
      intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)X, K * 2, T, ldx * 2, (int2)(k + 64, t0));     \
      for (uint j = 0; j < 4; j++)                                                                                   \
        intel_sub_group_2d_block_prefetch_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)((k + 64) / 2, n0 + 16 * j)); \
    }                                                                                                                \
    ushort a[64];                                                                                                    \
    intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)X, K * 2, T, ldx * 2, (int2)(k, t0), a);              \
    uint b00[8], b01[8], b02[8], b03[8], b10[8], b11[8], b12[8], b13[8];                                              \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)(k / 2, n0), b00);      \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)(k / 2, n0 + 16), b01); \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)(k / 2, n0 + 32), b02); \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)(k / 2, n0 + 48), b03); \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)(k / 2 + 8, n0), b10);  \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)(k / 2 + 8, n0 + 16), b11); \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)(k / 2 + 8, n0 + 32), b12); \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W, K * 2, N, K * 2, (int2)(k / 2 + 8, n0 + 48), b13); \
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);                                                            \
    {                                                                                                                \
      const int8 B0 = as_int8(vload8(0, b00)), B1 = as_int8(vload8(0, b01)), B2 = as_int8(vload8(0, b02)), B3 = as_int8(vload8(0, b03)); \
      G3_ROW(0, as_short8(vload8(0, a)), B0, B1, B2, B3) G3_ROW(1, as_short8(vload8(1, a)), B0, B1, B2, B3)           \
      G3_ROW(2, as_short8(vload8(2, a)), B0, B1, B2, B3) G3_ROW(3, as_short8(vload8(3, a)), B0, B1, B2, B3)           \
    }                                                                                                                \
    {                                                                                                                \
      const int8 B0 = as_int8(vload8(0, b10)), B1 = as_int8(vload8(0, b11)), B2 = as_int8(vload8(0, b12)), B3 = as_int8(vload8(0, b13)); \
      G3_ROW(0, as_short8(vload8(4, a)), B0, B1, B2, B3) G3_ROW(1, as_short8(vload8(5, a)), B0, B1, B2, B3)           \
      G3_ROW(2, as_short8(vload8(6, a)), B0, B1, B2, B3) G3_ROW(3, as_short8(vload8(7, a)), B0, B1, B2, B3)           \
    }                                                                                                                \
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);                                                              \
  }

// One 8 x 16 tile (rows t0 + 8 i, columns n0 + 16 j) out: bf16 by a 2D block write when allowed, else masked stores.
#define G3_OUT_BF(i, j)                                                                                              \
  {                                                                                                                  \
    float r[8];                                                                                                      \
    vstore8(c##i##j, 0, r);                                                                                          \
    if (blk) {                                                                                                       \
      ushort hv[8];                                                                                                  \
      for (uint m = 0; m < 8; m++) hv[m] = to_bf(r[m]);                                                              \
      if (t0 + 8 * i < T && n0 + 16 * j < N)                                                                         \
        intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, N * 2, T, ldy * 2, (int2)(n0 + 16 * j, t0 + 8 * i), hv); \
    } else {                                                                                                         \
      const uint n = n0 + 16 * j + lane;                                                                             \
      for (uint m = 0; m < 8; m++) {                                                                                 \
        const uint t = t0 + 8 * i + m;                                                                               \
        if (t < T && n < N) Y[(ulong)t * ldy + n] = to_bf(r[m]);                                                     \
      }                                                                                                              \
    }                                                                                                                \
  }
#define G3_OUT_SK(i, j)                                                                                              \
  {                                                                                                                  \
    float r[8];                                                                                                      \
    vstore8(c##i##j, 0, r);                                                                                          \
    if (blk) {                                                                                                       \
      uint v[8];                                                                                                     \
      for (uint m = 0; m < 8; m++) v[m] = as_uint(r[m]);                                                             \
      if (t0 + 8 * i < T && n0 + 16 * j < N)                                                                         \
        intel_sub_group_2d_block_write_32b_8r16x1c((__global void *)ps, N * 4, T, ldp * 4, (int2)(n0 + 16 * j, t0 + 8 * i), v); \
    } else {                                                                                                         \
      const uint n = n0 + 16 * j + lane;                                                                             \
      for (uint m = 0; m < 8; m++) {                                                                                 \
        const uint t = t0 + 8 * i + m;                                                                               \
        if (t < T && n < N) ps[(ulong)t * ldp + n] = r[m];                                                           \
      }                                                                                                              \
    }                                                                                                                \
  }
#define G3_ALL(OUT) OUT(0, 0) OUT(0, 1) OUT(0, 2) OUT(0, 3) OUT(1, 0) OUT(1, 1) OUT(1, 2) OUT(1, 3) \
  OUT(2, 0) OUT(2, 1) OUT(2, 2) OUT(2, 3) OUT(3, 0) OUT(3, 1) OUT(3, 2) OUT(3, 3)

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm3_dpas_bf16(__global const ushort *W, uint N, uint K, __global const ushort *X, uint ldx, uint T,
                              __global ushort *Y, uint ldy) {
  const uint gnn = (N + 255) / 256;
  const uint gn = get_group_id(0) % gnn, gt = get_group_id(0) / gnn;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint t0 = gt * 256 + (sg / 4) * 32, n0 = gn * 256 + (sg % 4) * 64;
  G3_BODY(0, K)
  const bool blk = (N % 2) == 0 && ((ldy * 2) % 64) == 0 && ((ulong)Y % 64) == 0;
  G3_ALL(G3_OUT_BF)
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm3_dpas_sk(__global const ushort *W, uint N, uint K, uint S, __global const ushort *X, uint ldx, uint T,
                            __global float *part, uint ldp) {
  const uint gnn = (N + 255) / 256, gtt = (T + 255) / 256;
  const uint g = get_group_id(0);
  const uint s = g / (gnn * gtt), r = g % (gnn * gtt);
  const uint gn = r % gnn, gt = r / gnn;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint t0 = gt * 256 + (sg / 4) * 32, n0 = gn * 256 + (sg % 4) * 64;
  const uint kl = K / S;
  G3_BODY(s * kl, (s + 1) * kl)
  __global float *ps = part + (ulong)s * N;
  const bool blk = ((ldp * 4) % 64) == 0 && ((ulong)ps % 64) == 0;
  G3_ALL(G3_OUT_SK)
}

// ---------------------------------------------------------------------------------------------------------
// MoE DPAS v3: as moe_gate_up_dpas / moe_down_dpas with the accumulators as scalar float8 variables (the arrays
// were kept in scratch memory). Same products and order.
#define M3_DECL(P) float8 P##0 = 0, P##1 = 0, P##2 = 0, P##3 = 0, P##4 = 0, P##5 = 0, P##6 = 0, P##7 = 0;
#define M3_DP(P, i, A, B) P##i = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, A)), B, P##i);
#define M3_ALL(P, A, B) M3_DP(P, 0, A, B) M3_DP(P, 1, A, B) M3_DP(P, 2, A, B) M3_DP(P, 3, A, B) \
  M3_DP(P, 4, A, B) M3_DP(P, 5, A, B) M3_DP(P, 6, A, B) M3_DP(P, 7, A, B)

#define M3_GU_OUT(i)                                                                                                  \
  {                                                                                                                   \
    float g[8], v[8];                                                                                                 \
    vstore8(ag##i, 0, g);                                                                                             \
    vstore8(au##i, 0, v);                                                                                             \
    for (uint m = 0; m < 8; m++)                                                                                      \
      if (8 * i + m < tl.z) hs[(ulong)(tl.y + 8 * i + m) * I + r] = to_bf(rbf(silu_f(rbf(g[m]))) * rbf(v[m]));        \
  }

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_dpas3(__global const uint *W, __global const uchar *S, __global const uint4 *tiles,
                                __global const uint *ntiles, __global const ushort *Xs, __global ushort *hs, uint I, uint K) {
  const uint rgs = I / 64;
  const uint ti = get_group_id(0) / rgs, rg = get_group_id(0) % rgs;
  if (ti >= *ntiles) return;
  const uint4 tl = tiles[ti];
  const uint lane = get_sub_group_local_id();
  const uint r = rg * 64 + get_sub_group_id() * 16 + lane;
  const ulong rowg = (ulong)tl.x * 2 * I + r, rowu = rowg + I;
  const uint kw = K / 4;
  M3_DECL(ag)
  M3_DECL(au)
  for (uint u = 0; u < K / 32; u++) {
    ushort a0[64], a1[64];
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)Xs, K * 2, tl.y + tl.z, K * 2, (int2)(32 * u, tl.y), a0);
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)Xs, K * 2, tl.y + tl.z, K * 2, (int2)(32 * u, tl.y + 32), a0 + 32);
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)Xs, K * 2, tl.y + tl.z, K * 2, (int2)(32 * u + 16, tl.y), a1);
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)Xs, K * 2, tl.y + tl.z, K * 2, (int2)(32 * u + 16, tl.y + 32), a1 + 32);
    int8 b0, b1;
    fp8_unit_b(vload8(0, W + rowg * kw + 8 * u), S[rowg * (K / 32) + u], &b0, &b1);
    M3_ALL(ag, a0, b0)
    M3_ALL(ag, a1, b1)
    fp8_unit_b(vload8(0, W + rowu * kw + 8 * u), S[rowu * (K / 32) + u], &b0, &b1);
    M3_ALL(au, a0, b0)
    M3_ALL(au, a1, b1)
  }
  M3_GU_OUT(0) M3_GU_OUT(1) M3_GU_OUT(2) M3_GU_OUT(3) M3_GU_OUT(4) M3_GU_OUT(5) M3_GU_OUT(6) M3_GU_OUT(7)
}

#define M3_DN_OUT(i)                                                                                                  \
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
__kernel void moe_down_dpas3(__global const uint *W, __global const uchar *S, __global const uint4 *tiles,
                             __global const uint *ntiles, __global const uint *elist, __global const ushort *hs,
                             __global const ushort *wts, __global ushort *y, uint H, uint I) {
  const uint rgs = H / 64;
  const uint ti = get_group_id(0) / rgs, rg = get_group_id(0) % rgs;
  if (ti >= *ntiles) return;
  const uint4 tl = tiles[ti];
  const uint lane = get_sub_group_local_id();
  const uint r = rg * 64 + get_sub_group_id() * 16 + lane;
  const ulong row = (ulong)tl.x * H + r;
  const uint kw = I / 4;
  M3_DECL(c)
  for (uint u = 0; u < I / 32; u++) {
    ushort a0[64], a1[64];
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)hs, I * 2, tl.y + tl.z, I * 2, (int2)(32 * u, tl.y), a0);
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)hs, I * 2, tl.y + tl.z, I * 2, (int2)(32 * u, tl.y + 32), a0 + 32);
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)hs, I * 2, tl.y + tl.z, I * 2, (int2)(32 * u + 16, tl.y), a1);
    intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)hs, I * 2, tl.y + tl.z, I * 2, (int2)(32 * u + 16, tl.y + 32), a1 + 32);
    int8 b0, b1;
    fp8_unit_b(vload8(0, W + row * kw + 8 * u), S[row * (I / 32) + u], &b0, &b1);
    M3_ALL(c, a0, b0)
    M3_ALL(c, a1, b1)
  }
  M3_DN_OUT(0) M3_DN_OUT(1) M3_DN_OUT(2) M3_DN_OUT(3) M3_DN_OUT(4) M3_DN_OUT(5) M3_DN_OUT(6) M3_DN_OUT(7)
}

// ---------------------------------------------------------------------------------------------------------
// P8 verify: per-row int8 head argmax and state snapshots for the rollback of rejected drafts.

// int8 head over M <= 8 rows (gemv_i8_head_amax per row: same per-row arithmetic): the head rows are read once.
// Per work-group and row: the best (value, row) among rows < n_valid (ties to the lower row) -> bv/bi[m * ldb + g].
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void head_i8_amax_m(__global const uint *Q, __global const float *scale, __global const ushort *x, uint ldx,
                             uint N, uint K, uint n_valid, uint M, __global float *bv, __global uint *bi, uint ldb,
                             __global ushort *lg, uint ldl
#ifdef WQ4A
                             , __global const float *zp
#endif
                             ) {
  __local float lv[16][8];
  __local uint li[16][8];
  const uint n = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  if (n < N) {
    const uint kw = K / 4;
    __global const uint *row = Q + (ulong)n * kw;
#ifdef WQ4A
    const float z = zp[n];
#define HQ4(W) (convert_float4(as_char4(W)) - z)
#else
#define HQ4(W) convert_float4(as_char4(W))
#endif
    for (uint u = 0; u < kw; u += 128) {
      const uint8 w = intel_sub_group_block_read8(row + u);
      const uint b = u + lane;
#define HSTEP(ACC, MI)                                                                                   \
      if (MI < M) {                                                                                      \
        __global const ushort *xr = x + (ulong)(MI) * ldx;                                               \
        ACC += dot(HQ4(w.s0), bf4(xr + 4 * (b + 16 * 0)));                          \
        ACC += dot(HQ4(w.s1), bf4(xr + 4 * (b + 16 * 1)));                          \
        ACC += dot(HQ4(w.s2), bf4(xr + 4 * (b + 16 * 2)));                          \
        ACC += dot(HQ4(w.s3), bf4(xr + 4 * (b + 16 * 3)));                          \
        ACC += dot(HQ4(w.s4), bf4(xr + 4 * (b + 16 * 4)));                          \
        ACC += dot(HQ4(w.s5), bf4(xr + 4 * (b + 16 * 5)));                          \
        ACC += dot(HQ4(w.s6), bf4(xr + 4 * (b + 16 * 6)));                          \
        ACC += dot(HQ4(w.s7), bf4(xr + 4 * (b + 16 * 7)));                          \
      }
      HSTEP(a0, 0) HSTEP(a1, 1) HSTEP(a2, 2) HSTEP(a3, 3) HSTEP(a4, 4) HSTEP(a5, 5) HSTEP(a6, 6) HSTEP(a7, 7)
#undef HSTEP
    }
#undef HQ4
  }
  const float accs[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
  const float sc = n < N ? scale[n] : 0.0f;
  for (uint m = 0; m < M; m++) {
    const float r = sub_group_reduce_add(accs[m]);
    float val = -INFINITY;
    if (n < N && n < n_valid) val = bf(to_bf(r * sc));
    // batch rows that sample: every row's bf16 logits (the decode head's values)
    if (lg && lane == 0 && n < N) lg[(ulong)m * ldl + n] = to_bf(r * sc);
    if (lane == 0) {
      lv[get_sub_group_id()][m] = val;
      li[get_sub_group_id()][m] = n;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint t = get_local_id(0);
  if (t < M) {
    float b = lv[0][t];
    uint i = li[0][t];
    for (uint q = 1; q < get_num_sub_groups(); q++)
      if (lv[q][t] > b) { b = lv[q][t]; i = li[q][t]; }
    bv[(ulong)t * ldb + get_group_id(0)] = b;
    bi[(ulong)t * ldb + get_group_id(0)] = i;
  }
}

// Conv windows after row a (a < nsnap) of the chunk: snap[a][j][c] = x(a - 2 + j) (chunk rows or the start state).
__kernel void gdn_conv_snap_m(__global const ushort *g, uint ldg, __global const ushort *cstate, uint C,
                              __global const Ctl *ctl, __global ushort *snap, uint nsnap) {
  const uint gi = get_global_id(0);
  if (gi >= C * nsnap) return;
  const uint a = gi / C, c = gi % C;
  __global const ushort *A = cstate + (ulong)(ctl[0].pos & 1u) * 3 * C;
  for (uint j = 0; j < 3; j++) snap[((ulong)a * 3 + j) * C + c] = conv_x(g, ldg, A, C, (int)a - 2 + (int)j, c);
}

// PLE history ring after row a (a < nsnap): snap[a][j][c] = token (a + 1 - 9 + j): chunk normed row or old ring.
// Runs before ple_hist_m advances the ring.
__kernel void ple_snap_m(__global const ushort *normed, uint ldn, __global const ushort *hist, uint C,
                         __global ushort *snap, uint nsnap) {
  const uint gi = get_global_id(0);
  if (gi >= C * nsnap) return;
  const uint a = gi / C, c = gi % C;
  for (uint j = 0; j < 9; j++) {
    const int q = (int)a + 1 - 9 + (int)j;
    snap[((ulong)a * 9 + j) * C + c] = q >= 0 ? normed[(ulong)q * ldn + c] : hist[(ulong)(q + 9) * C + c];
  }
}

// ---------------------------------------------------------------------------------------------------------
// P8 MTP over a chunk (prompt): row t = (target streams of row t, token ids[t] = the chunk's next token).
__kernel void mtp_embed_m(__global const ushort *emb, __global const uint *ids, __global ushort *e, uint lde, uint H,
                          uint M) {
  const uint gi = get_global_id(0);
  if (gi >= H * M) return;
  const uint t = gi / H, i = gi % H;
  e[(ulong)t * lde + i] = emb[(ulong)ids[t] * H + i];
}

// R[t][s][i] = bf16(E[t][i] + Y[t * hc + s][i]) (Y rows of H, ldy apart).
__kernel void mtp_combine_m(__global const ushort *E, uint lde, __global const ushort *Y, uint ldy, __global ushort *R,
                            uint ldr, uint H, uint hc, uint M) {
  const uint gi = get_global_id(0);
  if (gi >= H * hc * M) return;
  const uint t = gi / (H * hc), r = gi % (H * hc), s = r / H, i = r % H;
  R[(ulong)t * ldr + r] = to_bf(bf(E[(ulong)t * lde + i]) + bf(Y[((ulong)t * hc + s) * ldy + i]));
}

// ---------------------------------------------------------------------------------------------------------
// P8 verify (M <= 4 rows): the M-row kernels with scalar accumulators (a private array indexed by a runtime row
// lives in scratch memory), the same per-lane arithmetic as gemm_bf16_m / gemm_bf16_sk_m (bitwise equal).
#define FMA8(A, XR)                                                                                            \
  {                                                                                                            \
    const ushort8 xv = intel_sub_group_block_read_us8(XR);                                                     \
    A = fma(bf(wv.s0), bf(xv.s0), A); A = fma(bf(wv.s1), bf(xv.s1), A); A = fma(bf(wv.s2), bf(xv.s2), A);      \
    A = fma(bf(wv.s3), bf(xv.s3), A); A = fma(bf(wv.s4), bf(xv.s4), A); A = fma(bf(wv.s5), bf(xv.s5), A);      \
    A = fma(bf(wv.s6), bf(xv.s6), A); A = fma(bf(wv.s7), bf(xv.s7), A);                                        \
  }

#ifdef WQ4A
// Verify GEMMs over Q4A rows for exactly M rows (generated: named accumulators): gemm_q4a_m{M} as gemm_bf16_m4,
// gemm_q4a_sk_m{M} as gemm_bf16_sk_m4 (NR = N); the products and sums of q4a_dot_m.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_q4a_m2(__global const uchar *W, __global const ushort *X, __global ushort *Y, uint N, uint K, uint ldx,
                    uint ldy) {
  const uint n = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (n >= N) return;
  const uint k0 = 0, k1 = K;
  const uint lane = get_sub_group_local_id();
  __global const uchar *row = q4a_row(W, n, K);
  __global const uint *q = (__global const uint *)row;
  __global const half *sp = (__global const half *)(row + K / 2);
  __global const uchar *zb = row + K / 2 + K / 64;
  float a0 = 0.0f; float a1 = 0.0f;
  uint k = k0;
  for (; k + 1024 <= k1; k += 1024) {
    const uint8 w = intel_sub_group_block_read8(q + k / 8);
    Q4A_SZ8(sp, zb, k / 128, sv, zf)
    {
      float4 lo, hi;
      q4z_x8(w.s0, zf[0], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s1, zf[1], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s2, zf[2], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s3, zf[3], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s4, zf[4], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 512 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 512 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s5, zf[5], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 640 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 640 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s6, zf[6], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 768 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 768 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s7, zf[7], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 896 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 896 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a1); }
    }
  }
  for (; k + 512 <= k1; k += 512) {
    const uint4 w = intel_sub_group_block_read4(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
    {
      const uint g = k / 128 + 2;
      float4 lo, hi;
      q4z_x8(w.s2, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
    {
      const uint g = k / 128 + 3;
      float4 lo, hi;
      q4z_x8(w.s3, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
  }
  for (; k + 256 <= k1; k += 256) {
    const uint2 w = intel_sub_group_block_read2(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
  }
  for (; k + 128 <= k1; k += 128) {
    const uint w = intel_sub_group_block_read(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
  }
  const bool l0 = get_sub_group_local_id() == 0;
  { const float r = sub_group_reduce_add(a0);
    if (l0) Y[(ulong)0 * ldy + n] = to_bf(r); }
  { const float r = sub_group_reduce_add(a1);
    if (l0) Y[(ulong)1 * ldy + n] = to_bf(r); }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_q4a_sk_m2(__global const uchar *W, __global const ushort *X, __global float *part, uint N, uint K, uint S,
                    uint ldx, uint ldp) {
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (sg >= N * S) return;
  const uint n = sg % N, s = sg / N;
  const uint kl = K / S, k0 = s * kl, k1 = k0 + kl;
  const uint lane = get_sub_group_local_id();
  __global const uchar *row = q4a_row(W, n, K);
  __global const uint *q = (__global const uint *)row;
  __global const half *sp = (__global const half *)(row + K / 2);
  __global const uchar *zb = row + K / 2 + K / 64;
  float a0 = 0.0f; float a1 = 0.0f;
  uint k = k0;
  for (; k + 1024 <= k1; k += 1024) {
    const uint8 w = intel_sub_group_block_read8(q + k / 8);
    Q4A_SZ8(sp, zb, k / 128, sv, zf)
    {
      float4 lo, hi;
      q4z_x8(w.s0, zf[0], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s1, zf[1], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s2, zf[2], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s3, zf[3], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s4, zf[4], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 512 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 512 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s5, zf[5], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 640 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 640 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s6, zf[6], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 768 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 768 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a1); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s7, zf[7], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 896 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 896 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a1); }
    }
  }
  for (; k + 512 <= k1; k += 512) {
    const uint4 w = intel_sub_group_block_read4(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
    {
      const uint g = k / 128 + 2;
      float4 lo, hi;
      q4z_x8(w.s2, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
    {
      const uint g = k / 128 + 3;
      float4 lo, hi;
      q4z_x8(w.s3, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
  }
  for (; k + 256 <= k1; k += 256) {
    const uint2 w = intel_sub_group_block_read2(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
  }
  for (; k + 128 <= k1; k += 128) {
    const uint w = intel_sub_group_block_read(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
    }
  }
  const bool l0 = get_sub_group_local_id() == 0;
  { const float r = sub_group_reduce_add(a0);
    if (l0) part[(ulong)0 * ldp + (ulong)s * N + n] = r; }
  { const float r = sub_group_reduce_add(a1);
    if (l0) part[(ulong)1 * ldp + (ulong)s * N + n] = r; }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_q4a_m3(__global const uchar *W, __global const ushort *X, __global ushort *Y, uint N, uint K, uint ldx,
                    uint ldy) {
  const uint n = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (n >= N) return;
  const uint k0 = 0, k1 = K;
  const uint lane = get_sub_group_local_id();
  __global const uchar *row = q4a_row(W, n, K);
  __global const uint *q = (__global const uint *)row;
  __global const half *sp = (__global const half *)(row + K / 2);
  __global const uchar *zb = row + K / 2 + K / 64;
  float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;
  uint k = k0;
  for (; k + 1024 <= k1; k += 1024) {
    const uint8 w = intel_sub_group_block_read8(q + k / 8);
    Q4A_SZ8(sp, zb, k / 128, sv, zf)
    {
      float4 lo, hi;
      q4z_x8(w.s0, zf[0], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s1, zf[1], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s2, zf[2], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 256 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s3, zf[3], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 384 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s4, zf[4], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 512 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 512 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 512 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s5, zf[5], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 640 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 640 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 640 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s6, zf[6], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 768 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 768 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 768 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s7, zf[7], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 896 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 896 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 896 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a2); }
    }
  }
  for (; k + 512 <= k1; k += 512) {
    const uint4 w = intel_sub_group_block_read4(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
    {
      const uint g = k / 128 + 2;
      float4 lo, hi;
      q4z_x8(w.s2, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 256 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
    {
      const uint g = k / 128 + 3;
      float4 lo, hi;
      q4z_x8(w.s3, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 384 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
  }
  for (; k + 256 <= k1; k += 256) {
    const uint2 w = intel_sub_group_block_read2(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
  }
  for (; k + 128 <= k1; k += 128) {
    const uint w = intel_sub_group_block_read(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
  }
  const bool l0 = get_sub_group_local_id() == 0;
  { const float r = sub_group_reduce_add(a0);
    if (l0) Y[(ulong)0 * ldy + n] = to_bf(r); }
  { const float r = sub_group_reduce_add(a1);
    if (l0) Y[(ulong)1 * ldy + n] = to_bf(r); }
  { const float r = sub_group_reduce_add(a2);
    if (l0) Y[(ulong)2 * ldy + n] = to_bf(r); }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_q4a_sk_m3(__global const uchar *W, __global const ushort *X, __global float *part, uint N, uint K, uint S,
                    uint ldx, uint ldp) {
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (sg >= N * S) return;
  const uint n = sg % N, s = sg / N;
  const uint kl = K / S, k0 = s * kl, k1 = k0 + kl;
  const uint lane = get_sub_group_local_id();
  __global const uchar *row = q4a_row(W, n, K);
  __global const uint *q = (__global const uint *)row;
  __global const half *sp = (__global const half *)(row + K / 2);
  __global const uchar *zb = row + K / 2 + K / 64;
  float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;
  uint k = k0;
  for (; k + 1024 <= k1; k += 1024) {
    const uint8 w = intel_sub_group_block_read8(q + k / 8);
    Q4A_SZ8(sp, zb, k / 128, sv, zf)
    {
      float4 lo, hi;
      q4z_x8(w.s0, zf[0], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s1, zf[1], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s2, zf[2], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 256 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s3, zf[3], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 384 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s4, zf[4], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 512 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 512 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 512 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s5, zf[5], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 640 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 640 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 640 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s6, zf[6], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 768 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 768 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 768 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a2); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s7, zf[7], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 896 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 896 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 896 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a2); }
    }
  }
  for (; k + 512 <= k1; k += 512) {
    const uint4 w = intel_sub_group_block_read4(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
    {
      const uint g = k / 128 + 2;
      float4 lo, hi;
      q4z_x8(w.s2, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 256 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
    {
      const uint g = k / 128 + 3;
      float4 lo, hi;
      q4z_x8(w.s3, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 384 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
  }
  for (; k + 256 <= k1; k += 256) {
    const uint2 w = intel_sub_group_block_read2(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
  }
  for (; k + 128 <= k1; k += 128) {
    const uint w = intel_sub_group_block_read(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
    }
  }
  const bool l0 = get_sub_group_local_id() == 0;
  { const float r = sub_group_reduce_add(a0);
    if (l0) part[(ulong)0 * ldp + (ulong)s * N + n] = r; }
  { const float r = sub_group_reduce_add(a1);
    if (l0) part[(ulong)1 * ldp + (ulong)s * N + n] = r; }
  { const float r = sub_group_reduce_add(a2);
    if (l0) part[(ulong)2 * ldp + (ulong)s * N + n] = r; }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_q4a_m4(__global const uchar *W, __global const ushort *X, __global ushort *Y, uint N, uint K, uint ldx,
                    uint ldy) {
  const uint n = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (n >= N) return;
  const uint k0 = 0, k1 = K;
  const uint lane = get_sub_group_local_id();
  __global const uchar *row = q4a_row(W, n, K);
  __global const uint *q = (__global const uint *)row;
  __global const half *sp = (__global const half *)(row + K / 2);
  __global const uchar *zb = row + K / 2 + K / 64;
  float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f; float a3 = 0.0f;
  uint k = k0;
  for (; k + 1024 <= k1; k += 1024) {
    const uint8 w = intel_sub_group_block_read8(q + k / 8);
    Q4A_SZ8(sp, zb, k / 128, sv, zf)
    {
      float4 lo, hi;
      q4z_x8(w.s0, zf[0], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 0 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s1, zf[1], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 128 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s2, zf[2], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 256 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 256 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s3, zf[3], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 384 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 384 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s4, zf[4], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 512 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 512 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 512 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 512 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s5, zf[5], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 640 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 640 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 640 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 640 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s6, zf[6], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 768 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 768 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 768 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 768 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s7, zf[7], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 896 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 896 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 896 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 896 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a3); }
    }
  }
  for (; k + 512 <= k1; k += 512) {
    const uint4 w = intel_sub_group_block_read4(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 0 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 128 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
    {
      const uint g = k / 128 + 2;
      float4 lo, hi;
      q4z_x8(w.s2, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 256 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 256 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
    {
      const uint g = k / 128 + 3;
      float4 lo, hi;
      q4z_x8(w.s3, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 384 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 384 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
  }
  for (; k + 256 <= k1; k += 256) {
    const uint2 w = intel_sub_group_block_read2(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 0 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 128 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
  }
  for (; k + 128 <= k1; k += 128) {
    const uint w = intel_sub_group_block_read(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 0 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
  }
  const bool l0 = get_sub_group_local_id() == 0;
  { const float r = sub_group_reduce_add(a0);
    if (l0) Y[(ulong)0 * ldy + n] = to_bf(r); }
  { const float r = sub_group_reduce_add(a1);
    if (l0) Y[(ulong)1 * ldy + n] = to_bf(r); }
  { const float r = sub_group_reduce_add(a2);
    if (l0) Y[(ulong)2 * ldy + n] = to_bf(r); }
  { const float r = sub_group_reduce_add(a3);
    if (l0) Y[(ulong)3 * ldy + n] = to_bf(r); }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_q4a_sk_m4(__global const uchar *W, __global const ushort *X, __global float *part, uint N, uint K, uint S,
                    uint ldx, uint ldp) {
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (sg >= N * S) return;
  const uint n = sg % N, s = sg / N;
  const uint kl = K / S, k0 = s * kl, k1 = k0 + kl;
  const uint lane = get_sub_group_local_id();
  __global const uchar *row = q4a_row(W, n, K);
  __global const uint *q = (__global const uint *)row;
  __global const half *sp = (__global const half *)(row + K / 2);
  __global const uchar *zb = row + K / 2 + K / 64;
  float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f; float a3 = 0.0f;
  uint k = k0;
  for (; k + 1024 <= k1; k += 1024) {
    const uint8 w = intel_sub_group_block_read8(q + k / 8);
    Q4A_SZ8(sp, zb, k / 128, sv, zf)
    {
      float4 lo, hi;
      q4z_x8(w.s0, zf[0], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 0 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s0, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s1, zf[1], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 128 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s1, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s2, zf[2], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 256 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 256 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s2, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s3, zf[3], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 384 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 384 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s3, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s4, zf[4], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 512 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 512 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 512 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 512 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s4, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s5, zf[5], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 640 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 640 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 640 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 640 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s5, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s6, zf[6], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 768 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 768 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 768 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 768 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s6, a3); }
    }
    {
      float4 lo, hi;
      q4z_x8(w.s7, zf[7], &lo, &hi);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 896 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 896 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 896 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 896 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sv.s7, a3); }
    }
  }
  for (; k + 512 <= k1; k += 512) {
    const uint4 w = intel_sub_group_block_read4(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 0 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 128 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
    {
      const uint g = k / 128 + 2;
      float4 lo, hi;
      q4z_x8(w.s2, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 256 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 256 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 256 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 256 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
    {
      const uint g = k / 128 + 3;
      float4 lo, hi;
      q4z_x8(w.s3, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 384 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 384 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 384 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 384 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
  }
  for (; k + 256 <= k1; k += 256) {
    const uint2 w = intel_sub_group_block_read2(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w.s0, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 0 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
    {
      const uint g = k / 128 + 1;
      float4 lo, hi;
      q4z_x8(w.s1, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 128 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 128 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 128 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 128 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
  }
  for (; k + 128 <= k1; k += 128) {
    const uint w = intel_sub_group_block_read(q + k / 8);
    {
      const uint g = k / 128 + 0;
      float4 lo, hi;
      q4z_x8(w, q4a_zero(zb, g), &lo, &hi);
      const float sc = vload_half(g, sp);
      { __global const ushort *xk = X + (ulong)0 * ldx + k + 0 + 8 * lane;
        a0 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a0); }
      { __global const ushort *xk = X + (ulong)1 * ldx + k + 0 + 8 * lane;
        a1 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a1); }
      { __global const ushort *xk = X + (ulong)2 * ldx + k + 0 + 8 * lane;
        a2 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a2); }
      { __global const ushort *xk = X + (ulong)3 * ldx + k + 0 + 8 * lane;
        a3 = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, a3); }
    }
  }
  const bool l0 = get_sub_group_local_id() == 0;
  { const float r = sub_group_reduce_add(a0);
    if (l0) part[(ulong)0 * ldp + (ulong)s * N + n] = r; }
  { const float r = sub_group_reduce_add(a1);
    if (l0) part[(ulong)1 * ldp + (ulong)s * N + n] = r; }
  { const float r = sub_group_reduce_add(a2);
    if (l0) part[(ulong)2 * ldp + (ulong)s * N + n] = r; }
  { const float r = sub_group_reduce_add(a3);
    if (l0) part[(ulong)3 * ldp + (ulong)s * N + n] = r; }
}

#endif

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_bf16_m4(__global const ushort *W, __global const ushort *X, __global ushort *Y, uint N, uint K,
                           uint M, uint ldx, uint ldy) {
  const uint n = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (n >= N) return;
#ifdef WQ4A
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  q4a_dot_m(q4a_row(W, n, K), K, X, ldx, M, 0, K, acc);
  float a0 = acc[0];
  float a1 = acc[1];
  float a2 = acc[2];
  float a3 = acc[3];
#else
  __global const ushort *w = W + (ulong)n * K;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint k = 0; k < K; k += 128) {
    const ushort8 wv = intel_sub_group_block_read_us8(w + k);
    FMA8(a0, X + k)
    if (M > 1) FMA8(a1, X + ldx + k)
    if (M > 2) FMA8(a2, X + 2 * ldx + k)
    if (M > 3) FMA8(a3, X + 3 * ldx + k)
  }
#endif
  const bool l0 = get_sub_group_local_id() == 0;
  float r = sub_group_reduce_add(a0);
  if (l0) Y[n] = to_bf(r);
  if (M > 1) { r = sub_group_reduce_add(a1); if (l0) Y[ldy + n] = to_bf(r); }
  if (M > 2) { r = sub_group_reduce_add(a2); if (l0) Y[2 * ldy + n] = to_bf(r); }
  if (M > 3) { r = sub_group_reduce_add(a3); if (l0) Y[3 * ldy + n] = to_bf(r); }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_bf16_sk_m4(__global const ushort *W, __global const ushort *X, __global float *part, uint N, uint K,
                              uint S, uint NR, uint M, uint ldx, uint ldp) {
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (sg >= NR * S) return;
  const uint n = sg % NR, s = sg / NR;
  const uint kl = K / S, k0 = s * kl;
#ifdef WQ4A
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  q4a_dot_m(q4a_row(W, n, K), K, X, ldx, M, k0, k0 + kl, acc);
  float a0 = acc[0];
  float a1 = acc[1];
  float a2 = acc[2];
  float a3 = acc[3];
#else
  __global const ushort *w = W + (ulong)n * K;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint k = k0; k < k0 + kl; k += 128) {
    const ushort8 wv = intel_sub_group_block_read_us8(w + k);
    FMA8(a0, X + k)
    if (M > 1) FMA8(a1, X + ldx + k)
    if (M > 2) FMA8(a2, X + 2 * ldx + k)
    if (M > 3) FMA8(a3, X + 3 * ldx + k)
  }
#endif
  const bool l0 = get_sub_group_local_id() == 0;
  const ulong o = (ulong)s * N + n;
  float r = sub_group_reduce_add(a0);
  if (l0) part[o] = r;
  if (M > 1) { r = sub_group_reduce_add(a1); if (l0) part[ldp + o] = r; }
  if (M > 2) { r = sub_group_reduce_add(a2); if (l0) part[2 * ldp + o] = r; }
  if (M > 3) { r = sub_group_reduce_add(a3); if (l0) part[3 * ldp + o] = r; }
}
#undef FMA8

// moe_group_par plus the list of active experts: eoff[ne + 1] = count, eoff[ne + 2 + i] = i-th active expert.
__kernel void moe_group_act(__global const uint *ids, uint n, uint ne, __global uint *eoff, __global uint *elist) {
  // one work-group of ne threads (ne <= 1024): thread e counts expert e's pairs; exclusive scans give the offsets
  // and the active slot (same offsets / pair order as moe_group_par)
  const uint e = get_local_id(0);
  uint c = 0;
  if (e < ne)
    for (uint p = 0; p < n; p++) c += ids[p] == e;
  const uint off = work_group_scan_exclusive_add(c);
  const uint slot = work_group_scan_exclusive_add((uint)(c > 0));
  if (e < ne) {
    eoff[e] = off;
    if (c) eoff[ne + 2 + slot] = e;
    if (e == ne - 1) {
      eoff[ne] = off + c;
      eoff[ne + 1] = slot + (c > 0);
    }
    uint w = off;
    for (uint p = 0; p < n; p++)
      if (ids[p] == e) elist[w++] = p;
  }
}

// moe_gate_up_g over the active experts only (sub-group (slot a, row r), slot a < active count), at most 4 pairs
// per expert (M <= 4 tokens, distinct experts per token); each weight word is decoded once for all pairs. Same
// per-pair arithmetic as moe_gate_up_g (bitwise equal).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_g4(__global const uint *W, __global const uchar *S, __global const uint *eoff,
                             __global const uint *elist, uint k, __global const ushort *x, uint ldx, __global ushort *hh,
                             uint I, uint K, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint a = sgid / I, r = sgid % I;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const ulong base = (ulong)e * 2 * I;
  const uint kw = K / 4, lane = get_sub_group_local_id();
  __global const uchar *sg_ = S + (base + r) * (K / 32);
  __global const uchar *su_ = S + (base + I + r) * (K / 32);
  __global const ushort *x0 = x + (ulong)(elist[c0] / k) * ldx;
  __global const ushort *x1 = x + (ulong)(elist[c0 + min(np - 1, 1u)] / k) * ldx;
  __global const ushort *x2 = x + (ulong)(elist[c0 + min(np - 1, 2u)] / k) * ldx;
  __global const ushort *x3 = x + (ulong)(elist[c0 + min(np - 1, 3u)] / k) * ldx;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  for (uint u = 0; u < kw; u += 128) {
    const uint8 wg = intel_sub_group_block_read8(W + (base + r) * kw + u);
    const uint8 wu = intel_sub_group_block_read8(W + (base + I + r) * kw + u);
    const uint b = u + lane;
#define STEP(J, G, U)                                                                                          \
  {                                                                                                            \
    const uint q = b + 16 * (J);                                                                               \
    const float4 dg = fp8x4(G), du = fp8x4(U);                                                                 \
    const float sgv = e8m0_x256(sg_[q / 8]), suv = e8m0_x256(su_[q / 8]);                                      \
    { const float4 xv = bf4(x0 + 4 * q); g0 = fma(dot(dg, xv), sgv, g0); v0 = fma(dot(du, xv), suv, v0); }     \
    if (np > 1) { const float4 xv = bf4(x1 + 4 * q); g1 = fma(dot(dg, xv), sgv, g1); v1 = fma(dot(du, xv), suv, v1); } \
    if (np > 2) { const float4 xv = bf4(x2 + 4 * q); g2 = fma(dot(dg, xv), sgv, g2); v2 = fma(dot(du, xv), suv, v2); } \
    if (np > 3) { const float4 xv = bf4(x3 + 4 * q); g3 = fma(dot(dg, xv), sgv, g3); v3 = fma(dot(du, xv), suv, v3); } \
  }
    STEP(0, wg.s0, wu.s0) STEP(1, wg.s1, wu.s1) STEP(2, wg.s2, wu.s2) STEP(3, wg.s3, wu.s3)
    STEP(4, wg.s4, wu.s4) STEP(5, wg.s5, wu.s5) STEP(6, wg.s6, wu.s6) STEP(7, wg.s7, wu.s7)
#undef STEP
  }
#define OUT(J, G, V)                                                                                           \
  {                                                                                                            \
    const float g = sub_group_reduce_add(G), v = sub_group_reduce_add(V);                                      \
    if (lane == 0) hh[(ulong)elist[c0 + (J)] * I + r] = to_bf(rbf(silu_f(rbf(g))) * rbf(v));                   \
  }
  OUT(0, g0, v0)
  if (np > 1) OUT(1, g1, v1)
  if (np > 2) OUT(2, g2, v2)
  if (np > 3) OUT(3, g3, v3)
#undef OUT
}

// moe_down_g over the active experts (sub-group (slot a, rows r0 .. r0 + rps)), each weight row read and decoded
// once for the expert's (<= 4) pairs. Same per-pair arithmetic as moe_down_g (bitwise equal).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_g4(__global const uint *W, __global const uchar *S, __global const uint *eoff,
                          __global const uint *elist, __global const ushort *hh, __global const ushort *wts,
                          __global ushort *y, uint H, uint I, uint rps, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = H / rps;
  const uint a = sgid / per, r0 = (sgid % per) * rps;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const uint lane = get_sub_group_local_id();
  const uint p0 = elist[c0], p1 = elist[c0 + min(np - 1, 1u)], p2 = elist[c0 + min(np - 1, 2u)], p3 = elist[c0 + min(np - 1, 3u)];
  __global const ushort *h0 = hh + (ulong)p0 * I, *h1 = hh + (ulong)p1 * I, *h2 = hh + (ulong)p2 * I, *h3 = hh + (ulong)p3 * I;
  for (uint rr = 0; rr < rps; rr++) {
    const ulong row = (ulong)e * H + r0 + rr;
    const uint8 w = intel_sub_group_block_read8(W + row * (I / 4));
    __global const uchar *srow = S + row * (I / 32);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#define STEP(J, WJ)                                                                                            \
  {                                                                                                            \
    const uint q = 16 * (J) + lane;                                                                            \
    const float4 d = fp8x4(WJ);                                                                                \
    const float sc = e8m0_x256(srow[q / 8]);                                                                   \
    a0 = fma(dot(d, bf4(h0 + 4 * q)), sc, a0);                                                                 \
    if (np > 1) a1 = fma(dot(d, bf4(h1 + 4 * q)), sc, a1);                                                     \
    if (np > 2) a2 = fma(dot(d, bf4(h2 + 4 * q)), sc, a2);                                                     \
    if (np > 3) a3 = fma(dot(d, bf4(h3 + 4 * q)), sc, a3);                                                     \
  }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3) STEP(4, w.s4) STEP(5, w.s5) STEP(6, w.s6) STEP(7, w.s7)
#undef STEP
    float r = sub_group_reduce_add(a0);
    if (lane == 0) y[(ulong)p0 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p0]));
    if (np > 1) { r = sub_group_reduce_add(a1); if (lane == 0) y[(ulong)p1 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p1])); }
    if (np > 2) { r = sub_group_reduce_add(a2); if (lane == 0) y[(ulong)p2 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p2])); }
    if (np > 3) { r = sub_group_reduce_add(a3); if (lane == 0) y[(ulong)p3 * H + r0 + rr] = to_bf(rbf(r) * bf(wts[p3])); }
  }
}

// gdn_conv_snap_m + gdn_conv_state_m in one launch (verify): thread c writes channel c's snapshots (reading the
// start state) and then its new state (in place only on its own channel, after the reads).
__kernel void gdn_conv_snap_state_m(__global const ushort *g, uint ldg, __global ushort *cstate, uint C,
                                    __global const Ctl *ctl, __global ushort *snap, uint nsnap, uint M) {
  const uint c = get_global_id(0);
  if (c >= C) return;
  __global const ushort *A = cstate + (ulong)(ctl[0].pos & 1u) * 3 * C;
  for (uint a = 0; a < nsnap; a++)
    for (uint j = 0; j < 3; j++) snap[((ulong)a * 3 + j) * C + c] = conv_x(g, ldg, A, C, (int)a - 2 + (int)j, c);
  __global ushort *B = cstate + (ulong)((ctl[M - 1].pos + 1u) & 1u) * 3 * C;
  ushort v[3];
  for (uint j = 0; j < 3; j++) v[j] = conv_x(g, ldg, A, C, (int)M - 3 + (int)j, c);
  for (uint j = 0; j < 3; j++) B[(ulong)j * C + c] = v[j];
}

// ---------------------------------------------------------------------------------------------------------
// P8 verify with 5..8 rows (prompt-lookup drafts): the <= 4 row kernels widened to 8 scalar accumulators / pairs
// (generated; same per-row arithmetic, bitwise equal). Separate kernels so the <= 4 row ones keep their registers.
#define FMA8(A, XR)                                                                                            \
  {                                                                                                            \
    const ushort8 xv = intel_sub_group_block_read_us8(XR);                                                     \
    A = fma(bf(wv.s0), bf(xv.s0), A); A = fma(bf(wv.s1), bf(xv.s1), A); A = fma(bf(wv.s2), bf(xv.s2), A);      \
    A = fma(bf(wv.s3), bf(xv.s3), A); A = fma(bf(wv.s4), bf(xv.s4), A); A = fma(bf(wv.s5), bf(xv.s5), A);      \
    A = fma(bf(wv.s6), bf(xv.s6), A); A = fma(bf(wv.s7), bf(xv.s7), A);                                        \
  }
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_bf16_m8(__global const ushort *W, __global const ushort *X, __global ushort *Y, uint N, uint K,
                           uint M, uint ldx, uint ldy) {
  const uint n = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (n >= N) return;
#ifdef WQ4A
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  q4a_dot_m(q4a_row(W, n, K), K, X, ldx, M, 0, K, acc);
  float a0 = acc[0];
  float a1 = acc[1];
  float a2 = acc[2];
  float a3 = acc[3];
  float a4 = acc[4];
  float a5 = acc[5];
  float a6 = acc[6];
  float a7 = acc[7];
#else
  __global const ushort *w = W + (ulong)n * K;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint k = 0; k < K; k += 128) {
    const ushort8 wv = intel_sub_group_block_read_us8(w + k);
    FMA8(a0, X + k)
    if (M > 1) FMA8(a1, X + 1 * ldx + k)
    if (M > 2) FMA8(a2, X + 2 * ldx + k)
    if (M > 3) FMA8(a3, X + 3 * ldx + k)
    if (M > 4) FMA8(a4, X + 4 * ldx + k)
    if (M > 5) FMA8(a5, X + 5 * ldx + k)
    if (M > 6) FMA8(a6, X + 6 * ldx + k)
    if (M > 7) FMA8(a7, X + 7 * ldx + k)
  }
#endif
  const bool l0 = get_sub_group_local_id() == 0;
  float r;
  if (M > 0) { r = sub_group_reduce_add(a0); if (l0) Y[0 * ldy + n] = to_bf(r); }
  if (M > 1) { r = sub_group_reduce_add(a1); if (l0) Y[1 * ldy + n] = to_bf(r); }
  if (M > 2) { r = sub_group_reduce_add(a2); if (l0) Y[2 * ldy + n] = to_bf(r); }
  if (M > 3) { r = sub_group_reduce_add(a3); if (l0) Y[3 * ldy + n] = to_bf(r); }
  if (M > 4) { r = sub_group_reduce_add(a4); if (l0) Y[4 * ldy + n] = to_bf(r); }
  if (M > 5) { r = sub_group_reduce_add(a5); if (l0) Y[5 * ldy + n] = to_bf(r); }
  if (M > 6) { r = sub_group_reduce_add(a6); if (l0) Y[6 * ldy + n] = to_bf(r); }
  if (M > 7) { r = sub_group_reduce_add(a7); if (l0) Y[7 * ldy + n] = to_bf(r); }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_bf16_sk_m8(__global const ushort *W, __global const ushort *X, __global float *part, uint N, uint K,
                              uint S, uint NR, uint M, uint ldx, uint ldp) {
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (sg >= NR * S) return;
  const uint n = sg % NR, s = sg / NR;
  const uint kl = K / S, k0 = s * kl;
#ifdef WQ4A
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  q4a_dot_m(q4a_row(W, n, K), K, X, ldx, M, k0, k0 + kl, acc);
  float a0 = acc[0];
  float a1 = acc[1];
  float a2 = acc[2];
  float a3 = acc[3];
  float a4 = acc[4];
  float a5 = acc[5];
  float a6 = acc[6];
  float a7 = acc[7];
#else
  __global const ushort *w = W + (ulong)n * K;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint k = k0; k < k0 + kl; k += 128) {
    const ushort8 wv = intel_sub_group_block_read_us8(w + k);
    FMA8(a0, X + k)
    if (M > 1) FMA8(a1, X + 1 * ldx + k)
    if (M > 2) FMA8(a2, X + 2 * ldx + k)
    if (M > 3) FMA8(a3, X + 3 * ldx + k)
    if (M > 4) FMA8(a4, X + 4 * ldx + k)
    if (M > 5) FMA8(a5, X + 5 * ldx + k)
    if (M > 6) FMA8(a6, X + 6 * ldx + k)
    if (M > 7) FMA8(a7, X + 7 * ldx + k)
  }
#endif
  const bool l0 = get_sub_group_local_id() == 0;
  const ulong o = (ulong)s * N + n;
  float r;
  if (M > 0) { r = sub_group_reduce_add(a0); if (l0) part[0 * ldp + o] = r; }
  if (M > 1) { r = sub_group_reduce_add(a1); if (l0) part[1 * ldp + o] = r; }
  if (M > 2) { r = sub_group_reduce_add(a2); if (l0) part[2 * ldp + o] = r; }
  if (M > 3) { r = sub_group_reduce_add(a3); if (l0) part[3 * ldp + o] = r; }
  if (M > 4) { r = sub_group_reduce_add(a4); if (l0) part[4 * ldp + o] = r; }
  if (M > 5) { r = sub_group_reduce_add(a5); if (l0) part[5 * ldp + o] = r; }
  if (M > 6) { r = sub_group_reduce_add(a6); if (l0) part[6 * ldp + o] = r; }
  if (M > 7) { r = sub_group_reduce_add(a7); if (l0) part[7 * ldp + o] = r; }
}
#undef FMA8

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_g8(__global const uint *W, __global const uchar *S, __global const uint *eoff,
                             __global const uint *elist, uint k, __global const ushort *x, uint ldx, __global ushort *hh,
                             uint I, uint K, uint ne) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint a = sgid / I, r = sgid % I;
  if (a >= eoff[ne + 1]) return;
  const uint e = eoff[ne + 2 + a];
  const uint c0 = eoff[e], np = eoff[e + 1] - c0;
  const ulong base = (ulong)e * 2 * I;
  const uint kw = K / 4, lane = get_sub_group_local_id();
  __global const uchar *sg_ = S + (base + r) * (K / 32);
  __global const uchar *su_ = S + (base + I + r) * (K / 32);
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
    const uint8 wg = intel_sub_group_block_read8(W + (base + r) * kw + u);
    const uint8 wu = intel_sub_group_block_read8(W + (base + I + r) * kw + u);
    const uint b = u + lane;
#define STEP(J, G, U) \
  { \
    const uint q = b + 16 * (J); \
    const float4 dg = fp8x4(G), du = fp8x4(U); \
    const float sgv = e8m0_x256(sg_[q / 8]), suv = e8m0_x256(su_[q / 8]); \
    if (np > 0) { const float4 xv = bf4(x0 + 4 * q); g0 = fma(dot(dg, xv), sgv, g0); v0 = fma(dot(du, xv), suv, v0); } \
    if (np > 1) { const float4 xv = bf4(x1 + 4 * q); g1 = fma(dot(dg, xv), sgv, g1); v1 = fma(dot(du, xv), suv, v1); } \
    if (np > 2) { const float4 xv = bf4(x2 + 4 * q); g2 = fma(dot(dg, xv), sgv, g2); v2 = fma(dot(du, xv), suv, v2); } \
    if (np > 3) { const float4 xv = bf4(x3 + 4 * q); g3 = fma(dot(dg, xv), sgv, g3); v3 = fma(dot(du, xv), suv, v3); } \
    if (np > 4) { const float4 xv = bf4(x4 + 4 * q); g4 = fma(dot(dg, xv), sgv, g4); v4 = fma(dot(du, xv), suv, v4); } \
    if (np > 5) { const float4 xv = bf4(x5 + 4 * q); g5 = fma(dot(dg, xv), sgv, g5); v5 = fma(dot(du, xv), suv, v5); } \
    if (np > 6) { const float4 xv = bf4(x6 + 4 * q); g6 = fma(dot(dg, xv), sgv, g6); v6 = fma(dot(du, xv), suv, v6); } \
    if (np > 7) { const float4 xv = bf4(x7 + 4 * q); g7 = fma(dot(dg, xv), sgv, g7); v7 = fma(dot(du, xv), suv, v7); } \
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
__kernel void moe_down_g8(__global const uint *W, __global const uchar *S, __global const uint *eoff,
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
  __global const ushort *h0 = hh + (ulong)p0 * I;
  const uint p1 = elist[c0 + min(np - 1, 1u)];
  __global const ushort *h1 = hh + (ulong)p1 * I;
  const uint p2 = elist[c0 + min(np - 1, 2u)];
  __global const ushort *h2 = hh + (ulong)p2 * I;
  const uint p3 = elist[c0 + min(np - 1, 3u)];
  __global const ushort *h3 = hh + (ulong)p3 * I;
  const uint p4 = elist[c0 + min(np - 1, 4u)];
  __global const ushort *h4 = hh + (ulong)p4 * I;
  const uint p5 = elist[c0 + min(np - 1, 5u)];
  __global const ushort *h5 = hh + (ulong)p5 * I;
  const uint p6 = elist[c0 + min(np - 1, 6u)];
  __global const ushort *h6 = hh + (ulong)p6 * I;
  const uint p7 = elist[c0 + min(np - 1, 7u)];
  __global const ushort *h7 = hh + (ulong)p7 * I;
  for (uint rr = 0; rr < rps; rr++) {
    const ulong row = (ulong)e * H + r0 + rr;
    const uint8 w = intel_sub_group_block_read8(W + row * (I / 4));
    __global const uchar *srow = S + row * (I / 32);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#define STEP(J, WJ) \
  { \
    const uint q = 16 * (J) + lane; \
    const float4 d = fp8x4(WJ); \
    const float sc = e8m0_x256(srow[q / 8]); \
    if (np > 0) a0 = fma(dot(d, bf4(h0 + 4 * q)), sc, a0); \
    if (np > 1) a1 = fma(dot(d, bf4(h1 + 4 * q)), sc, a1); \
    if (np > 2) a2 = fma(dot(d, bf4(h2 + 4 * q)), sc, a2); \
    if (np > 3) a3 = fma(dot(d, bf4(h3 + 4 * q)), sc, a3); \
    if (np > 4) a4 = fma(dot(d, bf4(h4 + 4 * q)), sc, a4); \
    if (np > 5) a5 = fma(dot(d, bf4(h5 + 4 * q)), sc, a5); \
    if (np > 6) a6 = fma(dot(d, bf4(h6 + 4 * q)), sc, a6); \
    if (np > 7) a7 = fma(dot(d, bf4(h7 + 4 * q)), sc, a7); \
  }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3) STEP(4, w.s4) STEP(5, w.s5) STEP(6, w.s6) STEP(7, w.s7)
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

// P7: image tokens' embeddings: rows t with vrow[t] != ~0 take the vision tower's row vrow[t] in every stream
// (transformers: inputs_embeds.masked_scatter(image_mask, image_embeds)).
__kernel void embed_media_m(__global ushort *R, uint ldr, __global const ushort *src, __global const uint *vrow, uint ldv,
                            uint H, uint hc, uint M) {
  const uint gi = get_global_id(0);
  if (gi >= H * M) return;
  const uint t = gi / H, i = gi % H;
  const uint r = vrow[(ulong)t * ldv];
  if (r == 0xffffffffu) return;
  const ushort v = src[(ulong)r * H + i];
  for (uint s = 0; s < hc; s++) R[(ulong)t * ldr + s * H + i] = v;
}
