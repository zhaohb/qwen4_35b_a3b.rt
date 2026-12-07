// Qwen4 vision tower kernels (P7), own module. transformers 5.26 Qwen4MoeVisionModel in bf16: every op's output is
// a bf16 tensor, arithmetic in fp32. The linear layers run on the prefill module's DPAS GEMM with fp32 output
// (split-K kernel, one slice); v_linear_out adds the bias, applies the activation / residual and rounds once.
#include "q4common.h"

#define ACT_NONE 0u
#define ACT_GELU_TANH 1u
#define ACT_GELU_ERF 2u

inline float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
inline float gelu_erf(float x) { return 0.5f * x * (1.0f + erf(x * 0.7071067811865476f)); }

// out[t][n] = bf16(act(bf16(part[t][n] + b[n]))) (+ residual: out = bf16(res + that)). part: fp32 GEMM output
// (row stride ldp), out / res: bf16 (row stride ldo; res may alias out).
__kernel void v_linear_out(__global const float *part, uint ldp, __global const ushort *b, __global ushort *out,
                           uint ldo, __global const ushort *res, uint N, uint T, uint act) {
  const ulong gi = get_global_id(0);
  if (gi >= (ulong)N * T) return;
  const uint t = gi / N, n = gi % N;
  float y = rbf(part[(ulong)t * ldp + n] + bf(b[n]));
  if (act == ACT_GELU_TANH) y = rbf(gelu_tanh(y));
  else if (act == ACT_GELU_ERF) y = rbf(gelu_erf(y));
  if (res) y = rbf(bf(res[(ulong)t * ldo + n]) + y);
  out[(ulong)t * ldo + n] = to_bf(y);
}

// LayerNorm over D per row (fp32 statistics, biased variance), bf16 out. One work-group per row.
__kernel void v_layernorm(__global const ushort *x, uint ldx, __global const ushort *w, __global const ushort *b,
                          __global ushort *y, uint ldy, uint D, float eps) {
  const uint r = get_group_id(0), t = get_local_id(0), nt = get_local_size(0);
  x += (ulong)r * ldx;
  y += (ulong)r * ldy;
  float s = 0.0f;
  for (uint i = t; i < D; i += nt) s += bf(x[i]);
  const float mean = work_group_reduce_add(s) / (float)D;
  float v = 0.0f;
  for (uint i = t; i < D; i += nt) {
    const float d = bf(x[i]) - mean;
    v = fma(d, d, v);
  }
  const float rstd = rsqrt(work_group_reduce_add(v) / (float)D + eps);
  for (uint i = t; i < D; i += nt) y[i] = to_bf((bf(x[i]) - mean) * rstd * bf(w[i]) + bf(b[i]));
}

// h[t][c] = bf16(h + bf16(sum_j bf16(pos[idx_j]) w_j)): the bilinearly resampled learned position table.
__kernel void v_pos_add(__global ushort *h, __global const ushort *pos, __global const uint *idx, __global const float *wts,
                        uint D, uint T) {
  const ulong gi = get_global_id(0);
  if (gi >= (ulong)D * T) return;
  const uint t = gi / D, c = gi % D;
  float s = 0.0f;
  for (uint j = 0; j < 4; j++) s += bf(pos[(ulong)idx[4 * t + j] * D + c]) * wts[4 * t + j];
  h[(ulong)t * D + c] = to_bf(bf(h[(ulong)t * D + c]) + rbf(s));
}

// q / k / v of the fused qkv rows ([T][3][H][hd]) to [H][T][hd]; q and k rotated (axial RoPE, rotate_half, fp32,
// cos / sin per patch [T][hd]) and rounded to bf16.
__kernel void v_rope_split(__global const ushort *qkv, __global const float *cs, __global const float *sn,
                           __global ushort *q, __global ushort *k, __global ushort *v, uint H, uint hd, uint T) {
  const ulong gi = get_global_id(0);
  if (gi >= (ulong)T * H * hd) return;
  const uint t = gi / (H * hd), r = gi % (H * hd), h = r / hd, d = r % hd;
  __global const ushort *row = qkv + (ulong)t * 3 * H * hd;
  const uint half_ = hd / 2;
  const float c = cs[(ulong)t * hd + d], s = sn[(ulong)t * hd + d];
  const uint dp = d < half_ ? d + half_ : d - half_;
  const float sg = d < half_ ? -1.0f : 1.0f;
  const ulong o = ((ulong)h * T + t) * hd + d;
  const float xq = bf(row[h * hd + d]), xq2 = bf(row[h * hd + dp]);
  const float xk = bf(row[H * hd + h * hd + d]), xk2 = bf(row[H * hd + h * hd + dp]);
  q[o] = to_bf(xq * c + sg * xq2 * s);
  k[o] = to_bf(xk * c + sg * xk2 * s);
  v[o] = row[2 * H * hd + h * hd + d];
}

// Bidirectional attention of one (head, query) per work-group over the T keys of its image (eager semantics:
// s = bf16(bf16(q.k) * scale), p = bf16(softmax_fp32(s)), out = bf16(sum p v)). Pass 1: max and sum per thread
// strip, reduced; pass 2: p v with the bf16 p. hd == VHD (72, compile-time so the accumulators stay in
// registers). Work-group of 64. Output rows [T][H * hd].
#define VHD 72
__kernel void v_attn(__global const ushort *q, __global const ushort *k, __global const ushort *v, __global ushort *out,
                     uint H, uint hd, uint T, float scale) {
  const uint h = get_group_id(0) % H, t = get_group_id(0) / H;
  const uint l = get_local_id(0), nl = get_local_size(0);
  __local float qs[VHD];
  __local float acc[64][VHD + 1];
  __global const ushort *kh = k + (ulong)h * T * hd, *vh = v + (ulong)h * T * hd;
  for (uint d = l; d < hd; d += nl) qs[d] = bf(q[((ulong)h * T + t) * hd + d]);
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = -INFINITY;
  for (uint c = l; c < T; c += nl) {
    float a = 0.0f;
    for (uint d = 0; d < VHD; d++) a = fma(qs[d], bf(kh[(ulong)c * VHD + d]), a);
    mx = fmax(mx, rbf(rbf(a) * scale));
  }
  mx = work_group_reduce_max(mx);
  float sum = 0.0f;
  for (uint c = l; c < T; c += nl) {
    float a = 0.0f;
    for (uint d = 0; d < VHD; d++) a = fma(qs[d], bf(kh[(ulong)c * VHD + d]), a);
    sum += exp(rbf(rbf(a) * scale) - mx);
  }
  sum = work_group_reduce_add(sum);
  float o[VHD];
  for (uint d = 0; d < VHD; d++) o[d] = 0.0f;
  for (uint c = l; c < T; c += nl) {
    float a = 0.0f;
    for (uint d = 0; d < VHD; d++) a = fma(qs[d], bf(kh[(ulong)c * VHD + d]), a);
    const float p = rbf(exp(rbf(rbf(a) * scale) - mx) / sum);
    for (uint d = 0; d < VHD; d++) o[d] = fma(p, bf(vh[(ulong)c * VHD + d]), o[d]);
  }
  for (uint d = 0; d < VHD; d++) acc[l][d] = o[d];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint d = l; d < hd; d += nl) {
    float s = 0.0f;
    for (uint j = 0; j < nl; j++) s += acc[j][d];
    out[(ulong)t * H * hd + h * hd + d] = to_bf(s);
  }
}

// Vision attention on DPAS (bf16): one sub-group per (head, 8 queries); the 8 queries are the DPAS M, keys in blocks
// of 16 (N), head dim 72 padded to 80 (5 k16 steps, the pad zero). Same rounding points as v_attn: s = bf16(bf16(q.k)
// * scale), p = bf16(exp(s - max) / sum) (max / sum online in pass 1), out = bf16(sum p v) (pass 2 recomputes S).
#define VQ 8
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void v_attn_dpas(__global const ushort *q, __global const ushort *k, __global const ushort *v, __global ushort *out,
                          uint H, uint T, float scale) {
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint nqb = (T + VQ - 1) / VQ;
  if (sg >= H * nqb) return;
  const uint h = sg / nqb, q0 = (sg % nqb) * VQ;
  const uint lane = get_sub_group_local_id();
  __global const ushort *qh = q + (ulong)h * T * VHD, *kh = k + (ulong)h * T * VHD, *vh = v + (ulong)h * T * VHD;
  // A operands of the 5 d-steps: row m = query q0 + m, column = dim 16 ds + lane
  short8 qa[5];
  for (uint ds = 0; ds < 5; ds++)
    for (uint m = 0; m < VQ; m++) {
      const uint d = 16 * ds + lane, t = q0 + m;
      qa[ds][m] = (d < VHD && t < T) ? (short)qh[(ulong)t * VHD + d] : (short)0;
    }
  float mx[VQ], sm[VQ];
  for (uint m = 0; m < VQ; m++) { mx[m] = -INFINITY; sm[m] = 0.0f; }
  // pass 1: S per key block, online max / sum
  for (uint c0 = 0; c0 < T; c0 += 16) {
    const uint cell = min(c0 + lane, T - 1);
    __global const ushort *kr = kh + (ulong)cell * VHD;
    float8 acc = (float8)0.0f;
    for (uint ds = 0; ds < 5; ds++) {
      int8 b;
      for (uint j = 0; j < 8; j++) {
        const uint d = 16 * ds + 2 * j;
        const uint lo = d < VHD ? kr[d] : 0, hi = d + 1 < VHD ? kr[d + 1] : 0;
        b[j] = (int)(lo | (hi << 16));
      }
      acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[ds], b, acc);
    }
    float r[8];
    vstore8(acc, 0, r);
    const bool valid = c0 + lane < T;
    for (uint m = 0; m < VQ; m++) {
      const float s = valid ? rbf(rbf(r[m]) * scale) : -INFINITY;
      const float bm = sub_group_reduce_max(s);
      const float nm = fmax(mx[m], bm);
      const float e = valid ? exp(s - nm) : 0.0f;
      sm[m] = sm[m] * exp(mx[m] - nm) + sub_group_reduce_add(e);
      mx[m] = nm;
    }
  }
  // pass 2: P V
  float8 o[5];
  for (uint dt = 0; dt < 5; dt++) o[dt] = (float8)0.0f;
  for (uint c0 = 0; c0 < T; c0 += 16) {
    const uint cell = min(c0 + lane, T - 1);
    __global const ushort *kr = kh + (ulong)cell * VHD;
    float8 acc = (float8)0.0f;
    for (uint ds = 0; ds < 5; ds++) {
      int8 b;
      for (uint j = 0; j < 8; j++) {
        const uint d = 16 * ds + 2 * j;
        const uint lo = d < VHD ? kr[d] : 0, hi = d + 1 < VHD ? kr[d + 1] : 0;
        b[j] = (int)(lo | (hi << 16));
      }
      acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[ds], b, acc);
    }
    float r[8];
    vstore8(acc, 0, r);
    const bool valid = c0 + lane < T;
    short8 pa;  // A: row m = query, column = key lane
    for (uint m = 0; m < VQ; m++) pa[m] = valid ? (short)to_bf(rbf(exp(rbf(rbf(r[m]) * scale) - mx[m]) / sm[m])) : (short)0;
    for (uint dt = 0; dt < 5; dt++) {
      const uint d = 16 * dt + lane;
      int8 b;  // B: column = dim lane, k = keys 2j, 2j + 1
      for (uint j = 0; j < 8; j++) {
        const uint c1 = min(c0 + 2 * j, T - 1), c2 = min(c0 + 2 * j + 1, T - 1);
        const uint lo = (d < VHD && c0 + 2 * j < T) ? vh[(ulong)c1 * VHD + d] : 0;
        const uint hi = (d < VHD && c0 + 2 * j + 1 < T) ? vh[(ulong)c2 * VHD + d] : 0;
        b[j] = (int)(lo | (hi << 16));
      }
      o[dt] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa, b, o[dt]);
    }
  }
  for (uint dt = 0; dt < 5; dt++) {
    const uint d = 16 * dt + lane;
    float r[8];
    vstore8(o[dt], 0, r);
    for (uint m = 0; m < VQ; m++)
      if (d < VHD && q0 + m < T) out[(ulong)(q0 + m) * H * VHD + h * VHD + d] = to_bf(r[m]);
  }
}
