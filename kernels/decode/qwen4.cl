// Qwen4-35B-A3B decode kernels, M = 1, eager correctness version (plan P2).
// Every op follows transformers' modeling_qwen4_moe in what it computes and where it rounds to bf16
// (activations are bf16 tensors there); arithmetic is fp32. Speed comes in P3 (fusion, split-K, replay).
#include "q4common.h"
#ifndef MOE_DOWN_AHEAD
#define MOE_DOWN_AHEAD 0
#endif
#ifndef UPMIX_AHEAD
#define UPMIX_AHEAD 0
#endif
#ifndef GEMV_UNROLL
#define GEMV_UNROLL 1
#endif

#define SG 16

#ifdef WQ4A
#include "q4a.h"

// PLE n-gram rows of int8 with one fp16 scale per row (staged rows h = rows[h]).
__kernel void ple_gather_i8(__global const uchar *table, __global const uchar *scales, __global const ulong *rows,
                            __global ushort *emb, uint width) {
  const uint i = get_global_id(0);
  const uint h = i / width, d = i % width;
  const ulong r = rows[h];
  emb[i] = to_bf((float)as_char(table[r * width + d]) * vload_half(r, (__global const half *)scales));
}
#endif

// ---------------------------------------------------------------------------------------------------------
// Embedding: the 4 hyper-connection streams start as copies of the token's embedding row.
__kernel void embed(__global const ushort *emb, __global ushort *R, uint H, uint hc, __global const Ctl *ctl) {
  const uint i = get_global_id(0);
  if (i >= H) return;
  const ushort v = emb[(ulong)ctl->token * H + i];
  for (uint s = 0; s < hc; s++) R[s * H + i] = v;
}

// ---------------------------------------------------------------------------------------------------------
// y[n] = bf16(sum_k W[n][k] x[k]); W BF16 [N][K] row-major, one sub-group per row, K % 128 == 0.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemv_bf16(__global const ushort *W, __global const ushort *x, __global ushort *y, uint N, uint K) {
  const uint n = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (n >= N) return;
#ifdef WQ4A
  float acc = q4a_dot(q4a_row(W, n, K), K, x, 0, K);
#else
  __global const ushort *w = W + (ulong)n * K;
  float acc = 0.0f;
  __attribute__((opencl_unroll_hint(GEMV_UNROLL)))
  for (uint k = 0; k < K; k += 128) {
    const ushort8 xv = intel_sub_group_block_read_us8(x + k);
    const ushort8 wv = intel_sub_group_block_read_us8(w + k);
    acc = fma(bf(wv.s0), bf(xv.s0), acc);
    acc = fma(bf(wv.s1), bf(xv.s1), acc);
    acc = fma(bf(wv.s2), bf(xv.s2), acc);
    acc = fma(bf(wv.s3), bf(xv.s3), acc);
    acc = fma(bf(wv.s4), bf(xv.s4), acc);
    acc = fma(bf(wv.s5), bf(xv.s5), acc);
    acc = fma(bf(wv.s6), bf(xv.s6), acc);
    acc = fma(bf(wv.s7), bf(xv.s7), acc);
  }
#endif
  acc = sub_group_reduce_add(acc);
  if (get_sub_group_local_id() == 0) y[n] = to_bf(acc);
}

// ---------------------------------------------------------------------------------------------------------
// RMSNorm over groups of `group` elements, one work-group per group (Qwen4MoeTextRMSNorm, fp32 inside):
// y = bf16(x * rsqrt(mean(x^2) + eps) * (1 + w)). w_shared: one weight vector for every group (per-head
// q/k norms) instead of one weight per element of the whole tensor (hyper-connection norms).
__kernel void rmsnorm(__global const ushort *x, __global const ushort *w, __global ushort *y, uint group, float eps,
                      uint w_shared) {
  const uint g = get_group_id(0);
  const uint t = get_local_id(0);
  const ulong base = (ulong)g * group;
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

// ---------------------------------------------------------------------------------------------------------
// Hyper-connections (Qwen4MoeTextGatedResidual). n = hc_norm(R) and the low-rank products come from the
// generic kernels; these kernels do the element-wise parts with the reference's bf16 roundings.
// t = W_down n (bf16) -> s = silu(t / hc)
__kernel void hc_down_act(__global ushort *t, uint lr, float hc) {
  const uint i = get_global_id(0);
  if (i >= lr) return;
  const float a = rbf(bf(t[i]) / hc);
  t[i] = to_bf(silu_f(a));
}

// u = W_up s (bf16 [hc*H]); mixed[i] = mean_s(sigmoid(u[s,i]) * n[s,i]); inj[s] = 2 sigmoid(inj_raw[s] / hc).
__kernel void hc_mix(__global const ushort *u, __global const ushort *n, __global ushort *mixed,
                     __global const ushort *inj_raw, __global ushort *inj, uint H, uint hc) {
  const uint i = get_global_id(0);
  if (i < hc && inj_raw) {
    const float a = rbf(bf(inj_raw[i]) / (float)hc);
    inj[i] = to_bf(2.0f * rbf(sigmoid_f(a)));
  }
  if (i >= H) return;
  float acc = 0.0f;
  for (uint s = 0; s < hc; s++) {
    const float g = rbf(sigmoid_f(bf(u[s * H + i])));
    acc += rbf(g * bf(n[s * H + i]));
  }
  mixed[i] = to_bf(acc / (float)hc);
}

// R[s,i] = R[s,i] + o[i] * inj[s]
__kernel void hc_inject(__global ushort *R, __global const ushort *o, __global const ushort *inj, uint H, uint hc) {
  const uint i = get_global_id(0);
  if (i >= H) return;
  const float ov = bf(o[i]);
  for (uint s = 0; s < hc; s++) {
    const float add = rbf(ov * bf(inj[s]));
    R[s * H + i] = to_bf(bf(R[s * H + i]) + add);
  }
}

// ---------------------------------------------------------------------------------------------------------
// Gated DeltaNet.
// Causal depthwise conv (kernel 4) + SiLU over the qkv channels; state = the last 3 inputs (bf16).
__kernel void gdn_conv(__global const ushort *x, __global ushort *state, __global const ushort *w, __global ushort *y,
                       uint C) {
  const uint c = get_global_id(0);
  if (c >= C) return;
  const float x0 = bf(state[c]), x1 = bf(state[C + c]), x2 = bf(state[2 * C + c]), x3 = bf(x[c]);
  float acc = bf(w[c * 4 + 0]) * x0;
  acc = fma(bf(w[c * 4 + 1]), x1, acc);
  acc = fma(bf(w[c * 4 + 2]), x2, acc);
  acc = fma(bf(w[c * 4 + 3]), x3, acc);
  y[c] = to_bf(silu_f(rbf(acc)));
  state[c] = state[C + c];
  state[C + c] = state[2 * C + c];
  state[2 * C + c] = x[c];
}

// Recurrent gated delta rule for one token; one work-group of 128 per value head, lane j owns column j of the
// fp32 state S[h][k][j]. Value head h uses key head h / (nv / nk) (repeat_interleave).
__kernel void gdn_recur(__global const ushort *qkv, __global const ushort *bb, __global const ushort *aa,
                        __global const ushort *A_log, __global const ushort *dt_bias, __global float *S,
                        __global ushort *o, uint nk, uint nv) {
  const uint h = get_group_id(0);
  const uint j = get_local_id(0);  // 0..127
  const uint kh = h / (nv / nk);
  const uint D = 128;
  __local float qn[128], kn[128];
  const float q = bf(qkv[kh * D + j]);
  const float k = bf(qkv[nk * D + kh * D + j]);
  const float v = bf(qkv[2 * nk * D + h * D + j]);
  const float qq = work_group_reduce_add(q * q);
  const float kk = work_group_reduce_add(k * k);
  qn[j] = q * rsqrt(qq + 1e-6f) / sqrt(128.0f);
  kn[j] = k * rsqrt(kk + 1e-6f);
  barrier(CLK_LOCAL_MEM_FENCE);
  const float beta = rbf(sigmoid_f(bf(bb[h])));
  const float av = bf(aa[h]) + bf(dt_bias[h]);
  const float sp = av > 20.0f ? av : log1p(exp(av));
  const float g = -exp(bf(A_log[h])) * sp;
  const float decay = exp(g);
  __global float *Sh = S + (ulong)h * D * D;
  float kv = 0.0f;
  for (uint i = 0; i < D; i++) kv = fma(Sh[i * D + j] * decay, kn[i], kv);
  const float delta = (v - kv) * beta;
  float out = 0.0f;
  for (uint i = 0; i < D; i++) {
    const float s = fma(kn[i], delta, Sh[i * D + j] * decay);
    Sh[i * D + j] = s;
    out = fma(s, qn[i], out);
  }
  o[h * D + j] = to_bf(out);
}

// Qwen4MoeTextRMSNormGated per value head: bf16(bf16(w * bf16(x * rsqrt(var + eps))) * sigmoid(z)).
__kernel void gdn_gated_norm(__global const ushort *o, __global const ushort *z, __global const ushort *w,
                             __global ushort *y, float eps) {
  const uint h = get_group_id(0);
  const uint j = get_local_id(0);  // 0..127
  const float x = bf(o[h * 128 + j]);
  const float var = work_group_reduce_add(x * x) / 128.0f;
  const float xn = rbf(x * rsqrt(var + eps));
  const float wx = rbf(bf(w[j]) * xn);
  y[h * 128 + j] = to_bf(wx * sigmoid_f(bf(z[h * 128 + j])));
}

// ---------------------------------------------------------------------------------------------------------
// Attention (Qwen4MoeTextAttention + QSA indexer), one token.
// Partial NeoX RoPE on the first `rot` dims: out = x*cos + rotate_half(x)*sin with bf16 cos/sin and bf16 ops.
inline float rope1(__local const float *x, uint d, uint rot, __global const ushort *cs, __global const ushort *sn) {
  const uint half_ = rot / 2;
  const float c = bf(cs[d]), s = bf(sn[d]);
  const float rot_x = d < half_ ? -x[d + half_] : x[d - half_];
  return rbf(rbf(x[d] * c) + rbf(rot_x * s));
}

// q heads: q = q_norm(qg[h][0:hd]) then RoPE -> qout[h]; gate[h] = qg[h][hd:2hd]. One work-group per head.
__kernel void attn_q_prep(__global const ushort *qg, __global const ushort *qnw, __global ushort *qout,
                          __global ushort *gate, __global const ushort *cs, __global const ushort *sn, uint hd,
                          uint rot, float eps) {
  const uint h = get_group_id(0);
  const uint d = get_local_id(0);  // 0..hd-1
  __local float xs[256];
  const float x = bf(qg[h * 2 * hd + d]);
  gate[h * hd + d] = qg[h * 2 * hd + hd + d];
  const float ss = work_group_reduce_add(x * x);
  xs[d] = rbf(x * rsqrt(ss / (float)hd + eps) * (1.0f + bf(qnw[d])));
  barrier(CLK_LOCAL_MEM_FENCE);
  qout[h * hd + d] = to_bf(d < rot ? rope1(xs, d, rot, cs, sn) : xs[d]);
}

// k heads: k = k_norm(kraw) then RoPE; v as is; both appended to the cache at ctl->pos.
__kernel void attn_kv_prep(__global const ushort *kraw, __global const ushort *vraw, __global const ushort *knw,
                           KVP Kc, KVP Vc, __global const ushort *cs,
                           __global const ushort *sn, uint hd, uint rot, uint nkv, float eps, __global const Ctl *ctl) {
  const uint h = get_group_id(0);
  const uint d = get_local_id(0);
  __local float xs[256], ks[256], vs[256];
  const float x = bf(kraw[h * hd + d]);
  const float ss = work_group_reduce_add(x * x);
  xs[d] = rbf(x * rsqrt(ss / (float)hd + eps) * (1.0f + bf(knw[d])));
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong row = (ulong)ctl->pos * nkv + h;
  ks[d] = rbf(d < rot ? rope1(xs, d, rot, cs, sn) : xs[d]);
  vs[d] = bf(vraw[h * hd + d]);
  barrier(CLK_LOCAL_MEM_FENCE);
  kv_put(Kc, row, hd, ks, d);
  kv_put(Vc, row, hd, vs, d);
}

// Indexer prep: iq heads = q_layernorm + RoPE (rot dims of 128); the raw key is kept; when the token closes a
// block of `ratio`, the block key = k_layernorm(mean of the raw keys) with the RoPE of the block's first
// position. One work-group of 128 per index head, plus one extra group for the key.
__kernel void idx_prep(__global const ushort *qk, __global const ushort *qnw, __global const ushort *knw,
                       __global ushort *iq, __global ushort *ikraw, __global ushort *ikc,
                       __global const ushort *cs, __global const ushort *sn, __global const ushort *cs_blk,
                       __global const ushort *sn_blk, uint nh, uint rot, uint ratio, float eps,
                       __global const Ctl *ctl) {
  const uint h = get_group_id(0);
  const uint d = get_local_id(0);  // 0..127
  const uint D = 128;
  __local float xs[128];
  const uint pos = ctl->pos;
  if (h < nh) {
    const float x = bf(qk[h * D + d]);
    const float ss = work_group_reduce_add(x * x);
    xs[d] = rbf(x * rsqrt(ss / (float)D + eps) * (1.0f + bf(qnw[d])));
    barrier(CLK_LOCAL_MEM_FENCE);
    iq[h * D + d] = to_bf(d < rot ? rope1(xs, d, rot, cs, sn) : xs[d]);
    return;
  }
  ikraw[(ulong)IKR(pos) * D + d] = qk[nh * D + d];
  if (pos % ratio != ratio - 1) return;
  // Block complete: the raw keys of this block are visible to this work-group after the barrier.
  barrier(CLK_GLOBAL_MEM_FENCE);
  float m = 0.0f;
  for (uint t = 0; t < ratio; t++) m += bf(ikraw[(ulong)IKR(pos + 1 - ratio + t) * D + d]);
  const float mean = rbf(m / (float)ratio);
  const float ss = work_group_reduce_add(mean * mean);
  xs[d] = rbf(mean * rsqrt(ss / (float)D + eps) * (1.0f + bf(knw[d])));
  barrier(CLK_LOCAL_MEM_FENCE);
  ikc[(ulong)(pos / ratio) * D + d] = to_bf(d < rot ? rope1(xs, d, rot, cs_blk, sn_blk) : xs[d]);
}

// score[b] = sum_h relu(iq_h . ikc_b) / sqrt(D) for every complete block b < (pos + 1) / ratio.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void idx_score(__global const ushort *iq, __global const ushort *ikc, __global float *score, uint nh,
                        uint ratio, __global const Ctl *ctl) {
  const uint b = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint nb = (ctl->pos + 1) / ratio;
  if (b >= nb) return;
  const uint lane = get_sub_group_local_id();
  float total = 0.0f;
  for (uint h = 0; h < nh; h++) {
    float acc = 0.0f;
    for (uint d = lane; d < 128; d += SG) acc = fma(bf(iq[h * 128 + d]), bf(ikc[(ulong)b * 128 + d]), acc);
    acc = sub_group_reduce_add(acc);
    total += fmax(acc, 0.0f);
  }
  if (lane == 0) score[b] = total / sqrt(128.0f);
}

// Selection: the top `budget/ratio` complete blocks by score (ties to the lower block), expanded to their
// tokens, then the tokens of the open block up to pos. Single work-group; P2 simple form (repeated maximum
// search, enough for the golden prompts); the radix select replaces it in P3.
__kernel void idx_select(__global const float *score, __global uint *sel, uint ratio, uint budget,
                         __global float *scratch, __global Ctl *ctl) {
  __local float best_v[256];
  __local uint best_i[256];
  __local uint chosen;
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
    for (uint i = t; i < nb; i += nt) scratch[i] = score[i];
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (uint r = 0; r < kb; r++) {
      float bv = -INFINITY;
      uint bi = 0xffffffffu;
      for (uint i = t; i < nb; i += nt) {
        const float v = scratch[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
      }
      best_v[t] = bv;
      best_i[t] = bi;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (t == 0) {
        float v0 = best_v[0];
        uint i0 = best_i[0];
        for (uint q = 1; q < nt; q++)
          if (best_v[q] > v0 || (best_v[q] == v0 && best_i[q] < i0)) { v0 = best_v[q]; i0 = best_i[q]; }
        chosen = i0;
        scratch[i0] = -INFINITY;
      }
      barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
      for (uint q = t; q < ratio; q += nt) sel[r * ratio + q] = chosen * ratio + q;
    }
    n = kb * ratio;
  }
  barrier(CLK_GLOBAL_MEM_FENCE);
  // Open-block tail: positions nb*ratio .. pos.
  for (uint p = nb * ratio + t; p <= pos; p += nt) sel[n + p - nb * ratio] = p;
  if (t == 0) ctl->nsel = n + pos + 1 - nb * ratio;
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
__kernel void idx_select_v2(__global const float *score, __global uint *sel, uint ratio, uint budget,
                            __global float *scratch, __global Ctl *ctl) {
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

// Attention over the selected cells for one q head per work-group (GQA): scores bf16(q.k) * scale (bf16),
// softmax in fp32 rounded to bf16 into the p scratch; attn_pv then computes P.V in fp32 rounded to bf16, times
// sigmoid(gate) (bf16).
__kernel void attn_decode(__global const ushort *q, KVCP Kc, KVCP Vc,
                          __global const uint *sel, __global float *p_scratch, __global const ushort *gate,
                          __global ushort *out, uint hd, uint nkv, uint group, float scale, __global const Ctl *ctl) {
  const uint h = get_group_id(0);
  const uint t = get_local_id(0);
  const uint nt = get_local_size(0);
  const uint kvh = h / group;
  const uint n = ctl->nsel;
  __global float *ph = p_scratch + (ulong)h * 4096;  // <= 2048 + ratio - 1 selected cells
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

// P.V of attn_decode (in a 16-wide kernel: the batched V loads need the registers): work-group per (q head, 64
// columns), out = bf16(bf16(sum_c p_c v_c) * bf16(sigmoid(gate))).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_pv(KVCP Vc, __global const uint *sel, __global const float *p_scratch, __global const ushort *gate,
                      __global ushort *out, uint hd, uint nkv, uint group, __global const Ctl *ctl) {
  const uint cg = hd / 64;
  const uint h = get_group_id(0) / cg, d = (get_group_id(0) % cg) * 64 + get_local_id(0);
  const float a = rbf(attn_pv_col(p_scratch + (ulong)h * 4096, Vc, sel, ctl->nsel, hd, nkv, h / group, d));
  out[h * hd + d] = to_bf(a * rbf(sigmoid_f(bf(gate[h * hd + d]))));
}

#ifdef WQ4A
// q.k scores over QK_S work-groups per head (Q4A builds): group s scores cells s * nt + t, step QK_S * nt (as
// attn_decode, V rows of its share read ahead for P.V), its max stored at p_scratch[head * 4096 + 2560 + s];
// attn_softmax then runs attn_decode's softmax loops (256 threads) from the max of the QK_S maxima.
#define QK_S 32
// q.k scores (Q4A builds, KV8, hd 256): work-group per (kv head, range s of QK_S) for its `group` (<= 8) q heads, a
// sub-group per cell (lane l: the 16 dims of block l / 2 half l % 2), so a K row is read once for the q heads;
// sub-group sum, score bf16(bf16(q.k) * scale); each q head's group max at p_scratch[head * 4096 + 2560 + s].
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_qk_part(__global const ushort *q, KVCP Kc, KVCP Vc, __global const uint *sel,
                           __global float *p_scratch, uint hd, uint nkv, uint group, float scale, __global const Ctl *ctl) {
  const uint kvh = get_group_id(0) / QK_S, s = get_group_id(0) % QK_S;
  const uint n = ctl->nsel;
#define PH(h) (p_scratch + (ulong)(kvh * group + (h)) * 4096)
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

__kernel void attn_softmax(__global float *p_scratch, __global const Ctl *ctl) {
  const uint t = get_local_id(0), nt = get_local_size(0), n = ctl->nsel;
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
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_pv_part(KVCP Vc, __global const uint *sel, __global float *p_scratch, uint hd, uint nkv, uint group,
                           __global const Ctl *ctl) {
  const uint cg = hd / 64, g = get_group_id(0);
  const uint s = g % 4, hcg = g / 4;
  const uint h = hcg / cg, d = (hcg % cg) * 64 + get_local_id(0);
  uint c1;
  const uint c0 = pv_range(ctl->nsel, s, &c1);
  __global float *ph = p_scratch + (ulong)h * 4096;
  ph[3072 + s * hd + d] = attn_pv_col(ph + c0, Vc, sel + c0, c1 - c0, hd, nkv, h / group, d);
}

__kernel void attn_pv_fin(__global const float *p_scratch, __global const ushort *gate, __global ushort *out, uint hd) {
  const uint i = get_global_id(0);
  const uint h = i / hd, d = i % hd;
  __global const float *pp = p_scratch + (ulong)h * 4096 + 3072 + d;
  const float a = rbf(((pp[0] + pp[hd]) + pp[2 * hd]) + pp[3 * hd]);
  out[i] = to_bf(a * rbf(sigmoid_f(bf(gate[i]))));
}
#endif

// ---------------------------------------------------------------------------------------------------------
// MoE (Qwen4MoeTextSparseMoeBlock).
// Router: softmax over the bf16 logits in fp32, top-k (ties to the lower id), renormalised, weights to bf16.
__kernel void moe_route(__global const ushort *logits, __global uint *ids, __global ushort *wts, uint ne, uint k) {
  const uint t = get_local_id(0);  // ne threads
  __local float pr[256];
  const float l = bf(logits[t]);
  const float mx = work_group_reduce_max(l);
  const float e = exp(l - mx);
  const float s = work_group_reduce_add(e);
  pr[t] = e / s;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0) {
    float sel_v[16];
    uint sel_i[16];
    float tot = 0.0f;
    for (uint r = 0; r < k; r++) {
      float bv = -1.0f;
      uint bi = 0;
      for (uint i = 0; i < ne; i++)
        if (pr[i] > bv) { bv = pr[i]; bi = i; }
      sel_v[r] = bv;
      sel_i[r] = bi;
      pr[bi] = -2.0f;
      tot += bv;
    }
    for (uint r = 0; r < k; r++) {
      ids[r] = sel_i[r];
      wts[r] = to_bf(sel_v[r] / tot);
    }
  }
}

// gate||up rows (1024 x 2048) of the routed experts: y[e][r] = bf16(row . x). One sub-group per row.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up(__global const uchar *W, __global const uchar *S, __global const uint *ids,
                          __global const ushort *x, __global ushort *y, uint rows, uint K, uint k) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint e = sgid / rows, r = sgid % rows;
  if (e >= k) return;
  const ulong row = (ulong)ids[e] * rows + r;
  const uint lane = get_sub_group_local_id();
  float acc = 0.0f;
  for (uint kk = lane; kk < K; kk += SG) {
    const float w = e4m3(W[row * K + kk]) * e8m0(S[row * (K / 32) + kk / 32]);
    acc = fma(w, bf(x[kk]), acc);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) y[e * rows + r] = to_bf(acc);
}

// h = bf16(bf16(silu(gate)) * up) for each routed expert (gate = first half of the gate||up rows).
__kernel void moe_act(__global const ushort *gu, __global ushort *h, uint I, uint k) {
  const uint i = get_global_id(0);
  if (i >= I * k) return;
  const uint e = i / I, j = i % I;
  const float g = rbf(silu_f(bf(gu[e * 2 * I + j])));
  h[i] = to_bf(g * bf(gu[e * 2 * I + I + j]));
}

// down rows (H x I) of the routed experts: y[e][r] = bf16(bf16(row . h_e) * w_e).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down(__global const uchar *W, __global const uchar *S, __global const uint *ids,
                       __global const ushort *hh, __global const ushort *wts, __global ushort *y, uint H, uint I,
                       uint k) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint e = sgid / H, r = sgid % H;
  if (e >= k) return;
  const ulong row = (ulong)ids[e] * H + r;
  const uint lane = get_sub_group_local_id();
  float acc = 0.0f;
  for (uint kk = lane; kk < I; kk += SG) {
    const float w = e4m3(W[row * I + kk]) * e8m0(S[row * (I / 32) + kk / 32]);
    acc = fma(w, bf(hh[e * I + kk]), acc);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) y[e * H + r] = to_bf(rbf(acc) * bf(wts[e]));
}

// out = bf16(sum of the routed outputs in ascending expert id, each add rounded (index_add_ in bf16))
//       + bf16(sigmoid(sg) * shared).
__kernel void moe_combine(__global const ushort *y, __global const uint *ids, __global const ushort *shared,
                          __global const ushort *sg, __global ushort *out, uint H, uint k) {
  const uint i = get_global_id(0);
  if (i >= H) return;
  uint order[16];
  for (uint e = 0; e < k; e++) order[e] = e;
  for (uint a = 1; a < k; a++)
    for (uint b = a; b > 0 && ids[order[b - 1]] > ids[order[b]]; b--) {
      const uint tmp = order[b];
      order[b] = order[b - 1];
      order[b - 1] = tmp;
    }
  float acc = 0.0f;
  for (uint e = 0; e < k; e++) acc = rbf(acc + bf(y[order[e] * H + i]));
  const float sh = rbf(rbf(sigmoid_f(bf(sg[0]))) * bf(shared[i]));
  out[i] = to_bf(acc + sh);
}

// Shared expert activation: bf16(bf16(silu(g)) * u).
__kernel void silu_mul(__global const ushort *g, __global const ushort *u, __global ushort *y, uint n) {
  const uint i = get_global_id(0);
  if (i >= n) return;
  y[i] = to_bf(rbf(silu_f(bf(g[i]))) * bf(u[i]));
}

// ---------------------------------------------------------------------------------------------------------
// PLE (Qwen4MoeTextPLELayer), one token. Row gather of the 16 n-gram heads (ids computed by the host in P2).
__kernel void ple_gather(__global const uchar *table, __global const uchar *scales, __global const ulong *rows,
                         __global ushort *emb, uint width) {
  const uint i = get_global_id(0);  // 16 * width
  const uint h = i / width, d = i % width;
  const ulong r = rows[h];
  emb[i] = to_bf(e4m3(table[r * width + d]) * e8m0(scales[r * (width / 32) + d / 32]));
}

// gate per stream: g = bf16(sum(bf16(kn * qn)) / sqrt(H)); g = sign(g) * sqrt(max(|g|, 1e-6)) (bf16 ops);
// gated[s][i] = bf16(sigmoid(g_s) * value[i]). One work-group per stream.
__kernel void ple_gate(__global const ushort *kn, __global const ushort *qn, __global const ushort *value,
                       __global ushort *gated, uint H) {
  const uint s = get_group_id(0);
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

// Dilated causal conv (kernel 4, dilation 3) + SiLU over the normed gated values, history of 9 steps
// (bf16), then R += gated + conv.
__kernel void ple_conv(__global const ushort *normed, __global const ushort *gated, __global ushort *hist,
                       __global const ushort *w, __global ushort *R, uint C) {
  const uint c = get_global_id(0);
  if (c >= C) return;
  // hist[j][c], j = 0 oldest (t-9) .. 8 newest (t-1)
  const float xm9 = bf(hist[0 * C + c]), xm6 = bf(hist[3 * C + c]), xm3 = bf(hist[6 * C + c]);
  const float x0 = bf(normed[c]);
  float acc = bf(w[c * 4 + 0]) * xm9;
  acc = fma(bf(w[c * 4 + 1]), xm6, acc);
  acc = fma(bf(w[c * 4 + 2]), xm3, acc);
  acc = fma(bf(w[c * 4 + 3]), x0, acc);
  const float conv = rbf(silu_f(rbf(acc)));
  const float out = rbf(bf(gated[c]) + conv);
  R[c] = to_bf(bf(R[c]) + out);
  for (uint j = 0; j < 8; j++) hist[j * C + c] = hist[(j + 1) * C + c];
  hist[8 * C + c] = normed[c];
}

// ---------------------------------------------------------------------------------------------------------
// Argmax over the vocabulary (ids < n_valid), first maximum wins; single work-group.
__kernel void argmax(__global const ushort *logits, uint n_valid, __global Ctl *ctl, __global uint *out) {
  const uint t = get_local_id(0);
  const uint nt = get_local_size(0);
  float bv = -INFINITY;
  uint bi = 0xffffffffu;
  for (uint i = t; i < n_valid; i += nt) {
    const float v = bf(logits[i]);
    if (v > bv) { bv = v; bi = i; }
  }
  __local float lv[1024];
  __local uint li[1024];
  lv[t] = bv;
  li[t] = bi;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0) {
    for (uint q = 1; q < nt; q++)
      if (lv[q] > bv || (lv[q] == bv && li[q] < bi)) { bv = lv[q]; bi = li[q]; }
    out[0] = bi;
  }
}

// ---------------------------------------------------------------------------------------------------------
// MoE, bandwidth form (P3; P0 probe: gate_up 98%, down 96% of pure read). Sub-group block reads of 4 FP8
// bytes per lane (lane i, step j -> k = 4*(16j + i) .. +3), exact half2-packed shift decode (E4M3 -> fp16
// x 2^-8, the 2^8 folded into the E8M0 scale), fp32 FMA. Same results as moe_gate_up / moe_down up to the
// fp32 summation order.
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

// gate||up of the routed experts: one sub-group per row, K % 512 == 0.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_v2(__global const uint *W, __global const uchar *S, __global const uint *ids,
                             __global const ushort *x, __global ushort *y, uint rows, uint K, uint k) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint e = sgid / rows, r = sgid % rows;
  if (e >= k) return;
  const ulong row = (ulong)ids[e] * rows + r;
  const uint kw = K / 4, lane = get_sub_group_local_id();
  __global const uchar *srow = S + row * (K / 32);
  float acc = 0.0f;
  for (uint u = 0; u < kw; u += 128) {
    const uint8 w = intel_sub_group_block_read8(W + row * kw + u);
    const uint b = u + lane;
#define STEP(J, WJ) { const uint q = b + 16 * (J); acc = fma(dot(fp8x4(WJ), bf4(x + 4 * q)), e8m0_x256(srow[q / 8]), acc); }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3) STEP(4, w.s4) STEP(5, w.s5) STEP(6, w.s6) STEP(7, w.s7)
#undef STEP
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) y[e * rows + r] = to_bf(acc);
}

// down of the routed experts with the activation fused: h = bf16(bf16(silu(gate)) * up) computed from the
// gate||up output on the fly; 4 rows per sub-group; I == 512 (one block-read step).
inline float hact(__global const ushort *gu, uint I, uint k) {
  return rbf(rbf(silu_f(bf(gu[k]))) * bf(gu[I + k]));
}
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_v2(__global const uint *W, __global const uchar *S, __global const uint *ids,
                          __global const ushort *gu, __global const ushort *wts, __global ushort *y, uint H, uint I,
                          uint k, uint rps) {
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = H / rps;
  const uint e = sgid / per, r0 = (sgid % per) * rps;
  if (e >= k) return;
  const uint lane = get_sub_group_local_id();
  __global const ushort *g = gu + e * 2 * I;
  float4 hv[8];
  for (int j = 0; j < 8; j++) {
    const uint q = 4 * (16 * j + lane);
    hv[j] = (float4)(hact(g, I, q), hact(g, I, q + 1), hact(g, I, q + 2), hact(g, I, q + 3));
  }
  const float we = bf(wts[e]);
  for (uint rr = 0; rr < rps; rr++) {
    const ulong row = (ulong)ids[e] * H + r0 + rr;
    const uint8 w = intel_sub_group_block_read8(W + row * (I / 4));
    __global const uchar *srow = S + row * (I / 32);
    float acc = 0.0f;
#define STEP(J, WJ) { const uint q = 16 * (J) + lane; acc = fma(dot(fp8x4(WJ), hv[J]), e8m0_x256(srow[q / 8]), acc); }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3) STEP(4, w.s4) STEP(5, w.s5) STEP(6, w.s6) STEP(7, w.s7)
#undef STEP
    acc = sub_group_reduce_add(acc);
    if (lane == 0) y[e * H + r0 + rr] = to_bf(rbf(acc) * we);
  }
}

// ---------------------------------------------------------------------------------------------------------
// Flash-decoding style split-K GEMV (P3): sub-group (n, s) reduces row n over K slice s and writes the fp32
// partial part[s][n]; the consumer sums the S partials in slice order (deterministic) in its prologue.
__attribute__((intel_reqd_sub_group_size(SG)))
// Rows [0, NR) of N (the partial stride is N; rows [NR, N) belong to the CPU split).
__kernel void gemv_bf16_sk(__global const ushort *W, __global const ushort *x, __global float *part, uint N, uint K,
                           uint S, uint NR) {
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (sg >= NR * S) return;
  const uint n = sg % NR, s = sg / NR;
  const uint kl = K / S, k0 = s * kl;
#ifdef WQ4A
  float acc = q4a_dot(q4a_row(W, n, K), K, x, k0, k0 + kl);
#else
  __global const ushort *w = W + (ulong)n * K;
  float acc = 0.0f;
  __attribute__((opencl_unroll_hint(GEMV_UNROLL)))
  for (uint k = k0; k < k0 + kl; k += 128) {
    const ushort8 xv = intel_sub_group_block_read_us8(x + k);
    const ushort8 wv = intel_sub_group_block_read_us8(w + k);
    acc = fma(bf(wv.s0), bf(xv.s0), acc);
    acc = fma(bf(wv.s1), bf(xv.s1), acc);
    acc = fma(bf(wv.s2), bf(xv.s2), acc);
    acc = fma(bf(wv.s3), bf(xv.s3), acc);
    acc = fma(bf(wv.s4), bf(xv.s4), acc);
    acc = fma(bf(wv.s5), bf(xv.s5), acc);
    acc = fma(bf(wv.s6), bf(xv.s6), acc);
    acc = fma(bf(wv.s7), bf(xv.s7), acc);
  }
#endif
  acc = sub_group_reduce_add(acc);
  if (get_sub_group_local_id() == 0) part[(ulong)s * N + n] = acc;
}

inline float sum_parts(__global const float *part, uint S, uint N, uint i) {
  float v = 0.0f;
  for (uint s = 0; s < S; s++) v += part[(ulong)s * N + i];
  return v;
}

// HC down||inject from split-K partials (N = lr + ninj rows): t = silu(bf16(down)/hc), inj_raw = bf16(inject).
__kernel void hc_down_act_sk(__global const float *part, uint S, __global ushort *t, __global ushort *inj_raw, uint lr,
                             uint ninj, float hc) {
  const uint i = get_global_id(0);
  const uint N = lr + ninj;
  if (i >= N) return;
  const float v = rbf(sum_parts(part, S, N, i));
  if (i < lr) t[i] = to_bf(silu_f(rbf(v / hc)));
  else inj_raw[i - lr] = to_bf(v);
}

// R[s,i] += bf16(o[i] * inj[s]) with o = bf16(sum of the split-K partials).
__kernel void hc_inject_sk(__global ushort *R, __global const float *part, uint S, __global const ushort *inj, uint H,
                           uint hc) {
  const uint i = get_global_id(0);
  if (i >= H) return;
  const float ov = rbf(sum_parts(part, S, H, i));
  for (uint s = 0; s < hc; s++) {
    const float add = rbf(ov * bf(inj[s]));
    R[s * H + i] = to_bf(bf(R[s * H + i]) + add);
  }
}

// Router v3: one sub-group of 16 lanes, lane l holds experts 16 j + l (ne == 256).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_route_v3(__global const ushort *logits, __global uint *ids, __global ushort *wts, uint ne, uint k,
                           __global uint *nanf, uint tag) {
  const uint l = get_sub_group_local_id();
  float p[16];
  float mx = -INFINITY;
  for (uint j = 0; j < 16; j++) {
    p[j] = bf(logits[16 * j + l]);
    NAN_NOTE(p[j], tag)
    mx = fmax(mx, p[j]);
  }
  mx = sub_group_reduce_max(mx);
  float sum = 0.0f;
  for (uint j = 0; j < 16; j++) {
    p[j] = exp(p[j] - mx);
    sum += p[j];
  }
  sum = sub_group_reduce_add(sum);
  for (uint j = 0; j < 16; j++) p[j] = p[j] / sum;
  uint sel_id[16];
  float sel_p[16];
  for (uint r = 0; r < k; r++) {
    float lb = -2.0f;
    uint li = 0xffffffffu;
    for (uint j = 0; j < 16; j++)
      if (p[j] > lb) { lb = p[j]; li = 16 * j + l; }
    const float best = sub_group_reduce_max(lb);
    uint who = sub_group_reduce_min(lb == best ? li : 0xffffffffu);
    if (who == 0xffffffffu) {
      // NaN chances: the lowest unchosen id (as moe_route_v2)
      uint fi = 0xffffffffu;
      for (uint j = 0; j < 16; j++)
        if (p[j] != -1.0f) { fi = 16 * j + l; break; }
      who = sub_group_reduce_min(fi);
    }
    if (who % 16 == l) p[who / 16] = -1.0f;
    sel_id[r] = who;
    sel_p[r] = best;
  }
  if (l == 0) {
    float tot = 0.0f;
    for (uint r = 0; r < k; r++) tot += sel_p[r];
    for (uint r = 0; r < k; r++) {
      ids[r] = sel_id[r];
      wts[r] = to_bf(sel_p[r] / tot);
    }
  }
}

// Router, parallel top-k: softmax over the bf16 logits in fp32, k rounds of a work-group maximum (ties to the
// lower id), renormalised, weights to bf16.
__kernel void moe_route_v2(__global const ushort *logits, __global uint *ids, __global ushort *wts, uint ne, uint k,
                           __global uint *nanf, uint tag) {
  __local uint sel_id[16];
  __local float sel_p[16];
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

// ---------------------------------------------------------------------------------------------------------
// int8 lm_head (P3, approved): logits[n] = bf16(scale[n] * sum_k q[n][k] x[k]); q int8 [N][K] row-major,
// one sub-group per row, 4 int8 per lane per block-read word (lane i, word j -> k = 4*(16j + i) .. +3).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemv_i8_head(__global const uint *Q, __global const float *scale, __global const ushort *x,
                           __global ushort *y, uint N, uint K) {
  const uint n = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (n >= N) return;
  const uint kw = K / 4, lane = get_sub_group_local_id();
  __global const uint *row = Q + (ulong)n * kw;
  float acc = 0.0f;
  for (uint u = 0; u < kw; u += 128) {
    const uint8 w = intel_sub_group_block_read8(row + u);
    const uint b = u + lane;
#define STEP(J, WJ) acc += dot(convert_float4(as_char4(WJ)), bf4(x + 4 * (b + 16 * (J))));
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3) STEP(4, w.s4) STEP(5, w.s5) STEP(6, w.s6) STEP(7, w.s7)
#undef STEP
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) y[n] = to_bf(acc * scale[n]);
}

// ---------------------------------------------------------------------------------------------------------
// MoE v3: one sub-group computes gate row r and up row r (rows r and I + r of gate||up) of a routed expert and
// writes h[e][r] = bf16(bf16(silu(bf16(gate))) * bf16(up)); no recomputation of the activation in down.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_act(__global const uint *W, __global const uchar *S, __global const uint *ids,
                              __global const ushort *x, __global ushort *hh, uint I, uint K, uint k, uint IR) {
  // rows [0, IR) of every expert (rows [IR, I) belong to the CPU split)
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint e = sgid / IR, r = sgid % IR;
  if (e >= k) return;
  const ulong base = (ulong)ids[e] * 2 * I;
  const uint kw = K / 4, lane = get_sub_group_local_id();
  float ag = 0.0f, au = 0.0f;
  __global const uchar *sg_ = S + (base + r) * (K / 32);
  __global const uchar *su_ = S + (base + I + r) * (K / 32);
  for (uint u = 0; u < kw; u += 128) {
    const uint8 wg = intel_sub_group_block_read8(W + (base + r) * kw + u);
    const uint8 wu = intel_sub_group_block_read8(W + (base + I + r) * kw + u);
    const uint b = u + lane;
#define STEP(J, G, U) { const uint q = b + 16 * (J); const float4 xv = bf4(x + 4 * q); \
      ag = fma(dot(fp8x4(G), xv), e8m0_x256(sg_[q / 8]), ag); au = fma(dot(fp8x4(U), xv), e8m0_x256(su_[q / 8]), au); }
    STEP(0, wg.s0, wu.s0) STEP(1, wg.s1, wu.s1) STEP(2, wg.s2, wu.s2) STEP(3, wg.s3, wu.s3)
    STEP(4, wg.s4, wu.s4) STEP(5, wg.s5, wu.s5) STEP(6, wg.s6, wu.s6) STEP(7, wg.s7, wu.s7)
#undef STEP
  }
  ag = sub_group_reduce_add(ag);
  au = sub_group_reduce_add(au);
  if (lane == 0) hh[e * I + r] = to_bf(rbf(silu_f(rbf(ag))) * rbf(au));
}

// down of the routed experts reading h (bf16): y[e][r] = bf16(bf16(row . h_e) * w_e), RPS rows per
// sub-group, I == 512 (one block-read step).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_h(__global const uint *W, __global const uchar *S, __global const uint *ids,
                         __global const ushort *hh, __global const ushort *wts, __global ushort *y, uint H, uint I,
                         uint k, uint rps, uint HR) {
  // rows [0, HR) of every expert (rows [HR, H) belong to the CPU split)
  const uint sgid = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint per = HR / rps;
  const uint e = sgid / per, r0 = (sgid % per) * rps;
  if (e >= k) return;
  const uint lane = get_sub_group_local_id();
  float4 hv[8];
  for (int j = 0; j < 8; j++) hv[j] = bf4(hh + e * I + 4 * (16 * j + lane));
  const float we = bf(wts[e]);
#if MOE_DOWN_AHEAD
  // rps == 4: every row's weights and scale bytes are loaded before any is used
  uint8 wa[4];
  uchar sa[4][8];
  for (uint rr = 0; rr < 4; rr++) {
    const ulong row = (ulong)ids[e] * H + r0 + rr;
    wa[rr] = intel_sub_group_block_read8(W + row * (I / 4));
    for (uint J = 0; J < 8; J++) sa[rr][J] = S[row * (I / 32) + (16 * J + lane) / 8];
  }
  for (uint rr = 0; rr < 4; rr++) {
    const uint8 w = wa[rr];
    float acc = 0.0f;
#define STEP(J, WJ) { acc = fma(dot(fp8x4(WJ), hv[J]), e8m0_x256(sa[rr][J]), acc); }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3) STEP(4, w.s4) STEP(5, w.s5) STEP(6, w.s6) STEP(7, w.s7)
#undef STEP
    acc = sub_group_reduce_add(acc);
    if (lane == 0) y[e * H + r0 + rr] = to_bf(rbf(acc) * we);
  }
  return;
#endif
  for (uint rr = 0; rr < rps; rr++) {
    const ulong row = (ulong)ids[e] * H + r0 + rr;
    const uint8 w = intel_sub_group_block_read8(W + row * (I / 4));
    __global const uchar *srow = S + row * (I / 32);
    float acc = 0.0f;
#define STEP(J, WJ) { const uint q = 16 * (J) + lane; acc = fma(dot(fp8x4(WJ), hv[J]), e8m0_x256(srow[q / 8]), acc); }
    STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3) STEP(4, w.s4) STEP(5, w.s5) STEP(6, w.s6) STEP(7, w.s7)
#undef STEP
    acc = sub_group_reduce_add(acc);
    if (lane == 0) y[e * H + r0 + rr] = to_bf(rbf(acc) * we);
  }
}

// ---------------------------------------------------------------------------------------------------------
// Fusion batch 2 (P3).
// HC down||inject with the hc_norm computed in the prologue. Split-K with S = hc: slice s is stream s, i.e. one
// norm group. Every work-group computes the hc group factors from R (16 KB, from cache); work-group 0 also
// writes n = hc_norm(R) for the up/mix kernel.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemv_hcnorm_sk(__global const ushort *R, __global const ushort *wn, __global const ushort *W,
                             __global float *part, __global ushort *nout, uint N, uint H, uint hc, float eps) {
  __local float rs[8];
  const uint lid = get_local_id(0), nl = get_local_size(0);
  for (uint s = 0; s < hc; s++) {
    float ss = 0.0f;
    for (uint i = lid; i < H; i += nl) {
      const float v = bf(R[s * H + i]);
      ss = fma(v, v, ss);
    }
    ss = work_group_reduce_add(ss);
    if (lid == 0) rs[s] = rsqrt(ss / (float)H + eps);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_group_id(0) == 0) {
    for (uint i = lid; i < hc * H; i += nl) nout[i] = to_bf(bf(R[i]) * rs[i / H] * (1.0f + bf(wn[i])));
  }
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (sg >= N * hc) return;
  const uint n = sg % N, s = sg / N;
  const float r = rs[s];
  __global const ushort *w = W + (ulong)n * hc * H + s * H;
  __global const ushort *xr = R + s * H;
  __global const ushort *xw = wn + s * H;
  float acc = 0.0f;
  for (uint k = 0; k < H; k += 128) {
    const ushort8 rv = intel_sub_group_block_read_us8(xr + k);
    const ushort8 gv = intel_sub_group_block_read_us8(xw + k);
    const ushort8 wv = intel_sub_group_block_read_us8(w + k);
#define X(c) rbf(bf(rv.c) * r * (1.0f + bf(gv.c)))
    acc = fma(bf(wv.s0), X(s0), acc);
    acc = fma(bf(wv.s1), X(s1), acc);
    acc = fma(bf(wv.s2), X(s2), acc);
    acc = fma(bf(wv.s3), X(s3), acc);
    acc = fma(bf(wv.s4), X(s4), acc);
    acc = fma(bf(wv.s5), X(s5), acc);
    acc = fma(bf(wv.s6), X(s6), acc);
    acc = fma(bf(wv.s7), X(s7), acc);
#undef X
  }
  acc = sub_group_reduce_add(acc);
  if (get_sub_group_local_id() == 0) part[(ulong)s * N + n] = acc;
}

// HC up (W_up [hc*H][lr]) fused with the mix: a work-group owns 16 columns i of the hc streams (64 rows of the
// up projection, 4 per sub-group) and writes mixed[i] = mean_s(sigmoid(u[s,i]) * n[s,i]); work-group 0 also
// turns inj_raw into inj = 2 sigmoid(inj_raw / hc).
// hc_up_mix with hc_down_act_sk in the prologue: t[i] = bf16(silu(bf16(bf16(down_i) / hc))) for i < lr from the
// split-K partials of the down||inject GEMV (N = lr + ninj rows, S slices); work-group 0 also turns the inject
// rows into inj = bf16(2 * bf16(sigmoid(bf16(bf16(inj_raw) / hc)))).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_up_mix_sk(__global const ushort *Wup, __global const float *part, uint S, __global const ushort *n,
                           __global ushort *mixed, __global ushort *inj, uint H, uint hc, uint lr, uint ninj,
                           uint NS, uint cols) {
  __local float g[4][16];
  __local float tl[512];
  const uint lid = get_local_id(0), nl = get_local_size(0);
  const uint N = NS;  // partial stride (>= lr + ninj; padded to 64 rows when the CPU split writes some rows)
#ifdef WQ4A
  if (lr == 256 && hc == 4 && cols == 16) {
    // the 4 rows x 2 groups of this sub-group and the epilogue's n values first: independent of the prologue
    const uint i0 = get_group_id(0) * 16;
    const uint sgi = get_sub_group_id(), lane = get_sub_group_local_id();
    uint wa[4][2];
    float sa[4][2], za[4][2];
    for (uint rr = 0; rr < 4; rr++) {
      const uint q = sgi * 4 + rr;
      __global const uchar *row = q4a_row(Wup, (q / 16) * H + i0 + q % 16, 256);
      wa[rr][0] = intel_sub_group_block_read((__global const uint *)row);
      wa[rr][1] = intel_sub_group_block_read((__global const uint *)row + 16);
      sa[rr][0] = vload_half(0, (__global const half *)(row + 128));
      sa[rr][1] = vload_half(1, (__global const half *)(row + 128));
      const uchar zz = row[132];
      za[rr][0] = (float)(zz & 15);
      za[rr][1] = (float)(zz >> 4);
    }
    float nv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (lid < 16)
      for (uint s = 0; s < 4; s++) nv[s] = bf(n[s * H + i0 + lid]);
    for (uint i = lid; i < lr; i += nl) tl[i] = bf(to_bf(silu_f(rbf(rbf(sum_parts(part, S, N, i)) / hc))));
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint rr = 0; rr < 4; rr++) {
      const uint q = sgi * 4 + rr;
      float acc = 0.0f;
      for (uint kb = 0; kb < 2; kb++) {
        __local const float *xk = tl + 128 * kb + 8 * lane;
        float4 lo, hi;
        q4z_x8(wa[rr][kb], za[rr][kb], &lo, &hi);
        acc = fma(dot(lo, vload4(0, xk)) + dot(hi, vload4(0, xk + 4)), sa[rr][kb], acc);
      }
      acc = sub_group_reduce_add(acc);
      if (lane == 0) g[q / 16][q % 16] = rbf(sigmoid_f(rbf(acc)));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
      float acc = 0.0f;
      for (uint s = 0; s < 4; s++) acc += rbf(g[s][lid] * nv[s]);
      mixed[i0 + lid] = to_bf(acc / (float)hc);
    }
    if (get_group_id(0) == 0 && lid >= 32 && lid < 32 + ninj) {
      const uint s = lid - 32;
      const float raw = rbf(sum_parts(part, S, N, lr + s));
      const float a = rbf(raw / (float)hc);
      inj[s] = to_bf(2.0f * rbf(sigmoid_f(a)));
    }
    return;
  }
#endif
  for (uint i = lid; i < lr; i += nl) tl[i] = bf(to_bf(silu_f(rbf(rbf(sum_parts(part, S, N, i)) / hc))));
  barrier(CLK_LOCAL_MEM_FENCE);
  // cols (4, 8 or 16) output columns per work-group = 4 cols rows of W_up, cols / 4 rows per sub-group
  const uint i0 = get_group_id(0) * cols;
  const uint sgi = get_sub_group_id(), lane = get_sub_group_local_id();
#if UPMIX_AHEAD && !defined(WQ4A)
  // lr == 256, hc == 4: the 4 rows x 2 blocks of this sub-group are loaded before any is used
  if (lr == 256 && hc == 4 && cols == 16) {
    ushort8 wa[4][2];
    for (uint rr = 0; rr < 4; rr++) {
      const uint q = sgi * 4 + rr;
      __global const ushort *w = Wup + (ulong)((q / 16) * H + i0 + q % 16) * lr;
      wa[rr][0] = intel_sub_group_block_read_us8(w);
      wa[rr][1] = intel_sub_group_block_read_us8(w + 128);
    }
    for (uint rr = 0; rr < 4; rr++) {
      const uint q = sgi * 4 + rr;
      float acc = 0.0f;
      for (uint kb = 0; kb < 2; kb++) {
        const ushort8 wv = wa[rr][kb];
        __local const float *xk = tl + 128 * kb + lane;
        acc = fma(bf(wv.s0), xk[0], acc);
        acc = fma(bf(wv.s1), xk[16], acc);
        acc = fma(bf(wv.s2), xk[32], acc);
        acc = fma(bf(wv.s3), xk[48], acc);
        acc = fma(bf(wv.s4), xk[64], acc);
        acc = fma(bf(wv.s5), xk[80], acc);
        acc = fma(bf(wv.s6), xk[96], acc);
        acc = fma(bf(wv.s7), xk[112], acc);
      }
      acc = sub_group_reduce_add(acc);
      if (lane == 0) g[q / 16][q % 16] = rbf(sigmoid_f(rbf(acc)));
    }
  } else
#endif
#ifdef WQ4A
  // lr == 256 (two groups per row), hc == 4, 16 columns: 4 rows per sub-group, every word, scale and zero point
  // loaded first so the 8 loads are in flight together
  if (lr == 256 && hc == 4 && cols == 16) {
    uint wa[4][2];
    float sa[4][2], za[4][2];
    for (uint rr = 0; rr < 4; rr++) {
      const uint q = sgi * 4 + rr;
      __global const uchar *row = q4a_row(Wup, (q / 16) * H + i0 + q % 16, 256);
      wa[rr][0] = intel_sub_group_block_read((__global const uint *)row);
      wa[rr][1] = intel_sub_group_block_read((__global const uint *)row + 16);
      sa[rr][0] = vload_half(0, (__global const half *)(row + 128));
      sa[rr][1] = vload_half(1, (__global const half *)(row + 128));
      const uchar zz = row[132];
      za[rr][0] = (float)(zz & 15);
      za[rr][1] = (float)(zz >> 4);
    }
    for (uint rr = 0; rr < 4; rr++) {
      const uint q = sgi * 4 + rr;
      float acc = 0.0f;
      for (uint kb = 0; kb < 2; kb++) {
        __local const float *xk = tl + 128 * kb + 8 * lane;
        float4 lo, hi;
        q4z_x8(wa[rr][kb], za[rr][kb], &lo, &hi);
        acc = fma(dot(lo, vload4(0, xk)) + dot(hi, vload4(0, xk + 4)), sa[rr][kb], acc);
      }
      acc = sub_group_reduce_add(acc);
      if (lane == 0) g[q / 16][q % 16] = rbf(sigmoid_f(rbf(acc)));
    }
  } else
#endif
  for (uint rr = 0; rr < cols / 4; rr++) {
    const uint q = sgi * (cols / 4) + rr;  // 0 .. 4 cols - 1
    const uint s = q / cols, ii = q % cols;
    if (s < hc) {
#ifdef WQ4A
      float acc = q4a_dot_l(q4a_row(Wup, s * H + i0 + ii, lr), lr, tl, 0, lr);
      {
#else
      __global const ushort *w = Wup + (ulong)(s * H + i0 + ii) * lr;
      float acc = 0.0f;
      for (uint k = 0; k < lr; k += 128) {
        const ushort8 wv = intel_sub_group_block_read_us8(w + k);
        __local const float *xk = tl + k + lane;
        acc = fma(bf(wv.s0), xk[0], acc);
        acc = fma(bf(wv.s1), xk[16], acc);
        acc = fma(bf(wv.s2), xk[32], acc);
        acc = fma(bf(wv.s3), xk[48], acc);
        acc = fma(bf(wv.s4), xk[64], acc);
        acc = fma(bf(wv.s5), xk[80], acc);
        acc = fma(bf(wv.s6), xk[96], acc);
        acc = fma(bf(wv.s7), xk[112], acc);
#endif
      }
      acc = sub_group_reduce_add(acc);
      if (lane == 0) g[s][ii] = rbf(sigmoid_f(rbf(acc)));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < cols) {
    const uint i = i0 + lid;
    float acc = 0.0f;
    for (uint s = 0; s < hc; s++) acc += rbf(g[s][lid] * bf(n[s * H + i]));
    mixed[i] = to_bf(acc / (float)hc);
  }
  if (get_group_id(0) == 0 && lid >= 32 && lid < 32 + ninj) {
    const uint s = lid - 32;
    const float raw = rbf(sum_parts(part, S, N, lr + s));
    const float a = rbf(raw / (float)hc);
    inj[s] = to_bf(2.0f * rbf(sigmoid_f(a)));
  }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_up_mix(__global const ushort *Wup, __global const ushort *t, __global const ushort *n,
                        __global ushort *mixed, __global const ushort *inj_raw, __global ushort *inj, uint H, uint hc,
                        uint lr) {
  __local float g[4][16];
  const uint i0 = get_group_id(0) * 16;
  const uint sgi = get_sub_group_id(), lane = get_sub_group_local_id();
  for (uint rr = 0; rr < 4; rr++) {
    const uint q = sgi * 4 + rr;  // 0..63
    const uint s = q / 16, ii = q % 16;
    if (s < hc) {
#ifdef WQ4A
      float acc = q4a_dot(q4a_row(Wup, s * H + i0 + ii, lr), lr, t, 0, lr);
      {
#else
      __global const ushort *w = Wup + (ulong)(s * H + i0 + ii) * lr;
      float acc = 0.0f;
      for (uint k = 0; k < lr; k += 128) {
        const ushort8 xv = intel_sub_group_block_read_us8(t + k);
        const ushort8 wv = intel_sub_group_block_read_us8(w + k);
        acc = fma(bf(wv.s0), bf(xv.s0), acc);
        acc = fma(bf(wv.s1), bf(xv.s1), acc);
        acc = fma(bf(wv.s2), bf(xv.s2), acc);
        acc = fma(bf(wv.s3), bf(xv.s3), acc);
        acc = fma(bf(wv.s4), bf(xv.s4), acc);
        acc = fma(bf(wv.s5), bf(xv.s5), acc);
        acc = fma(bf(wv.s6), bf(xv.s6), acc);
        acc = fma(bf(wv.s7), bf(xv.s7), acc);
#endif
      }
      acc = sub_group_reduce_add(acc);
      if (lane == 0) g[s][ii] = rbf(sigmoid_f(rbf(acc)));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint lid = get_local_id(0);
  if (lid < 16) {
    const uint i = i0 + lid;
    float acc = 0.0f;
    for (uint s = 0; s < hc; s++) acc += rbf(g[s][lid] * bf(n[s * H + i]));
    mixed[i] = to_bf(acc / (float)hc);
  }
  if (get_group_id(0) == 0 && lid >= 32 && lid < 32 + hc && inj_raw) {
    const uint s = lid - 32;
    const float a = rbf(bf(inj_raw[s]) / (float)hc);
    inj[s] = to_bf(2.0f * rbf(sigmoid_f(a)));
  }
}

// GDN conv + SiLU fused into the recurrence. The conv state is double-buffered by position parity
// (state[parity][3][C]): read from parity pos % 2, write parity (pos + 1) % 2, so the two value heads that
// share a key head read the same old state and write identical new values.
// v2: work-group (h, chunk) of 128 threads; thread t: column jj = t % 32 of chunk (c0 = 32 chunk), rows
// [32 rg, 32 rg + 32) with rg = t / 32, held in registers.
__kernel void gdn_conv_recur_v2(__global const ushort *qkv, __global ushort *cstate, __global const ushort *cw,
                                __global const ushort *bb, __global const ushort *aa, __global const ushort *A_log,
                                __global const ushort *dt_bias, __global float *S, __global ushort *o, uint nk, uint nv,
                                __global const Ctl *ctl) {
  const uint h = get_group_id(0) / 4, chunk = get_group_id(0) % 4;
  const uint t = get_local_id(0);  // 0..127
  const uint jj = t % 32, rg = t / 32, c0 = chunk * 32;
  const uint kh = h / (nv / nk);
  const uint D = 128;
  const uint C = 2 * nk * D + nv * D;
  const uint par = ctl->pos & 1u;
  __global const ushort *A = cstate + (ulong)par * 3 * C;
  __global ushort *B = cstate + (ulong)(par ^ 1u) * 3 * C;
  __local float qn[128], kn[128], vl[32], red[4][32];
  // conv + SiLU: q and k channel t (every chunk; chunk 0 commits their state), v channel c0 + t (t < 32)
  float cv[2];
  for (int u = 0; u < 2; u++) {
    const uint c = u == 0 ? kh * D + t : nk * D + kh * D + t;
    const float x0 = bf(A[c]), x1 = bf(A[C + c]), x2 = bf(A[2 * C + c]), x3 = bf(qkv[c]);
    float acc = bf(cw[c * 4 + 0]) * x0;
    acc = fma(bf(cw[c * 4 + 1]), x1, acc);
    acc = fma(bf(cw[c * 4 + 2]), x2, acc);
    acc = fma(bf(cw[c * 4 + 3]), x3, acc);
    cv[u] = rbf(silu_f(rbf(acc)));
    if (chunk == 0) {
      B[c] = A[C + c];
      B[C + c] = A[2 * C + c];
      B[2 * C + c] = qkv[c];
    }
  }
  if (t < 32) {
    const uint c = 2 * nk * D + h * D + c0 + t;
    const float x0 = bf(A[c]), x1 = bf(A[C + c]), x2 = bf(A[2 * C + c]), x3 = bf(qkv[c]);
    float acc = bf(cw[c * 4 + 0]) * x0;
    acc = fma(bf(cw[c * 4 + 1]), x1, acc);
    acc = fma(bf(cw[c * 4 + 2]), x2, acc);
    acc = fma(bf(cw[c * 4 + 3]), x3, acc);
    vl[t] = rbf(silu_f(rbf(acc)));
    B[c] = A[C + c];
    B[C + c] = A[2 * C + c];
    B[2 * C + c] = qkv[c];
  }
  const float q = cv[0], k = cv[1];
  const float qq = work_group_reduce_add(q * q);
  const float kk = work_group_reduce_add(k * k);
  qn[t] = q * rsqrt(qq + 1e-6f) / sqrt(128.0f);
  kn[t] = k * rsqrt(kk + 1e-6f);
  barrier(CLK_LOCAL_MEM_FENCE);
  const float beta = rbf(sigmoid_f(bf(bb[h])));
  const float av = bf(aa[h]) + bf(dt_bias[h]);
  const float sp = av > 20.0f ? av : log1p(exp(av));
  const float decay = exp(-exp(bf(A_log[h])) * sp);
  __global float *Sh = S + (ulong)h * D * D + c0 + jj;
  const uint i0 = rg * 32;
  float s[32];
  float kv = 0.0f;
  for (uint i = 0; i < 32; i++) {
    s[i] = Sh[(i0 + i) * D] * decay;
    kv = fma(s[i], kn[i0 + i], kv);
  }
  red[rg][jj] = kv;
  barrier(CLK_LOCAL_MEM_FENCE);
  kv = ((red[0][jj] + red[1][jj]) + red[2][jj]) + red[3][jj];
  const float delta = (vl[jj] - kv) * beta;
  float out = 0.0f;
  for (uint i = 0; i < 32; i++) {
    const float s2 = fma(kn[i0 + i], delta, s[i]);
    Sh[(i0 + i) * D] = s2;
    out = fma(s2, qn[i0 + i], out);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  red[rg][jj] = out;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (rg == 0) o[h * D + c0 + jj] = to_bf(((red[0][jj] + red[1][jj]) + red[2][jj]) + red[3][jj]);
}

__kernel void gdn_conv_recur(__global const ushort *qkv, __global ushort *cstate, __global const ushort *cw,
                             __global const ushort *bb, __global const ushort *aa, __global const ushort *A_log,
                             __global const ushort *dt_bias, __global float *S, __global ushort *o, uint nk, uint nv,
                             __global const Ctl *ctl) {
  const uint h = get_group_id(0);
  const uint j = get_local_id(0);  // 0..127
  const uint kh = h / (nv / nk);
  const uint D = 128;
  const uint C = 2 * nk * D + nv * D;
  const uint par = ctl->pos & 1u;
  __global const ushort *A = cstate + (ulong)par * 3 * C;
  __global ushort *B = cstate + (ulong)(par ^ 1u) * 3 * C;
  __local float qn[128], kn[128];
  float cv[3];
  const uint ch[3] = {kh * D + j, nk * D + kh * D + j, 2 * nk * D + h * D + j};
  for (int t = 0; t < 3; t++) {
    const uint c = ch[t];
    const float x0 = bf(A[c]), x1 = bf(A[C + c]), x2 = bf(A[2 * C + c]), x3 = bf(qkv[c]);
    float acc = bf(cw[c * 4 + 0]) * x0;
    acc = fma(bf(cw[c * 4 + 1]), x1, acc);
    acc = fma(bf(cw[c * 4 + 2]), x2, acc);
    acc = fma(bf(cw[c * 4 + 3]), x3, acc);
    cv[t] = rbf(silu_f(rbf(acc)));
    B[c] = A[C + c];
    B[C + c] = A[2 * C + c];
    B[2 * C + c] = qkv[c];
  }
  const float q = cv[0], k = cv[1], v = cv[2];
  const float qq = work_group_reduce_add(q * q);
  const float kk = work_group_reduce_add(k * k);
  qn[j] = q * rsqrt(qq + 1e-6f) / sqrt(128.0f);
  kn[j] = k * rsqrt(kk + 1e-6f);
  barrier(CLK_LOCAL_MEM_FENCE);
  const float beta = rbf(sigmoid_f(bf(bb[h])));
  const float av = bf(aa[h]) + bf(dt_bias[h]);
  const float sp = av > 20.0f ? av : log1p(exp(av));
  const float decay = exp(-exp(bf(A_log[h])) * sp);
  __global float *Sh = S + (ulong)h * D * D;
  float kv = 0.0f;
  for (uint i = 0; i < D; i++) kv = fma(Sh[i * D + j] * decay, kn[i], kv);
  const float delta = (v - kv) * beta;
  float out = 0.0f;
  for (uint i = 0; i < D; i++) {
    const float s2 = fma(kn[i], delta, Sh[i * D + j] * decay);
    Sh[i * D + j] = s2;
    out = fma(s2, qn[i], out);
  }
  o[h * D + j] = to_bf(out);
}

// int8 head with the argmax's first stage in the epilogue: each work-group writes its best (value, row) among
// rows < n_valid (ties to the lower row); argmax_final reduces the work-group results.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemv_i8_head_amax(__global const uint *Q, __global const float *scale, __global const ushort *x,
                                __global ushort *y, uint N, uint K, uint n_valid, __global float *bv,
                                __global uint *bi
#ifdef WQ4A
                                , __global const float *zp
#endif
                                ) {
  __local float lv[16];
  __local uint li[16];
  const uint n = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  float val = -INFINITY;
  if (n < N) {
    const uint kw = K / 4;
    __global const uint *row = Q + (ulong)n * kw;
    float acc = 0.0f;
#ifdef WQ4A
    const float z = zp[n];
#define HQ(WJ) (convert_float4(as_char4(WJ)) - z)
#else
#define HQ(WJ) convert_float4(as_char4(WJ))
#endif
    for (uint u = 0; u < kw; u += 128) {
      const uint8 w = intel_sub_group_block_read8(row + u);
      const uint b = u + lane;
#define STEP(J, WJ) acc += dot(HQ(WJ), bf4(x + 4 * (b + 16 * (J))));
      STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3) STEP(4, w.s4) STEP(5, w.s5) STEP(6, w.s6) STEP(7, w.s7)
#undef STEP
    }
#undef HQ
    acc = sub_group_reduce_add(acc);
    const ushort o = to_bf(acc * scale[n]);
    if (lane == 0) y[n] = o;
    if (n < n_valid) val = bf(o);
  }
  if (lane == 0) {
    lv[get_sub_group_id()] = val;
    li[get_sub_group_id()] = n;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_local_id(0) == 0) {
    float b = lv[0];
    uint i = li[0];
    for (uint q = 1; q < get_num_sub_groups(); q++)
      if (lv[q] > b) { b = lv[q]; i = li[q]; }
    bv[get_group_id(0)] = b;
    bi[get_group_id(0)] = i;
  }
}

__kernel void argmax_final(__global const float *bv, __global const uint *bi, uint n, __global uint *out) {
  __local float lv[1024];
  __local uint li[1024];
  const uint t = get_local_id(0), nt = get_local_size(0);
  float b = -INFINITY;
  uint i = 0xffffffffu;
  for (uint q = t; q < n; q += nt)
    if (bv[q] > b || (bv[q] == b && bi[q] < i)) { b = bv[q]; i = bi[q]; }
  lv[t] = b;
  li[t] = i;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0) {
    for (uint q = 1; q < nt; q++)
      if (lv[q] > b || (lv[q] == b && li[q] < i)) { b = lv[q]; i = li[q]; }
    out[0] = i;
  }
}

// HC down||inject, norm in the prologue, normalised x kept in SLM: each work-group computes the hc group factors
// and x = bf16(R * r_s * (1 + w)) once (hc*H <= 8192 bf16 = 16 KB), the sub-groups read x with local block reads.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemv_hcnorm_slm(__global const ushort *R, __global const ushort *wn, __global const ushort *W,
                              __global float *part, __global ushort *nout, uint N, uint H, uint hc, float eps) {
  __local float rs[8];
  __local ushort xs[8192];
  const uint lid = get_local_id(0), nl = get_local_size(0);
  for (uint s = 0; s < hc; s++) {
    float ss = 0.0f;
    for (uint i = lid; i < H; i += nl) {
      const float v = bf(R[s * H + i]);
      ss = fma(v, v, ss);
    }
    ss = work_group_reduce_add(ss);
    if (lid == 0) rs[s] = rsqrt(ss / (float)H + eps);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const bool g0 = get_group_id(0) == 0;
  for (uint i = lid; i < hc * H; i += nl) {
    const ushort xv = to_bf(bf(R[i]) * rs[i / H] * (1.0f + bf(wn[i])));
    xs[i] = xv;
    if (g0) nout[i] = xv;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  if (sg >= N * hc) return;
  const uint n = sg % N, s = sg / N;
  __global const ushort *w = W + (ulong)n * hc * H + s * H;
  __local const ushort *x = xs + s * H;
  float acc = 0.0f;
  for (uint k = 0; k < H; k += 128) {
    const ushort8 xv = intel_sub_group_block_read_us8(x + k);
    const ushort8 wv = intel_sub_group_block_read_us8(w + k);
    acc = fma(bf(wv.s0), bf(xv.s0), acc);
    acc = fma(bf(wv.s1), bf(xv.s1), acc);
    acc = fma(bf(wv.s2), bf(xv.s2), acc);
    acc = fma(bf(wv.s3), bf(xv.s3), acc);
    acc = fma(bf(wv.s4), bf(xv.s4), acc);
    acc = fma(bf(wv.s5), bf(xv.s5), acc);
    acc = fma(bf(wv.s6), bf(xv.s6), acc);
    acc = fma(bf(wv.s7), bf(xv.s7), acc);
  }
  acc = sub_group_reduce_add(acc);
  if (get_sub_group_local_id() == 0) part[(ulong)s * N + n] = acc;
}

// R[s,i] += bf16(o[i] * inj[s]) for the whole hc x H residual in ONE work-group (hc*H <= 8192, 1024 threads), then
// (if wnext) n = hc_norm_next(R) for the next gated residual, whose group sums the same work-group reduces.
// o comes from split-K partials (S > 0) or from a bf16 vector (S == 0).
__kernel void hc_inject_norm(__global ushort *R, __global const float *part, uint S, __global const ushort *o,
                             __global const ushort *inj, __global const ushort *wnext, __global ushort *nout, uint H,
                             uint hc, float eps) {
  __local float ssq[8];
  const uint t = get_local_id(0), nt = get_local_size(0);
  const uint total = hc * H;
  float vals[8];
  float my_ss[8];
  for (uint s = 0; s < hc; s++) my_ss[s] = 0.0f;
  uint j = 0;
  for (uint e = t; e < total; e += nt, j++) {
    const uint s = e / H, i = e % H;
    const float ov = S > 0 ? rbf(sum_parts(part, S, H, i)) : bf(o[i]);
    const float r = rbf(bf(R[e]) + rbf(ov * bf(inj[s])));
    R[e] = to_bf(r);
    vals[j] = r;
    my_ss[s] = fma(r, r, my_ss[s]);
  }
  if (!wnext) return;
  for (uint s = 0; s < hc; s++) {
    const float ss = work_group_reduce_add(my_ss[s]);
    if (t == 0) ssq[s] = rsqrt(ss / (float)H + eps);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  j = 0;
  for (uint e = t; e < total; e += nt, j++) nout[e] = to_bf(vals[j] * ssq[e / H] * (1.0f + bf(wnext[e])));
}

// Same as hc_inject_norm with one work-group per stream (the norm group): stream s = work-group s, so the group's
// sum of squares is a work-group reduction and the hc streams run in parallel.
// hc_inject_norm_ws with the MoE combine as the input: o[i] = bf16(sum_e(y_e[i] in expert-id order, bf16 steps)
// + bf16(bf16(sigmoid(sg)) * shared[i])), as moe_combine.
__kernel void hc_inject_norm_moe(__global ushort *R, __global const ushort *y, __global const uint *ids,
                                 __global const ushort *shared, __global const ushort *sg, uint k,
                                 __global const ushort *inj, __global const ushort *wnext, __global ushort *nout, uint H,
                                 float eps) {
  const uint s = get_group_id(0);
  const uint t = get_local_id(0), nt = get_local_size(0);
#ifdef WQ4A
  if (k == 8 && H == 4 * nt) {
    // the 8 expert rows in expert-id order (distinct ids: a sorting network gives the insertion sort's order), then
    // all loads of the thread's 4 elements before the arithmetic
    uint id[8];
    __global const ushort *yp[8];
    for (uint q = 0; q < 8; q++) {
      id[q] = ids[q];
      yp[q] = y + q * H;
    }
#define HCS(a, b)                                  \
  if (id[a] > id[b]) {                             \
    const uint ti = id[a];                         \
    id[a] = id[b];                                 \
    id[b] = ti;                                    \
    __global const ushort *tp = yp[a];             \
    yp[a] = yp[b];                                 \
    yp[b] = tp;                                    \
  }
    HCS(0, 2);
    HCS(1, 3);
    HCS(4, 6);
    HCS(5, 7);
    HCS(0, 4);
    HCS(1, 5);
    HCS(2, 6);
    HCS(3, 7);
    HCS(0, 1);
    HCS(2, 3);
    HCS(4, 5);
    HCS(6, 7);
    HCS(2, 4);
    HCS(3, 5);
    HCS(1, 4);
    HCS(3, 6);
    HCS(1, 2);
    HCS(3, 4);
    HCS(5, 6);
#undef HCS
    const float sgv = rbf(sigmoid_f(bf(sg[0])));
    const float is = bf(inj[s]);
    float yv[4][8], sh[4], rv[4], wv[4];
    for (uint j = 0; j < 4; j++) {
      const uint i = t + j * nt;
      for (uint q = 0; q < 8; q++) yv[j][q] = bf(yp[q][i]);
      sh[j] = bf(shared[i]);
      rv[j] = bf(R[(ulong)s * H + i]);
      wv[j] = wnext ? bf(wnext[(ulong)s * H + i]) : 0.0f;
    }
    float vals[4];
    float ss = 0.0f;
    for (uint j = 0; j < 4; j++) {
      float acc = 0.0f;
      for (uint q = 0; q < 8; q++) acc = rbf(acc + yv[j][q]);
      const float ov = rbf(acc + rbf(sgv * sh[j]));
      const float r = rbf(rv[j] + rbf(ov * is));
      R[(ulong)s * H + t + j * nt] = to_bf(r);
      vals[j] = r;
      ss = fma(r, r, ss);
    }
    if (!wnext) return;
    const float rs = rsqrt(work_group_reduce_add(ss) / (float)H + eps);
    for (uint j = 0; j < 4; j++) nout[(ulong)s * H + t + j * nt] = to_bf(vals[j] * rs * (1.0f + wv[j]));
    return;
  }
#endif
  uint order[16];
  for (uint e = 0; e < k; e++) order[e] = e;
  for (uint a = 1; a < k; a++)
    for (uint b = a; b > 0 && ids[order[b - 1]] > ids[order[b]]; b--) {
      const uint tmp = order[b];
      order[b] = order[b - 1];
      order[b - 1] = tmp;
    }
  const float sgv = rbf(sigmoid_f(bf(sg[0])));
  const float is = bf(inj[s]);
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

__kernel void hc_inject_norm_ws(__global ushort *R, __global const float *part, uint S, __global const ushort *o,
                                __global const ushort *inj, __global const ushort *wnext, __global ushort *nout, uint H,
                                float eps) {
  const uint s = get_group_id(0);
  const uint t = get_local_id(0), nt = get_local_size(0);
  const float is = bf(inj[s]);
#ifdef WQ4A
  if ((S == 4 || S == 0) && H == 4 * nt) {
    // all loads of the thread's 4 elements before the arithmetic (sum_parts' order kept)
    float pv[4][4], rv[4], wv[4];
    for (uint j = 0; j < 4; j++) {
      const uint i = t + j * nt;
      if (S == 4)
        for (uint p = 0; p < 4; p++) pv[j][p] = part[(ulong)p * H + i];
      else
        pv[j][0] = bf(o[i]);
      rv[j] = bf(R[(ulong)s * H + i]);
      wv[j] = wnext ? bf(wnext[(ulong)s * H + i]) : 0.0f;
    }
    float vals[4];
    float ss = 0.0f;
    for (uint j = 0; j < 4; j++) {
      float ov = pv[j][0];
      if (S == 4) {
        float v = 0.0f;
        for (uint p = 0; p < 4; p++) v += pv[j][p];
        ov = rbf(v);
      }
      const float r = rbf(rv[j] + rbf(ov * is));
      R[(ulong)s * H + t + j * nt] = to_bf(r);
      vals[j] = r;
      ss = fma(r, r, ss);
    }
    if (!wnext) return;
    const float rs = rsqrt(work_group_reduce_add(ss) / (float)H + eps);
    for (uint j = 0; j < 4; j++) nout[(ulong)s * H + t + j * nt] = to_bf(vals[j] * rs * (1.0f + wv[j]));
    return;
  }
#endif
  float vals[8];
  float ss = 0.0f;
  uint j = 0;
  for (uint i = t; i < H; i += nt, j++) {
    const ulong e = (ulong)s * H + i;
    const float ov = S > 0 ? rbf(sum_parts(part, S, H, i)) : bf(o[i]);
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
