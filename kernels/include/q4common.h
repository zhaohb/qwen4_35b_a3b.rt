// Shared helpers for the Qwen4 decode kernels.
#ifndef Q4COMMON_H
#define Q4COMMON_H

// Control block: the per-step values every kernel reads (plan 4.0). Written by the host in the eager walk
// (P2); by the GPU itself once the step is a replayed list (P3).
typedef struct {
  uint pos;    // position of the token being processed
  uint token;  // its id
  uint step;
  uint nsel;   // selected KV cells of the current attention layer (written by the indexer)
} Ctl;

inline float bf(ushort b) { return as_float(((uint)b) << 16); }

// Round to nearest even, like PyTorch's float -> bfloat16.
inline ushort to_bf(float f) {
  uint u = as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (ushort)(u >> 16);
}

// Value after a round trip through bf16 (a PyTorch bf16 tensor op on a float result).
inline float rbf(float f) { return bf(to_bf(f)); }

// NaN / inf locator (router inputs): nanf[0] counts non-finite router logits, nanf[1] = the first tag (layer |
// row << 8) + 1 that saw one (0 = none); the host checks after every step, verify, chunk and MTP step.
#define NAN_NOTE(v, tg)                                                                                                 if (!isfinite(v)) {                                                                                                     atomic_inc(&nanf[0]);                                                                                                 atomic_cmpxchg(&nanf[1], 0u, (uint)(tg) + 1u);                                                                  }

// KV cache cells: bf16 values, or with KV8 (P7, 1M contexts) Q8_0 blocks as c0ven's KV cache (MIT, c0ven
// kernels/models/qwen4exp/layer.cl q8_0_store / q8_0_load): 32 values = fp16 scale d = max|x| / 127 + 32 int8
// q = round(x / d); value = d q. A (position, head) row of hd values is hd / 32 blocks.
#ifndef KV8
#define KV8 0
#endif

// The indexer's raw keys: one row per position, or (IKRAW_RING, the KV cache in CPU memory) a ring of the last
// IKRAW_RING positions: only the open block's (< ratio) are read again, to compress the block's key.
#ifdef IKRAW_RING
#define IKR(p) ((p) % IKRAW_RING)
#else
#define IKR(p) (p)
#endif
#if KV8
#define KVP __global uchar *
#define KVCP __global const uchar *
inline float kv_get(KVCP base, ulong row, uint hd, uint d) {
  KVCP b = base + row * (hd / 32 * 34) + (d / 32) * 34;
  return vload_half(0, (__global const half *)b) * (float)((__global const char *)b)[2 + d % 32];
}
#else
#define KVP __global ushort *
#define KVCP __global const ushort *
inline float kv_get(KVCP base, ulong row, uint hd, uint d) { return bf(base[row * hd + d]); }
#endif

// Values [32 blk, 32 blk + 32) of row `row` (the values of kv_get) with vector loads.
inline void kv_get32(KVCP base, ulong row, uint hd, uint blk, float *v) {
#if KV8
  KVCP b = base + row * (hd / 32 * 34) + blk * 34;
  const float sc = vload_half(0, (__global const half *)b);
  char q[32];
  vstore16(vload16(0, (__global const char *)(b + 2)), 0, q);
  vstore16(vload16(1, (__global const char *)(b + 2)), 1, q);
  for (uint i = 0; i < 32; i++) v[i] = sc * (float)q[i];
#else
  __global const ushort *p = base + row * hd + 32 * blk;
  ushort u[32];
  for (uint i = 0; i < 4; i++) vstore8(vload8(i, p), i, u);
  for (uint i = 0; i < 32; i++) v[i] = bf(u[i]);
#endif
}

// Decode attention pieces shared by attn_decode and attn_decode_m (same arithmetic: MTP verify == plain decode).
// Scores of the cells c = t, t + nt, ...: s = bf16(bf16(q.k) * scale), q.k in fp32 over d in order; returns the
// thread's maximum. The loads are batched (32 values per block) ahead of the in-order FMAs.
inline float attn_scores(__local const float *qs, KVCP Kc, KVCP Vc, uint vshare, __global const uint *sel,
                         __global float *ph, uint n, uint hd, uint nkv, uint kvh, float scale, uint t, uint nt,
                         __global float *sink) {
  float mx = -INFINITY;
  uint vsum = 0;
  for (uint c = t; c < n; c += nt) {
    const ulong kr = (ulong)sel[c] * nkv + kvh;
    // V row of every `group`-th cell (vshare = this head's share): read here, where every cell has its own thread,
    // so the latency-bound in-order P.V chains of attn_pv find the rows in L3 (the value only feeds a never-taken
    // store)
    if (c % (vshare >> 16) == (vshare & 0xffffu)) {
#if KV8
      KVCP vr = Vc + kr * (hd / 32 * 34);
      for (uint i = 0; i < hd / 32 * 34 / 16; i++) vsum ^= as_uint(vload4(0, (__global const uint *)(vr + 16 * i)).s0);
#else
      KVCP vr = Vc + kr * hd;
      for (uint i = 0; i < hd / 32; i++) vsum ^= vload16(0, (__global const uint *)(vr + 32 * i)).s0;
#endif
    }
    float acc = 0.0f;
    for (uint blk = 0; blk < hd / 32; blk++) {
      float v[32];
      kv_get32(Kc, kr, hd, blk, v);
      __attribute__((opencl_unroll_hint(32))) for (uint j = 0; j < 32; j++) acc = fma(qs[32 * blk + j], v[j], acc);
    }
    const float s = rbf(rbf(acc) * scale);
    ph[c] = s;
    mx = fmax(mx, s);
  }
  if (vsum == 0x7fc00123u && n == 0xffffffffu) sink[0] = as_float(vsum);
  return mx;
}

// P.V for column d of the cells in order (fp32): sum of p[c] v[c][d]; used by the 16-wide attn_pv kernels with d
// = 16 consecutive columns per sub-group, so a bf16 V value is a sub-group block read (one 32-byte load instead of a
// gather); 32 cells' loads are issued ahead of their FMAs (a 16-wide kernel has the registers for them).
#if KV8
inline float attn_pv_col(__global const float *ph, KVCP Vc, __global const uint *sel, uint n, uint hd, uint nkv,
                         uint kvh, uint d) {
  float acc = 0.0f;
  uint c = 0;
  const ulong rb = hd / 32 * 34;  // bytes of a KV8 row: hd / 32 blocks of (fp16 scale, 32 int8)
  KVCP vb = Vc + (d / 32) * 34;
  const uint qo = 2 + d % 32;
  for (; c + 32 <= n; c += 32) {
    // ids, then the 32 cells' scales and values, then the FMAs in order (each value as kv_get computes it)
    uint sc[32];
    vstore16(vload16(0, sel + c), 0, sc);
    vstore16(vload16(1, sel + c), 1, sc);
    float s[32];
    char q[32];
    __attribute__((opencl_unroll_hint(32))) for (uint j = 0; j < 32; j++) {
      KVCP b = vb + ((ulong)sc[j] * nkv + kvh) * rb;
      s[j] = vload_half(0, (__global const half *)b);
      q[j] = ((__global const char *)b)[qo];
    }
    float pv[32];
    vstore16(vload16(0, ph + c), 0, pv);
    vstore16(vload16(1, ph + c), 1, pv);
    __attribute__((opencl_unroll_hint(32))) for (uint j = 0; j < 32; j++) acc = fma(pv[j], s[j] * (float)q[j], acc);
  }
  for (; c < n; c++) acc = fma(ph[c], kv_get(Vc, (ulong)sel[c] * nkv + kvh, hd, d), acc);
  return acc;
}
#else
inline float attn_pv_col(__global const float *ph, KVCP Vc, __global const uint *sel, uint n, uint hd, uint nkv,
                         uint kvh, uint d) {
  float acc = 0.0f;
  uint c = 0;
  __global const ushort *vb = Vc + kvh * hd + (d & ~15u);
  const uint rs = nkv * hd;  // cell stride (elements; a 256K-cell cache is < 2^32)
  for (; c + 32 <= n; c += 32) {
    // ids, then the raw V values, then the FMAs (converting at the FMA keeps every load in flight)
    uint sc[32];
    vstore16(vload16(0, sel + c), 0, sc);
    vstore16(vload16(1, sel + c), 1, sc);
    ushort u[32];
    __attribute__((opencl_unroll_hint(32))) for (uint j = 0; j < 32; j++) u[j] = intel_sub_group_block_read_us(vb + sc[j] * rs);
    float pv[32];
    vstore16(vload16(0, ph + c), 0, pv);
    vstore16(vload16(1, ph + c), 1, pv);
    __attribute__((opencl_unroll_hint(32))) for (uint j = 0; j < 32; j++) acc = fma(pv[j], bf(u[j]), acc);
  }
  for (; c < n; c++) acc = fma(ph[c], bf(intel_sub_group_block_read_us(vb + (ulong)sel[c] * nkv * hd)), acc);
  return acc;
}
#endif

// Stores row `row` from x[0..hd) (bf16 values as floats in local memory); called by every work-item d < hd of the
// work-group after a barrier covering x.
inline void kv_put(KVP base, ulong row, uint hd, __local const float *x, uint d) {
#if KV8
  if (d < hd / 32) {
    __local const float *xb = x + 32 * d;
    __global uchar *dst = base + row * (hd / 32 * 34) + d * 34;
    float amax = 0.0f;
    for (uint i = 0; i < 32; i++) amax = fmax(amax, fabs(xb[i]));
    const float sc = amax / 127.0f, id = sc != 0.0f ? 1.0f / sc : 0.0f;
    vstore_half(sc, 0, (__global half *)dst);
    for (uint i = 0; i < 32; i++) ((__global char *)dst)[2 + i] = (char)round(xb[i] * id);
  }
#else
  if (d < hd) base[row * hd + d] = to_bf(x[d]);
#endif
}

inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

// E4M3 byte -> exact float.
inline float e4m3(uint b) {
  const uint s = (b & 0x80u) << 24;
  const uint e = (b >> 3) & 0xfu;
  const uint m = b & 7u;
  float v = e == 0 ? (float)m * 0.001953125f : as_float(((e + 120u) << 23) | (m << 20));
  return as_float(as_uint(v) | s);
}

// E8M0 scale -> 2^(s-127).
inline float e8m0(uint s) { return s == 0 ? as_float(0x00400000u) : as_float(s << 23); }

#endif
