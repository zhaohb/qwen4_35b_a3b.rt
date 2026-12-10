// Q4A weights (OpenVINO int4 checkpoints, -DWQ4A builds of the decode and prefill modules).
// A dense matrix row n is a block at W + n * Q4A_RB(K) bytes: K/2 bytes of nibbles (element 2b in the low nibble of
// byte b), K/128 fp16 scales, K/128 4-bit zero points (low nibble first), padded to 16 bytes; w = s (q - z) per group
// of 128 columns. GEMV lanes take 8 consecutive columns (one word) as the int4 expert kernels do: (q - z) is exact in
// fp16 ((1024 + q) - (1024 + z)), a word's 8 products are summed in fp32 and scaled once by the group's scale.
// DPAS tiles take bf16(q - z), exact, and scale each group's partial sums (the weights are never rounded).
#ifndef Q4A_H
#define Q4A_H

#define Q4A_RB(K) ((((K) / 2 + (K) / 64 + ((K) / 128 + 1) / 2) + 15) / 16 * 16)

inline __global const uchar *q4a_row(__global const void *W, ulong n, uint K) {
  return (__global const uchar *)W + n * (ulong)Q4A_RB(K);
}

inline float4 q4a_bf4(__global const ushort *p) {
  const ushort4 v = vload4(0, p);
  return (float4)(bf(v.x), bf(v.y), bf(v.z), bf(v.w));
}

// The 8 nibbles of w minus z as exact floats: (k0..k3), (k4..k7).
inline void q4z_x8(uint w, float z, float4 *lo, float4 *hi) {
  const half m1 = (half)(1024.0f + z);
  const half2 m = (half2)(m1, m1);
  const half2 a = as_half2((w & 0x000F000Fu) | 0x64006400u) - m;
  const half2 b = as_half2(((w >> 4) & 0x000F000Fu) | 0x64006400u) - m;
  const half2 c = as_half2(((w >> 8) & 0x000F000Fu) | 0x64006400u) - m;
  const half2 d = as_half2(((w >> 12) & 0x000F000Fu) | 0x64006400u) - m;
  *lo = (float4)(a.x, b.x, c.x, d.x);
  *hi = (float4)(a.y, b.y, c.y, d.y);
}

inline float q4a_zero(__global const uchar *zb, uint g) { return (float)((zb[g >> 1] >> ((g & 1) << 2)) & 15); }

// The scales and zero points of 8 consecutive groups g0 .. g0 + 7 (g0 a multiple of 8).
#define Q4A_SZ8(S, ZB, G0, SV, ZF)                                                                          \
  const float8 SV = vload_half8(0, (S) + (G0));                                                             \
  float ZF[8];                                                                                              \
  {                                                                                                         \
    const uchar4 zv_ = vload4(0, (ZB) + (G0) / 2);                                                          \
    ZF[0] = (float)(zv_.x & 15); ZF[1] = (float)(zv_.x >> 4); ZF[2] = (float)(zv_.y & 15); ZF[3] = (float)(zv_.y >> 4); \
    ZF[4] = (float)(zv_.z & 15); ZF[5] = (float)(zv_.z >> 4); ZF[6] = (float)(zv_.w & 15); ZF[7] = (float)(zv_.w >> 4); \
  }

// This lane's part of row . x over columns [k0, k1) (multiples of 128; x bf16).
inline float q4a_dot(__global const uchar *row, uint K, __global const ushort *x, uint k0, uint k1) {
  const uint lane = get_sub_group_local_id();
  __global const uint *q = (__global const uint *)row;
  __global const half *s = (__global const half *)(row + K / 2);
  __global const uchar *zb = row + K / 2 + K / 64;
  float acc = 0.0f;
  uint k = k0;
  for (; k + 1024 <= k1; k += 1024) {
    const uint8 w = intel_sub_group_block_read8(q + k / 8);
    Q4A_SZ8(s, zb, k / 128, sv, zf)
#define QSTEP(J, WJ, SJ)                                                                      \
  {                                                                                           \
    __global const ushort *xk = x + k + 128 * (J) + 8 * lane;                                 \
    float4 lo, hi;                                                                            \
    q4z_x8(WJ, zf[J], &lo, &hi);                                                              \
    acc = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), SJ, acc);                      \
  }
    QSTEP(0, w.s0, sv.s0) QSTEP(1, w.s1, sv.s1) QSTEP(2, w.s2, sv.s2) QSTEP(3, w.s3, sv.s3)
    QSTEP(4, w.s4, sv.s4) QSTEP(5, w.s5, sv.s5) QSTEP(6, w.s6, sv.s6) QSTEP(7, w.s7, sv.s7)
#undef QSTEP
  }
  // the rest (K = 256 / 512 rows, split-K slices): 4, 2, then 1 group per block read
  for (; k + 512 <= k1; k += 512) {
    const uint4 w = intel_sub_group_block_read4(q + k / 8);
#define QSTEP1(J, WJ)                                                                         \
  {                                                                                           \
    const uint g = k / 128 + (J);                                                             \
    __global const ushort *xk = x + k + 128 * (J) + 8 * lane;                                 \
    float4 lo, hi;                                                                            \
    q4z_x8(WJ, q4a_zero(zb, g), &lo, &hi);                                                    \
    acc = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), vload_half(g, s), acc);        \
  }
    QSTEP1(0, w.s0) QSTEP1(1, w.s1) QSTEP1(2, w.s2) QSTEP1(3, w.s3)
  }
  for (; k + 256 <= k1; k += 256) {
    const uint2 w = intel_sub_group_block_read2(q + k / 8);
    QSTEP1(0, w.s0) QSTEP1(1, w.s1)
  }
  for (; k < k1; k += 128) {
    const uint w = intel_sub_group_block_read(q + k / 8);
    QSTEP1(0, w)
  }
#undef QSTEP1
  return acc;
}

// The same with x in local memory as fp32.
inline float q4a_dot_l(__global const uchar *row, uint K, __local const float *x, uint k0, uint k1) {
  const uint lane = get_sub_group_local_id();
  __global const uint *q = (__global const uint *)row;
  __global const half *s = (__global const half *)(row + K / 2);
  __global const uchar *zb = row + K / 2 + K / 64;
  float acc = 0.0f;
  for (uint k = k0; k < k1; k += 128) {
    const uint w = intel_sub_group_block_read(q + k / 8);
    const uint g = k / 128;
    __local const float *xk = x + k + 8 * lane;
    float4 lo, hi;
    q4z_x8(w, q4a_zero(zb, g), &lo, &hi);
    acc = fma(dot(lo, vload4(0, xk)) + dot(hi, vload4(0, xk + 4)), vload_half(g, s), acc);
  }
  return acc;
}

// Rows 0 .. M - 1 (M <= 8) of X (stride ldx) against one weight row over [k0, k1): every word dequantized once.
inline void q4a_dot_m(__global const uchar *row, uint K, __global const ushort *X, uint ldx, uint M, uint k0, uint k1,
                      float *acc) {
  const uint lane = get_sub_group_local_id();
  __global const uint *q = (__global const uint *)row;
  __global const half *s = (__global const half *)(row + K / 2);
  __global const uchar *zb = row + K / 2 + K / 64;
  uint k = k0;
  for (; k + 1024 <= k1; k += 1024) {
    const uint8 w = intel_sub_group_block_read8(q + k / 8);
    Q4A_SZ8(s, zb, k / 128, sv, zf)
#define QSTEPM(J, WJ, SJ)                                                                     \
  {                                                                                           \
    float4 lo, hi;                                                                            \
    q4z_x8(WJ, zf[J], &lo, &hi);                                                              \
    for (uint m = 0; m < 8; m++)                                                              \
      if (m < M) {                                                                            \
        __global const ushort *xk = X + (ulong)m * ldx + k + 128 * (J) + 8 * lane;            \
        acc[m] = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), SJ, acc[m]);            \
      }                                                                                       \
  }
    QSTEPM(0, w.s0, sv.s0) QSTEPM(1, w.s1, sv.s1) QSTEPM(2, w.s2, sv.s2) QSTEPM(3, w.s3, sv.s3)
    QSTEPM(4, w.s4, sv.s4) QSTEPM(5, w.s5, sv.s5) QSTEPM(6, w.s6, sv.s6) QSTEPM(7, w.s7, sv.s7)
#undef QSTEPM
  }
#define QSTEPM1(J, WJ)                                                                        \
  {                                                                                           \
    const uint g = k / 128 + (J);                                                             \
    float4 lo, hi;                                                                            \
    q4z_x8(WJ, q4a_zero(zb, g), &lo, &hi);                                                    \
    const float sc = vload_half(g, s);                                                        \
    for (uint m = 0; m < 8; m++)                                                              \
      if (m < M) {                                                                            \
        __global const ushort *xk = X + (ulong)m * ldx + k + 128 * (J) + 8 * lane;            \
        acc[m] = fma(dot(lo, q4a_bf4(xk)) + dot(hi, q4a_bf4(xk + 4)), sc, acc[m]);            \
      }                                                                                       \
  }
  for (; k + 512 <= k1; k += 512) {
    const uint4 w = intel_sub_group_block_read4(q + k / 8);
    QSTEPM1(0, w.s0) QSTEPM1(1, w.s1) QSTEPM1(2, w.s2) QSTEPM1(3, w.s3)
  }
  for (; k + 256 <= k1; k += 256) {
    const uint2 w = intel_sub_group_block_read2(q + k / 8);
    QSTEPM1(0, w.s0) QSTEPM1(1, w.s1)
  }
  for (; k < k1; k += 128) {
    const uint w = intel_sub_group_block_read(q + k / 8);
    QSTEPM1(0, w)
  }
#undef QSTEPM1
}

// bf16(n - z) of nibbles 2i, 2i + 1 of w, packed (low = k even), for DPAS B operands.
inline uint q4a_bfpair(uint w, uint i, int z) {
  const int n0 = (int)((w >> (8 * i)) & 15u) - z, n1 = (int)((w >> (8 * i + 4)) & 15u) - z;
  return (as_uint((float)n0) >> 16) | (as_uint((float)n1) & 0xffff0000u);
}
// The 32 k of 4 words as the two k16 B operands.
inline void q4a_unit_b(uint4 w, int z, int8 *b0, int8 *b1) {
  *b0 = (int8)(q4a_bfpair(w.s0, 0, z), q4a_bfpair(w.s0, 1, z), q4a_bfpair(w.s0, 2, z), q4a_bfpair(w.s0, 3, z),
               q4a_bfpair(w.s1, 0, z), q4a_bfpair(w.s1, 1, z), q4a_bfpair(w.s1, 2, z), q4a_bfpair(w.s1, 3, z));
  *b1 = (int8)(q4a_bfpair(w.s2, 0, z), q4a_bfpair(w.s2, 1, z), q4a_bfpair(w.s2, 2, z), q4a_bfpair(w.s2, 3, z),
               q4a_bfpair(w.s3, 0, z), q4a_bfpair(w.s3, 1, z), q4a_bfpair(w.s3, 2, z), q4a_bfpair(w.s3, 3, z));
}

#endif
