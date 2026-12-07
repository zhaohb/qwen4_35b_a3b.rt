// P0 probe (3): routed-expert GEMV on MXFP8 weights (E4M3 bytes, one E8M0 scale per 32 along K), M = 1.
// Rows of the 8 selected experts; one sub-group owns ROWS rows of one expert. Lanes read 4 bytes
// (4 consecutive k) per uint with sub-group block reads: lane i, step j -> k = 4*(16j + i) .. +3.
//
// Exact decode (no precision change): two bytes at a time by integer shifts into fp16 bit patterns
// (value * 2^-8, the 2^8 folded into the scale), fp16 used only as a lossless container and converted to
// fp32 before the FMA ("half2-packed shift decode", proven on PTL). DECODE=0 decodes one byte at a time.
#ifndef ROWS
#define ROWS 2
#endif
#ifndef DECODE
#define DECODE 1
#endif

// E8M0 scale code -> 2^(code-127) * 2^8 (the decode's 2^-8 folded in).
inline float e8m0_x256(uchar s) { return as_float(((uint)s + 8u) << 23); }

inline float4 dec4(uint w) {
#if DECODE == 1
  const uint lo = w & 0x00FF00FFu;         // bytes 0 and 2
  const uint hi = (w >> 8) & 0x00FF00FFu;  // bytes 1 and 3
  const uint hlo = ((lo & 0x007F007Fu) << 7) | ((lo & 0x00800080u) << 8);
  const uint hhi = ((hi & 0x007F007Fu) << 7) | ((hi & 0x00800080u) << 8);
  const float2 a = convert_float2(as_half2(hlo));
  const float2 b = convert_float2(as_half2(hhi));
  return (float4)(a.x, b.x, a.y, b.y);
#else
  float4 r;
  uint b;
  b = w & 0xFF; r.x = convert_float(as_half((ushort)(((b & 0x7F) << 7) | ((b & 0x80) << 8))));
  b = (w >> 8) & 0xFF; r.y = convert_float(as_half((ushort)(((b & 0x7F) << 7) | ((b & 0x80) << 8))));
  b = (w >> 16) & 0xFF; r.z = convert_float(as_half((ushort)(((b & 0x7F) << 7) | ((b & 0x80) << 8))));
  b = w >> 24; r.w = convert_float(as_half((ushort)(((b & 0x7F) << 7) | ((b & 0x80) << 8))));
  return r;
#endif
}

// W: expert pool [n_experts][rows_per_expert][K] bytes; S: scales [n_experts][rows_per_expert][K/32];
// ids: the 8 selected experts; x: fp32 activation [K]; y: [8][rows_per_expert].
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void moe_fp8(__global const uint *W, __global const uchar *S, __global const int *ids,
                      __global const float4 *x, __global float *y, uint rows_per_expert, uint K) {
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint blocks = rows_per_expert / ROWS;
  const uint e = sg / blocks;
  if (e >= 8) return;
  const uint r0 = (sg % blocks) * ROWS;
  const ulong expert = (ulong)ids[e] * rows_per_expert;
  const uint lane = get_sub_group_local_id();
  const uint kw = K / 4;  // uints per row
  float acc[ROWS];
  for (int r = 0; r < ROWS; r++) acc[r] = 0.0f;
  for (uint u = 0; u < kw; u += 128) {  // 16 lanes x 8 uints = 512 k per step
    for (int r = 0; r < ROWS; r++) {
      const ulong row = expert + r0 + r;
      const uint8 w = intel_sub_group_block_read8(W + row * kw + u);
      __global const uchar *srow = S + row * (K / 32);
      const uint base = u + lane;
      float4 xv;
      float d;
#define STEP(J, WJ)                                                                                      \
  xv = x[base + 16 * (J)];                                                                               \
  d = dot(dec4(WJ), xv);                                                                                 \
  acc[r] = fma(d, e8m0_x256(srow[((base + 16 * (J)) * 4) / 32]), acc[r]);
      STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3)
      STEP(4, w.s4) STEP(5, w.s5) STEP(6, w.s6) STEP(7, w.s7)
#undef STEP
    }
  }
  for (int r = 0; r < ROWS; r++) {
    const float s = sub_group_reduce_add(acc[r]);
    if (lane == 0) y[e * rows_per_expert + r0 + r] = s;
  }
}
