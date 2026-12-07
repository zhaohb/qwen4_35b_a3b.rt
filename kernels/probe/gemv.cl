// P0 probe (4): BF16 GEMV, M = 1, weights in the checkpoint's own [N][K] row-major layout.
// One sub-group owns ROWS consecutive rows and one K slice: lanes stream the row with sub-group block reads
// (lane i gets elements 16j+i), multiply by x read the same way, and reduce across lanes once per row.
// With kslices > 1 each slice writes its own partial y[slice][n] (no atomics; summed by the consumer).
#ifndef ROWS
#define ROWS 1
#endif

inline float bf16f(ushort b) { return as_float(((uint)b) << 16); }

#define FMA8(acc, w, x)                                                                                  \
  acc = fma(bf16f(w.s0), bf16f(x.s0), acc);                                                              \
  acc = fma(bf16f(w.s1), bf16f(x.s1), acc);                                                              \
  acc = fma(bf16f(w.s2), bf16f(x.s2), acc);                                                              \
  acc = fma(bf16f(w.s3), bf16f(x.s3), acc);                                                              \
  acc = fma(bf16f(w.s4), bf16f(x.s4), acc);                                                              \
  acc = fma(bf16f(w.s5), bf16f(x.s5), acc);                                                              \
  acc = fma(bf16f(w.s6), bf16f(x.s6), acc);                                                              \
  acc = fma(bf16f(w.s7), bf16f(x.s7), acc);

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_bf16(__global const ushort *W, __global const ushort *x, __global float *y, uint N, uint K,
                        uint kslices) {
  const uint sg = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint nblocks = (N + ROWS - 1) / ROWS;
  const uint slice = sg / nblocks;
  const uint n0 = (sg % nblocks) * ROWS;
  if (slice >= kslices) return;
  const uint klen = K / kslices;
  const uint k0 = slice * klen;
  float acc[ROWS];
  for (int r = 0; r < ROWS; r++) acc[r] = 0.0f;
  for (uint k = k0; k < k0 + klen; k += 128) {
    const ushort8 xv = intel_sub_group_block_read_us8(x + k);
    for (int r = 0; r < ROWS; r++) {
      const uint n = min(n0 + r, N - 1);
      const ushort8 wv = intel_sub_group_block_read_us8(W + (ulong)n * K + k);
      FMA8(acc[r], wv, xv);
    }
  }
  for (int r = 0; r < ROWS; r++) {
    const float s = sub_group_reduce_add(acc[r]);
    if (get_sub_group_local_id() == 0 && n0 + r < N) y[(ulong)slice * N + n0 + r] = s;
  }
}
