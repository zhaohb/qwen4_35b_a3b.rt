// P0 probe (7): DPAS and 2D block IO on Xe3, sub-group 16.
// DPAS bf16: C (8 x 16) += A (8 x 16) B (16 x 16). Lane n holds A[m][k = n] in a[m], the B column n as
// packed pairs b[j] = B[2j][n] | B[2j+1][n] << 16 (VNNI), and C[m][n] in c[m].

// One 8x16x16 product with operands loaded by hand (layout check). A: [8][16], B: [16][16] row-major bf16.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dpas_manual(__global const ushort *A, __global const ushort *B, __global float *C) {
  const uint n = get_sub_group_local_id();
  short8 a;
  int8 b;
  for (int m = 0; m < 8; m++) a[m] = (short)A[m * 16 + n];
  for (int j = 0; j < 8; j++) b[j] = (int)((uint)B[(2 * j) * 16 + n] | ((uint)B[(2 * j + 1) * 16 + n] << 16));
  const float8 c = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, (float8)(0.0f));
  for (int m = 0; m < 8; m++) C[m * 16 + n] = c[m];
}

// Same product with operands from 2D block reads; A and B are stored 32 columns wide (64-byte rows, the
// minimum 2D-block width) and the first 16 columns are used.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dpas_block2d(__global const ushort *A, __global const ushort *B, __global float *C) {
  const uint n = get_sub_group_local_id();
  ushort a_raw[8];
  uint b_raw[8];
  intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A, 64, 8, 64, (int2)(0, 0), a_raw);
  intel_sub_group_2d_block_read_transform_16b_16r16x1c((__global void *)B, 64, 16, 64, (int2)(0, 0), b_raw);
  short8 a;
  int8 b;
  for (int m = 0; m < 8; m++) a[m] = (short)a_raw[m];
  for (int j = 0; j < 8; j++) b[j] = (int)b_raw[j];
  const float8 c = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, (float8)(0.0f));
  for (int m = 0; m < 8; m++) C[m * 16 + n] = c[m];
}

// fp16 variant of the manual product (for the E4M3 -> fp16 DPAS fallback).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dpas_manual_f16(__global const ushort *A, __global const ushort *B, __global float *C) {
  const uint n = get_sub_group_local_id();
  short8 a;
  int8 b;
  for (int m = 0; m < 8; m++) a[m] = (short)A[m * 16 + n];
  for (int j = 0; j < 8; j++) b[j] = (int)((uint)B[(2 * j) * 16 + n] | ((uint)B[(2 * j + 1) * 16 + n] << 16));
  const float8 c = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));
  for (int m = 0; m < 8; m++) C[m * 16 + n] = c[m];
}

// DPAS throughput with register-resident operands: 8 independent accumulators per sub-group.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dpas_peak(__global float *out, uint iters) {
  const uint n = get_sub_group_local_id();
  short8 a = (short8)((short)(0x3f80 + n));
  int8 b = (int8)((int)(0x3f803f80 + n));
  float8 c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
  for (uint i = 0; i < iters; i++) {
    c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c0);
    c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c1);
    c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c2);
    c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c3);
    c4 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c4);
    c5 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c5);
    c6 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c6);
    c7 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c7);
  }
  const float8 s = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
  const float t = s.s0 + s.s1 + s.s2 + s.s3 + s.s4 + s.s5 + s.s6 + s.s7;
  if (t == 1234.5f) out[0] = t;
}
