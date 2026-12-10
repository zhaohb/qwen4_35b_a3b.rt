// Qwen4 MTP head kernels (P8), own module. The MTP decoder layer itself runs on the decode kernels.
#include "q4common.h"

// e = embedding row of the control block's token (one stream).
__kernel void mtp_embed(__global const ushort *emb, __global ushort *e, uint H, __global const Ctl *ctl) {
  const uint i = get_global_id(0);
  if (i < H) e[i] = emb[(ulong)ctl->token * H + i];
}

// R[s][i] = bf16(E[i] + Y[s][i]): the projected embedding added to every projected backbone stream
// (vLLM qwen4_exp MTP residual_linear_shared: bf16 tensors added in bf16).
__kernel void mtp_combine(__global const ushort *E, __global const ushort *Y, __global ushort *R, uint H, uint hc) {
  const uint g = get_global_id(0);
  if (g >= H * hc) return;
  R[g] = to_bf(bf(E[g % H]) + bf(Y[g]));
}

#define SG 16
inline float4 bf4m(__global const ushort *p) {
  const ushort4 v = vload4(0, p);
  return (float4)(bf(v.x), bf(v.y), bf(v.z), bf(v.w));
}

// Draft head (P8): the int8 head over a reduced vocabulary, rows [0, n1) and [s2, s2 + n2) (the BPE ranks are in
// merge order, so the low ids are the frequent tokens; the second range holds the control tokens). Same per-row
// arithmetic as gemv_i8_head_amax; each work-group writes its best (value, absolute row), ties to the lower row.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void draft_head_amax(__global const uint *Q, __global const float *scale, __global const ushort *x, uint n1,
                              uint s2, uint n2, uint K, __global float *bv, __global uint *bi, __global float *ps
#ifdef WQ4A
                              , __global const float *zp  // OpenVINO's head: a zero point per row
#endif
                              ) {
  __local float lv[16];
  __local uint li[16];
  const uint g = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  float val = -INFINITY;
  uint n = 0xffffffffu;
  if (g < n1 + n2) {
    n = g < n1 ? g : s2 + (g - n1);
    const uint kw = K / 4;
    __global const uint *row = Q + (ulong)n * kw;
    float acc = 0.0f;
#ifdef WQ4A
    const float z = zp[n];
#define HQ4(W) (convert_float4(as_char4(W)) - z)
#else
#define HQ4(W) convert_float4(as_char4(W))
#endif
    for (uint u = 0; u < kw; u += 128) {
      const uint8 w = intel_sub_group_block_read8(row + u);
      const uint b = u + lane;
#define STEP(J, WJ) acc += dot(HQ4(WJ), bf4m(x + 4 * (b + 16 * (J))));
      STEP(0, w.s0) STEP(1, w.s1) STEP(2, w.s2) STEP(3, w.s3) STEP(4, w.s4) STEP(5, w.s5) STEP(6, w.s6) STEP(7, w.s7)
#undef STEP
    }
#undef HQ4
    acc = sub_group_reduce_add(acc);
    val = bf(to_bf(acc * scale[n]));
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
    // softmax partial of the work-group's rows relative to its maximum (the draft's probability on the host)
    float sum = 0.0f;
    for (uint q = 0; q < get_num_sub_groups(); q++) sum += exp(lv[q] - b);
    ps[get_group_id(0)] = sum;
  }
}
