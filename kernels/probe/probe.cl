// P0 probes: launch gaps, read bandwidth, >4 GB addressing.

// Does nothing observable; used to time launch and dependency overhead.
__kernel void empty(__global uint *p) {
  if (get_global_id(0) == 0x7fffffffu) p[0] = 1u;
}

// Pure read with sub-group block reads: each sub-group streams 16 lanes x 8 uints = 512 B per step,
// grid-stride over the buffer. The xor keeps the loads alive; the store almost never happens.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void read_block(__global const uint *src, ulong n_uint, __global uint *out) {
  const ulong sg = (ulong)get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const ulong n_sg = (ulong)get_num_groups(0) * get_num_sub_groups();
  const ulong step = 16 * 8;
  uint acc = 0;
  for (ulong base = sg * step; base + step <= n_uint; base += n_sg * step) {
    uint8 v = intel_sub_group_block_read8(src + base);
    acc ^= v.s0 ^ v.s1 ^ v.s2 ^ v.s3 ^ v.s4 ^ v.s5 ^ v.s6 ^ v.s7;
  }
  if (acc == 0x9e3779b9u) out[0] = acc;
}

// Pure read with plain per-lane uint4 loads, grid-stride, coalesced across the sub-group.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void read_vec(__global const uint4 *src, ulong n_vec, __global uint *out) {
  const ulong gid = get_global_id(0);
  const ulong n = get_global_size(0);
  uint4 acc = (uint4)(0);
  for (ulong i = gid; i < n_vec; i += n) acc ^= src[i];
  uint r = acc.x ^ acc.y ^ acc.z ^ acc.w;
  if (r == 0x9e3779b9u) out[0] = r;
}

// Reads one uint at a 64-bit index: checks stateless addressing beyond 4 GB.
__kernel void peek(__global const uint *src, ulong idx, __global uint *out) {
  if (get_global_id(0) == 0) out[0] = src[idx];
}
