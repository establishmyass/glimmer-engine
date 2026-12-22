#pragma once
#include "reduce.cuh"
namespace glimmer {
__device__ __forceinline__ void mma16(float* y, unsigned a, unsigned b, unsigned c, unsigned d,
                                      unsigned e, unsigned f) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(y[0]), "+f"(y[1]), "+f"(y[2]), "+f"(y[3])
      : "r"(a), "r"(b), "r"(c), "r"(d), "r"(e), "r"(f));
}
__device__ __forceinline__ float max4(float x) {
  x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
  return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
}
__device__ __forceinline__ float sum4(float x) {
  x += __shfl_xor_sync(0xffffffff, x, 1);
  return x + __shfl_xor_sync(0xffffffff, x, 2);
}
// V is staged with an XOR of vector and row indices. The transposed
// load supplies the V operands of two neighboring MMAs.
__device__ __forceinline__ uint4 transpose_values(const uint4 (*values)[16], int shift, int group) {
  int time = threadIdx.x % 16 + shift, d = 2 * group + threadIdx.x % 32 / 16;
  unsigned ptr = __cvta_generic_to_shared(&values[time][d ^ (time % 8)]);
  uint4 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(ptr));
  return v;
}
__device__ __forceinline__ void accumulate_pair(float accum[16][4], int group, unsigned weights[2][2],
                                                uint4 v) {
  mma16(accum[group * 2], weights[0][0], weights[1][0], weights[0][1], weights[1][1], v.x, v.y);
  mma16(accum[group * 2 + 1], weights[0][0], weights[1][0], weights[0][1], weights[1][1], v.z, v.w);
}
__device__ __forceinline__ void apply_values(const uint4 (*values)[16], int shift,
                                             unsigned weights[2][2], float accum[16][4]) {
#pragma unroll
  for (int group = 0; group < 8; ++group) {
    accumulate_pair(accum, group, weights, transpose_values(values, shift, group));
  }
}
}  // namespace glimmer
