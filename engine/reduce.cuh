#pragma once
#include "device.h"
namespace glimmer {
__device__ __forceinline__ float bf(float x) {
  return __bfloat162float(__float2bfloat16(x));
}
__device__ __forceinline__ float sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int off = 16; off > 0; off /= 2) x += __shfl_xor_sync(0xffffffff, x, off);
  return x;
}
template <bool Max>
__device__ __forceinline__ float warp_reduce(float x) {
#pragma unroll
  for (int off = 16; off > 0; off /= 2) {
    float y = __shfl_xor_sync(0xffffffff, x, off);
    x = Max ? fmaxf(x, y) : fminf(x, y);
  }
  return x;
}
template <bool Max = false>
__device__ __forceinline__ float block_reduce(float x) {
  __shared__ float sums[32];
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  x = Max ? warp_reduce<true>(x) : warp_sum(x);
  if (!lane) sums[warp] = x;
  __syncthreads();
  if (!warp) {
    float y = lane < blockDim.x / 32 ? sums[lane] : 0.f;
    y = Max ? warp_reduce<true>(y) : warp_sum(y);
    if (!lane) sums[0] = y;
  }
  __syncthreads();
  return sums[0];
}
__device__ __forceinline__ unsigned pack_bf(float a, float b) {
  auto pair = __floats2bfloat162_rn(a, b);
  return reinterpret_cast<const unsigned&>(pair);
}
}  // namespace glimmer
