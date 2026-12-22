#include "kernels.h"
#include "reduce.cuh"

namespace glimmer {
namespace {
__global__ void lookup(Matrix table, const int* ids, BF* x, const BF* media) {
  int token = blockIdx.x;
  int row = ids[token];
  x += token * Hidden;
  if (row < 0) {  // Negative internal IDs point to already normalized image features.
    for (int i = threadIdx.x; i < Hidden; i += blockDim.x) x[i] = media[size_t(-row - 1) * Hidden + i];
    return;
  }
  float sq = 0;
  for (int i = threadIdx.x; i < Hidden; i += blockDim.x) {
    int group = row * (Hidden / 256) + i / 256;
    unsigned word = table.codes[row * (Hidden / 8) + i / 8];
    float code = (word >> (4 * (i % 8))) & 15;
    float y = bf((code + float(table.offset[group])) * float(table.scale[group]));
    x[i] = y;
    sq += y * y;
  }
  float inv = rsqrtf(block_reduce(sq) / Hidden + 1e-5f);
  for (int i = threadIdx.x; i < Hidden; i += blockDim.x) x[i] = float(x[i]) * inv;
}
template <bool Residual, bool Centered>
__global__ void rms(const BF* x, BF* out, const BF* weight) {
  x += blockIdx.x * Hidden;
  out += blockIdx.x * Hidden;
  float sq = 0;
#pragma unroll
  for (int i = threadIdx.x; i < Hidden; i += 512) {
    float v = x[i];
    sq += v * v;
  }
  float inv = rsqrtf(block_reduce(sq) / Hidden + (Residual ? 1e-8f : 1e-5f));
#pragma unroll
  for (int i = threadIdx.x; i < Hidden; i += 512) {
    float y = (float(x[i]) * inv) * (float(weight[i]) + (Centered ? 1.f : 0.f));
    out[i] = Residual ? float(out[i]) + bf(y) : y;
  }
}
__device__ __forceinline__ void store_codes(int i, int t, int groups, Activations a, uint4 data,
                                            float scale) {
  const auto* values = reinterpret_cast<const BF*>(&data);
  unsigned lo = 0, hi = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int v0 = __float2int_rn(float(values[2 * j]) / scale);
    int v1 = __float2int_rn(float(values[2 * j + 1]) / scale);
    lo |= unsigned(max(-127, min(127, v0)) & 255) << (8 * j);
    hi |= unsigned(max(-127, min(127, v1)) & 255) << (8 * j);
  }
  int index = i;
  if (gridDim.x > 1)
    index = (t / 8 * groups + i / 32) * 256 + (i / 16 % 2) * 128 + (i / 2 % 2) * 64 + (t % 8) * 8 +
            (i / 4 % 4) * 2 + i % 2;
  if (split_bytes(gridDim.x)) {
    unsigned high = ((lo >> 4) & 0x0f0f0f0f) | (hi & 0xf0f0f0f0);
    unsigned low = (lo & 0x0f0f0f0f) | ((hi << 4) & 0xf0f0f0f0);
    unsigned adjacent_high = __shfl_xor_sync(0xffffffff, high, 1);
    unsigned adjacent_low = __shfl_xor_sync(0xffffffff, low, 1);
    if (!(index & 1))
      reinterpret_cast<uint4*>(a.codes)[index / 2] = make_uint4(high, adjacent_high, low, adjacent_low);
  } else
    a.codes[index] = make_int2(int(lo), int(hi));
  int sum = __dp4a(0x01010101, int(lo), __dp4a(0x01010101, int(hi), 0));
  sum = __reduce_add_sync(0xffffffff, sum);
  if ((i & 31) == 0) a.sums[i / 32 * gridDim.x + t] = sum;
}

// Keep the post-norm, residual sum and next pre-norm in registers. Preserve
// both model rounding points and the original 512-thread sum order. Small
// batches have room for the weights in registers before the first reduction.
template <bool Preload>
__global__ void residual_quant(const BF* x, BF* res, const BF* after, const BF* before, Activations a) {
  int t = blockIdx.x;
  x += t * Hidden;
  res += t * Hidden;
  constexpr int count = Hidden / 512;
  float v[count], w[count], prev[count], weights[count], sq = 0;
#pragma unroll
  for (int j = 0; j < count; ++j) {
    int i = threadIdx.x + j * 512;
    v[j] = x[i];
    sq += v[j] * v[j];
    if (Preload) {
      w[j] = float(after[i]) + 1.f;
      prev[j] = res[i];
      weights[j] = float(before[i]) + 1.f;
    }
  }
  float inv = rsqrtf(block_reduce(sq) / Hidden + 1e-8f);
  sq = 0;
#pragma unroll
  for (int j = 0; j < count; ++j) {
    int i = threadIdx.x + j * 512;
    if (!Preload) {
      w[j] = float(after[i]) + 1.f;
      prev[j] = res[i];
      weights[j] = float(before[i]) + 1.f;
    }
    v[j] = bf(prev[j] + bf(v[j] * inv * w[j]));
    res[i] = v[j];
    sq += v[j] * v[j];
  }
  __syncthreads();
  inv = rsqrtf(block_reduce(sq) / Hidden + 1e-5f);
  float peak = 0;
  __shared__ uint4 data[Hidden / 8];
#pragma unroll
  for (int j = 0; j < count; ++j) {
    int i = threadIdx.x + j * 512;
    BF out = v[j] * inv * weights[j];
    reinterpret_cast<BF*>(data)[i] = out;
    peak = fmaxf(peak, fabsf(float(out)));
  }
  float scale = float(__float2half(fmaxf(block_reduce<true>(peak) / 127.f, 0x1p-24f)));
  if (!threadIdx.x) a.scale[t] = scale;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int i = threadIdx.x + j * 512;
    if (i < Hidden / 8) store_codes(i, t, Hidden / 256, a, data[i], scale);
  }
}
template <int Width, int Threads>
__global__ void gate_quant(const BF* x, const BF* g, Activations a) {
  static_assert(Width % (8 * Threads) == 0 && Threads % 32 == 0);
  constexpr int parts = Width / 8 / Threads;
  int t = blockIdx.x;
  const auto* v = reinterpret_cast<const uint4*>(x + t * Width);
  const auto* gate = reinterpret_cast<const uint4*>(g + t * Width);
  uint4 buf[parts];
  float peak = 0;
#pragma unroll
  for (int j = 0; j < parts; ++j) {
    int i = threadIdx.x + j * Threads;
    buf[j] = v[i];
    BF* row = reinterpret_cast<BF*>(&buf[j]);
    uint4 m = gate[i];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float y = float(reinterpret_cast<BF*>(&m)[k]);
      row[k] = float(row[k]) * bf(Width == FF ? y * sigmoid(y) : sigmoid(y));
      peak = fmaxf(peak, fabsf(float(row[k])));
    }
  }
  float scale = float(__float2half(fmaxf(block_reduce<true>(peak) / 127.f, 0x1p-24f)));
  if (!threadIdx.x) a.scale[t] = scale;
#pragma unroll
  for (int j = 0; j < parts; ++j)
    store_codes(threadIdx.x + j * Threads, t, Width / 256, a, buf[j], scale);
}
__global__ void to_int8(const BF* x, Activations a, int groups) {
  int t = blockIdx.x;
  int width = groups * 256;
  x += t * width;
  float peak = 0;
  for (int i = threadIdx.x; i < width; i += blockDim.x) peak = fmaxf(peak, fabsf(float(x[i])));
  float scale = float(__float2half(fmaxf(block_reduce<true>(peak) / 127.f, 0x1p-24f)));
  if (threadIdx.x == 0) a.scale[t] = scale;
  for (int i = threadIdx.x; i < width / 8; i += blockDim.x) {
    uint4 data = reinterpret_cast<const uint4*>(x)[i];
    store_codes(i, t, groups, a, data, scale);
  }
}
template <bool Silu>
__global__ void nonlinear(BF* v, const BF* g, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float x = float(g[i]);
  v[i] = float(v[i]) * bf(Silu ? x * sigmoid(x) : sigmoid(x));
}
__global__ void softcap(const BF* in, float* out, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    float z = bf(float(in[i]) * 0.19611613513818404f);
    out[i] = bf(20.f * bf(tanhf(bf(z / 20.f))));
  }
}
__global__ void narrow(const float* in, BF* out, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = in[i];
}
}  // namespace
__global__ void save_layer(const uint4* src, uint4* dst, int slot, const int* pos) {
  int t = blockIdx.x;
  int row = ((*pos + t) % Ring) * FeatureCount + slot;
  for (int i = threadIdx.x; i < Hidden / 8; i += blockDim.x)
    dst[row * (Hidden / 8) + i] = src[t * (Hidden / 8) + i];
}
void save_features(cudaStream_t s, const BF* x, BF* ring, int slot, int n, const int* pos) {
  save_layer<<<n, 256, 0, s>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(ring), slot,
                               pos);
}
void embeddings(cudaStream_t s, Matrix table, const int* ids, BF* x, int n, const BF* media) {
  lookup<<<n, 512, 0, s>>>(table, ids, x, media);
}
void norm(cudaStream_t s, const BF* in, BF* out, const BF* w, int n, bool residual, bool centered) {
  if (residual)
    rms<true, true><<<n, 512, 0, s>>>(in, out, w);
  else if (centered)
    rms<false, true><<<n, 512, 0, s>>>(in, out, w);
  else
    rms<false, false><<<n, 512, 0, s>>>(in, out, w);
}
void residual_quantize(cudaStream_t s, const BF* in, BF* residual, const BF* after, const BF* before,
                       Activations a, int n) {
  if (n <= 128)
    residual_quant<true><<<n, 512, 0, s>>>(in, residual, after, before, a);
  else
    residual_quant<false><<<n, 512, 0, s>>>(in, residual, after, before, a);
}
void gate_quantize(cudaStream_t s, const BF* x, const BF* g, Activations a, int n, bool swiglu) {
  if (!swiglu)
    gate_quant<Q, 512><<<n, 512, 0, s>>>(x, g, a);
  else if (n <= 128)
    gate_quant<FF, 832><<<n, 832, 0, s>>>(x, g, a);
  else
    gate_quant<FF, 416><<<n, 416, 0, s>>>(x, g, a);
}
void quantize(cudaStream_t s, const BF* x, Activations a, int n, int width) {
  to_int8<<<n, 512, 0, s>>>(x, a, width / 256);
}
void gate(cudaStream_t s, BF* v, const BF* g, int n, int width, bool swiglu) {
  if (swiglu)
    nonlinear<true><<<(n * width + 255) / 256, 256, 0, s>>>(v, g, n * width);
  else
    nonlinear<false><<<(n * width + 255) / 256, 256, 0, s>>>(v, g, n * width);
}
void finish(cudaStream_t s, const BF* head, float* logits, int n) {
  softcap<<<(n * Vocab + 255) / 256, 256, 0, s>>>(head, logits, n * Vocab);
}
void pack_scores(cudaStream_t s, const float* logits, BF* packed, int n) {
  narrow<<<(n * Vocab + 255) / 256, 256, 0, s>>>(logits, packed, n * Vocab);
}
}  // namespace glimmer
