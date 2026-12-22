#pragma once
// Included in attention.cu after the packed KV and partial-reduction helpers.
// This path is only for complete text prefill blocks. It never changes the
// Q4 global cache, the local layers, or any decode/verification arithmetic.
namespace fast_prefill {
constexpr int Warps = 4, Group = 2 * Warps, Stages = 4, Splits = 8, Step = 1024;
static_assert(MaxWarps >= Step * Splits && 32 % Group == 0 && Step % Group == 0);
constexpr float InvRootDim = .08838834764831845f;
constexpr float Log2E = 1.4426950408889634f;
constexpr int ProbabilityBits = 8;
constexpr float ValueScale = 8.f, ProbabilityScale = float(1 << ProbabilityBits);
struct alignas(128) Tile {
  uint4 k[4][2][32];
  uint4 v[8][32];
};
static_assert(sizeof(Tile) == 8192);
static_assert(sizeof(Tile) + 32 * sizeof(float) == fast_staging_elements(32) * sizeof(BF));

__device__ __forceinline__ unsigned pack_i8(float a, float b, float c, float d, float mul) {
  int x = __float2int_rn(a * mul), y = __float2int_rn(b * mul), z = __float2int_rn(c * mul),
      w = __float2int_rn(d * mul);
  return __byte_perm(__byte_perm(x, y, 0x4440), __byte_perm(z, w, 0x4440), 0x5410);
}
__device__ __forceinline__ unsigned pack_fp8(float a, float b, float c, float d) {
  unsigned short x, y;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(x) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(y) : "f"(c), "f"(d));
  return x | (unsigned(y) << 16);
}

// Each half warp reconstructs one 128-channel row in the same BF16
// representation used by decode. Scale each K row separately. A single
// transpose here serves every query block that subsequently reads V.
__global__ void stage_head(Tile* banks, float* scales, Cache cache, int length, int kv,
                           SparseRange range) {
  int row = threadIdx.x / 16, d = threadIdx.x % 16, lane = threadIdx.x % 32;
  int t = min(int(blockIdx.x) * 32 + row, length - 1);
  if (range.index && t >= SparseHeader) {
    int skip = range.omitted();
    t = t < range.end - skip ? range.index->keys[kv][t - SparseHeader] : t + skip;
  }
  auto& dst = banks[blockIdx.x];
  uint4 vk = load8<true>(cache, kv, t, d);
  uint4 vv = load8<true>(cache, kv + 2, t, d);
  float k[8], v[8], amax = 1e-6f;
#pragma unroll
  for (int x = 0; x < 8; x++) {
    k[x] = float(reinterpret_cast<BF*>(&vk)[x]);
    v[x] = float(reinterpret_cast<BF*>(&vv)[x]) * ValueScale;
    amax = fmaxf(amax, fabsf(k[x]));
  }
#pragma unroll
  for (int s = 8; s > 0; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, s));
  float mul = __fdividef(127.f, amax);
  __shared__ unsigned keys[32][33];
  keys[row][d * 2] = pack_i8(k[0], k[1], k[2], k[3], mul);
  keys[row][d * 2 + 1] = pack_i8(k[4], k[5], k[6], k[7], mul);
  __shared__ unsigned vf[32][33];
  vf[row][d * 2] = pack_fp8(v[0], v[1], v[2], v[3]);
  vf[row][d * 2 + 1] = pack_fp8(v[4], v[5], v[6], v[7]);
  __syncthreads();
  // FP8 probability fragments consume four adjacent keys in a lane.
  if (threadIdx.x < 256) {
    int j = threadIdx.x / 64, h = threadIdx.x / 32 % 2, r = lane / 4, c = lane % 4;
    int tr = j / 2 * 16 + 4 * (r / 2) + 2 * (j % 2) + r % 2;
    int u = h * 16 + c;
    dst.k[j][h][lane] = make_uint4(keys[tr][u], keys[tr][u + 4], keys[tr][u + 8], keys[tr][u + 12]);
  }
  if (!d) {
    int slot = row / 16 * 16 + (row % 4 / 2) * 8 + row % 16 / 4 * 2 + row % 2;
    scales[blockIdx.x * 32 + slot] = amax * (1.f / 127.f);
  }
  if (threadIdx.x < 256) {
    int g = threadIdx.x / 32;
    auto col = [&](int u, int time) {
      int dim = g * 16 + u * 8 + lane / 4, t = (lane % 4) * 4 + time;
      int i = dim / 4, q = dim % 4;
      unsigned a = __byte_perm(vf[t][i], vf[t + 1][i], 0x40 + q * 0x11);
      unsigned b = __byte_perm(vf[t + 2][i], vf[t + 3][i], 0x40 + q * 0x11);
      return __byte_perm(a, b, 0x5410);
    };
    dst.v[g][lane] = make_uint4(col(0, 0), col(0, 16), col(1, 0), col(1, 16));
  }
}

__device__ __forceinline__ void query_key(int* t, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                          unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+r"(t[0]), "+r"(t[1]), "+r"(t[2]), "+r"(t[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void probability_value(float* t, unsigned a0, unsigned a1, unsigned a2,
                                                  unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(t[0]), "+f"(t[1]), "+f"(t[2]), "+f"(t[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float exp2fast(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(x));
  return r;
}

// Each state holds the 16 query heads sharing a KV head. INT8 dot
// products accumulate in INT32. Keep softmax statistics and the running
// output in FP32. Only the probability and V operands use E4M3.
struct State {
  unsigned q[2][8];
  float query_scale[2];
  float accum[16][4] = {};
  float mass[2] = {};
  float peak[2] = {-1e25f, -1e25f};
  __device__ __forceinline__ State(const BF* src) {
    int r = threadIdx.x % 32 / 4, c = threadIdx.x % 4;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      uint2 a[8];
      float m = 1e-6f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        a[j] = reinterpret_cast<const uint2*>(src + (i * 8 + r) * Dim)[4 * j + c];
#pragma unroll
        for (int y = 0; y < 4; ++y) m = fmaxf(m, fabsf(float(reinterpret_cast<const BF*>(&a[j])[y])));
      }
      m = max4(m);
      query_scale[i] = m * (InvRootDim * Log2E / 127.f);
      float f = __fdividef(127.f, m);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        auto* b = reinterpret_cast<const BF*>(&a[j]);
        q[i][j] = pack_i8(float(b[0]), float(b[1]), float(b[2]), float(b[3]), f);
      }
    }
  }
  __device__ __forceinline__ void update(const Tile& tile, const float* scales, int left) {
    int lane = threadIdx.x % 32, c = lane % 4;
    float weights[2][8];
    // Interleave four independent MMA chains while the key loads complete.
    int products[4][4] = {};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        auto* t = products[j];
        auto b = tile.k[j][g][lane];
        query_key(t, q[0][4 * g], q[1][4 * g], q[0][4 * g + 1], q[1][4 * g + 1], b.x, b.y);
        query_key(t, q[0][4 * g + 2], q[1][4 * g + 2], q[0][4 * g + 3], q[1][4 * g + 3], b.z, b.w);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      auto* t = products[j];
      float2 sc = reinterpret_cast<const float2*>(scales)[j * 4 + c];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        weights[i][j * 2] = float(t[2 * i]) * sc.x;
        weights[i][j * 2 + 1] = float(t[2 * i + 1]) * sc.y;
      }
    }
    if (left < 32) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int ix = (j / 4) * 16 + 4 * c + j % 4;
          if (ix >= left) weights[i][j] = -1e25f;
        }
    }
    float factor[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      auto* v = weights[i];
      float hi = peak[i];
#pragma unroll
      for (int j = 0; j < 8; ++j) hi = fmaxf(hi, v[j]);
      hi = max4(hi);
      // Query scale is positive and constant over the row. Find the
      // unscaled peak and fold the FP8 probability scale into exp2.
      float scale = query_scale[i];
      factor[i] = exp2fast((peak[i] - hi) * scale);
      float offset = ProbabilityBits - hi * scale;
      float total = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        v[j] = exp2fast(v[j] * scale + offset);
        total += v[j];
      }
      peak[i] = hi;
      // Each lane tracks its own contribution until the end of the split.
      mass[i] = mass[i] * factor[i] + total * (1.f / ProbabilityScale);
    }
    // Skip rescaling all 64 accumulators when the peak did not change.
    if (!__all_sync(0xffffffff, factor[0] == 1.f && factor[1] == 1.f)) {
#pragma unroll
      for (int g = 0; g < 16; ++g)
#pragma unroll
        for (int j = 0; j < 4; ++j) accum[g][j] *= factor[j / 2];
    }
    unsigned a[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        auto* w = weights[i] + h * 4;
        a[i][h] = pack_fp8(w[0], w[1], w[2], w[3]);
      }
#pragma unroll
    for (int g = 0; g < 8; g++) {
      auto v = tile.v[g][lane];
      probability_value(accum[2 * g], a[0][0], a[1][0], a[0][1], a[1][1], v.x, v.y);
      probability_value(accum[2 * g + 1], a[0][0], a[1][0], a[0][1], a[1][1], v.z, v.w);
    }
  }
  __device__ __forceinline__ void write(float* partial, int t, int split) {
    int r = threadIdx.x % 32 / 4, c = threadIdx.x % 4;
    constexpr float div = 1.f / (ValueScale * ProbabilityScale);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int head = t * 16 + r + 8 * i;
      // The common merge kernel consumes natural logarithms.
      float* dst = partial_row(partial, head, Splits, split, c, peak[i] * (query_scale[i] / Log2E),
                               sum4(mass[i]));
#pragma unroll
      for (int j = 0; j < 16; ++j)
        reinterpret_cast<float2*>(dst)[j * 4 + c] =
            make_float2(accum[j][2 * i] * div, accum[j][2 * i + 1] * div);
    }
  }
};

// Each warp advances two query positions with separate running sums.
// Their common tile and scale loads can overlap the independent dot
// products. Align the eight-row group on the absolute token grid so both
// positions have identical split boundaries, even on partial cache hits.
template <bool Both>
__global__ __launch_bounds__(32 * Warps, 2) void compute(const BF* q, int start, int n, int kv,
                                                         const Tile* banks, const float* scales,
                                                         float* partial, int off) {
  constexpr int Elements = sizeof(Tile) / 16;
  static_assert(Elements % (32 * Warps) == 0 && Stages >= 2);
  int warp = threadIdx.x / 32;
  if constexpr (Both) {
    kv = blockIdx.z;
    if (kv) {
      int tiles = (start + n + 31) / 32;
      banks = reinterpret_cast<const Tile*>(scales + tiles * 32);
      scales = reinterpret_cast<const float*>(banks + tiles);
      partial += n * 16 * Splits * PartialSize;
    }
  }
  int idx = int(Both ? blockIdx.y : blockIdx.x) * Group - (start + off) % Group + warp;
  int t = off + idx;
  int end = start + t + 1;
  int total = (end + 31) / 32, split = Both ? blockIdx.x : blockIdx.y;
  int begin = split * total / Splits, stop = (split + 1) * total / Splits;
  State h(q + (max(min(n - 1, t), 0) * Heads + kv * 16) * Dim);
  State second(q + (max(min(n - 1, t + Warps), 0) * Heads + kv * 16) * Dim);
  __shared__ Tile stage[Stages];
  auto fetch = [&](int b, int slot) {
    if (b < stop) {
      auto* p = reinterpret_cast<uint4*>(&stage[slot]);
      auto* v = reinterpret_cast<const uint4*>(banks + b);
#pragma unroll
      for (int i = 0; i < Elements / (32 * Warps); i++) {
        int x = threadIdx.x + i * 32 * Warps;
        unsigned dst = __cvta_generic_to_shared(p + x);
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::"r"(dst), "l"(v + x) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int i = 0; i < Stages - 1; i++) fetch(begin + i, i);
  int slot = 0, next = Stages - 1;
#pragma unroll 1
  for (int k = begin; k < stop; k++) {
    asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 2) : "memory");
    __syncthreads();
    fetch(k + Stages - 1, next);
    h.update(stage[slot], scales + k * 32, end - k * 32);
    second.update(stage[slot], scales + k * 32, end + Warps - k * 32);
    next = slot;
    slot = slot == Stages - 1 ? 0 : slot + 1;
  }
  if (t < n && idx >= 0) h.write(partial, idx, split);
  if (t + Warps < n && idx + Warps >= 0) second.write(partial, idx + Warps, split);
}

void apply(cudaStream_t s, const BF* q, BF* out, int n, int length, Cache c, std::span<BF> scratch,
           float* partial, SparseRange range) {
  int tiles = (length + 31) / 32;
  auto* banks = reinterpret_cast<Tile*>(scratch.data());
  auto* sc = reinterpret_cast<float*>(banks + tiles);
  // Interleaved prompts need enough independent blocks to occupy all
  // SMs. Each head still uses the exact same eight-way split and merge.
  static_assert(Step >= 2 * 256);
  if (n <= 256 && scratch.size() >= 2 * fast_staging_elements(length)) {
    auto* second = reinterpret_cast<Tile*>(sc + tiles * 32);
    auto* sc2 = reinterpret_cast<float*>(second + tiles);
    stage_head<<<tiles, 512, 0, s>>>(banks, sc, c, length, 0, range);
    stage_head<<<tiles, 512, 0, s>>>(second, sc2, c, length, 1, range);
    int pad = (length - n) % Group;
    dim3 grid(Splits, (n + Group - 1 + pad) / Group, 2);
    compute<true><<<grid, Warps * 32, 0, s>>>(q, length - n, n, 0, banks, sc, partial, 0);
    for (int kv = 0; kv < 2; ++kv)
      merge<true, true><<<n * 16, Dim, 0, s>>>(partial + kv * n * 16 * Splits * PartialSize, out, Splits,
                                               0, nullptr, true, nullptr, kv);
    return;
  }
  for (int kv = 0; kv < 2; kv++) {
    stage_head<<<tiles, 512, 0, s>>>(banks, sc, c, length, kv, range);
    for (int off = 0; off < n;) {
      int pad = (length - n + off) % Group;
      int count = std::min(n - off, Step - pad);
      dim3 grid((count + Group - 1 + pad) / Group, Splits);
      compute<false><<<grid, Warps * 32, 0, s>>>(q, length - n, n, kv, banks, sc, partial, off);
      merge<true, true>
          <<<count * 16, Dim, 0, s>>>(partial, out, Splits, off, nullptr, true, nullptr, kv);
      off += count;
    }
  }
}

}  // namespace fast_prefill
