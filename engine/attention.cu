#include <algorithm>

#include "kernels.h"
#include "tensor.cuh"
namespace glimmer {
namespace {
// Small chunks expose parallelism during decoding, but thousands of
// intermediate outputs can dwarf the KV reads on a long prompt.
__host__ __device__ constexpr int active_splits(int history) {
  int short_count = (history + 63) / 64;
  int long_count = 16 + (history + 511) / 512;
  int count = short_count < long_count ? short_count : long_count;
  return count < 512 ? count : 512;
}
// Separate metadata from codes inside each 128-channel head for aligned loads.
struct alignas(16) Packed {
  unsigned codes[16];
  __half2 params[4];  // (scale, offset)
};
static_assert(sizeof(Packed) == 80);

__global__ void angles(const int* start, BF* trig, int n, const Branch* branches) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * 64) return;
  int index = i % 64, t = i / 64;
  float inv = 1.f / powf(500000.f, index / 64.f);
  float a = (*start + (branches ? branches[t].depth : t)) * inv;
  trig[t * 128 + index] = cosf(a);
  trig[t * 128 + index + 64] = sinf(a);
}
template <bool Global, bool CacheOnly = false>
__global__ void store_heads(BF* query, const BF* key, const BF* value, const BF* trig, const int* start,
                            Cache cache, int n) {
  int lane = threadIdx.x % 32;
  int head = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  constexpr int stride = CacheOnly ? 4 : Heads + 4;
  int t = head / stride, id = head % stride + (CacheOnly ? Heads : 0);
  if (t >= n) return;
  const BF* x = id < Heads       ? query + t * Q + id * Dim
                : id < Heads + 2 ? key + t * KV + (id - Heads) * Dim
                                 : value + t * KV + (id - Heads - 2) * Dim;
  float v[4], sq = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = x[lane + i * 32];
    sq += v[i] * v[i];
  }
  if (id < Heads + 2) {
    float inv = rsqrtf(warp_sum(sq) / Dim + 1e-5f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = bf(v[i] * inv);
      if (id < Heads) v[i] = bf(v[i] * 3.87f);
    }
    if (!Global) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float cos = trig[t * Dim + lane + i * 32], sin = trig[t * Dim + lane + i * 32 + 64];
        float a = v[i], b = v[i + 2];
        v[i] = bf(bf(a * cos) - bf(b * sin));
        v[i + 2] = bf(bf(b * cos) + bf(a * sin));
      }
    }
  }
  if (id < Heads) {
    auto y = query + t * Q + id * Dim;
#pragma unroll
    for (int i = 0; i < 4; ++i) y[lane + i * 32] = v[i];
  } else if (!Global) {
    auto y = static_cast<BF*>(cache.data) + ((id - Heads) * Ring + ((*start + t) & (Ring - 1))) * Dim;
#pragma unroll
    for (int i = 0; i < 4; ++i) y[lane + i * 32] = v[i];
  } else {
    auto* y = static_cast<Packed*>(cache.data) + (id - Heads) * cache.capacity + (*start + t);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float low = warp_reduce<false>(v[i]), high = warp_reduce<true>(v[i]);
      float span = high > low ? high - low : fabsf(high);
      float scale = float(__float2half(fmaxf(span / 15.f, 0x1p-24f)));
      float offset = float(__float2half(low / scale));
      unsigned q = max(0, min(15, __float2int_rn(v[i] / scale - offset)));
      q <<= (lane % 8) * 4;
#pragma unroll
      for (int d = 4; d > 0; d /= 2) q |= __shfl_xor_sync(0xffffffff, q, d);
      if (lane % 8 == 0) y->codes[i * 4 + lane / 8] = q;
      if (lane == 0) y->params[i] = __floats2half2_rn(scale, offset);
    }
  }
}

__device__ __forceinline__ uint4 unpack8(unsigned q, __half2 params) {
  float2 param = __half22float2(params);
  uint4 result;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float a = (float((q >> (8 * i)) & 15) + param.y) * param.x;
    float b = (float((q >> (8 * i + 4)) & 15) + param.y) * param.x;
    reinterpret_cast<unsigned*>(&result)[i] = pack_bf(a, b);
  }
  return result;
}

template <bool Global>
__device__ __forceinline__ uint4 load8(Cache cache, int head, int t, int d) {
  if constexpr (!Global) {
    const auto* ptr = static_cast<const uint4*>(cache.data);
    return ptr[(head * Ring + (t & (Ring - 1))) * 16 + d];
  } else {
    const Packed& p = static_cast<const Packed*>(cache.data)[head * cache.capacity + t];
    unsigned q = p.codes[d];
    return unpack8(q, p.params[d / 4]);
  }
}
// Both paths round the same logits and accumulate each 16-key tile in
// the same order. This also fixes the arithmetic across prefill and decode.
template <bool SkipIdentity = false>
__device__ __forceinline__ void normalize_tile(float scores[2][4], int k, int c, int end,
                                               unsigned weights[2][2], float peak[2], float mass[2],
                                               float accum[16][4]) {
  float factors[2];
  auto rescale = [&](int i, float factor) {
#pragma unroll
    for (int col = 0; col < 16; ++col) {
      accum[col][i * 2] *= factor;
      accum[col][i * 2 + 1] *= factor;
    }
  };
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float best = peak[i];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        auto& s = scores[j][2 * i + h];
        s = k + 8 * j + 2 * c + h < end ? bf(bf(s) * 0.08838834764831845f) : -1e30f;
        best = fmaxf(best, s);
      }
    }
    best = max4(best);
    float factor = __expf(peak[i] - best);
    float total = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float a = __expf(scores[j][2 * i] - best), b = __expf(scores[j][2 * i + 1] - best);
      total += a + b;
      weights[i][j] = pack_bf(a, b);
    }
    peak[i] = best;
    mass[i] = mass[i] * factor + sum4(total);
    if constexpr (SkipIdentity)
      factors[i] = factor;
    else
      rescale(i, factor);
  }
  if constexpr (SkipIdentity) {
    // On a long split the running maximum rarely increases. Once the
    // whole warp agrees, skip 64 multiplications by one per lane.
    if (__all_sync(0xffffffff, factors[0] == 1.f && factors[1] == 1.f)) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) rescale(i, factors[i]);
  }
}

// Store one head's partial vectors back-to-back, followed by its maxima and
// masses. The merging block can fetch a whole warp of statistics in a few
// memory transactions. All vector loads stay aligned even for odd strides.
__device__ __forceinline__ float* partial_row(float* partial, int head, int parts, int split, int c,
                                              float peak, float mass) {
  static_assert(PartialSize >= Dim + 2 && PartialSize % 4 == 0);
  float* base = partial + head * parts * PartialSize;
  if (parts > 1 && c == 0) {
    auto* stats = reinterpret_cast<float2*>(base + parts * Dim);
    stats[split] = make_float2(peak, mass);
  }
  return base + split * Dim;
}

// GQA maps 16 query heads to the rows of one MMA tile. A warp sees one KV
// head, a single query position and one disjoint part of its causal history.
// Normalization is online. Only partial outputs, maxima and sums go to HBM.
template <bool Global, bool Tree = false, bool Last = false>
__global__ void flash(const BF* queries, BF* out, const int* start, Cache cache, int parts,
                      float* partial, int offset, const Branch* paths = nullptr) {
  int t = blockIdx.x + offset, kv = blockIdx.z, split = blockIdx.y;
  int end = *start + (Tree ? paths[t].depth : t) + 1, first = Global ? 0 : max(0, end - Window);
  auto location = [&](int time) {
    time = min(time, end - 1);
    if constexpr (Tree) {
      if (time >= *start) return *start + int(paths[t].path[time - *start]);
    }
    return time;
  };
  // Splits depend on the query position alone. Replaying a cached prefix,
  // changing the prompt chunk size and decoding one token use the same sum.
  int active = active_splits(end - first);
  if constexpr (Last) split = active - 1;
  if (split >= active) return;
  int tiles = (end - first + 15) / 16;
  int begin = first + 16 * (tiles * split / active), stop = first + 16 * (tiles * (split + 1) / active);
  int r = threadIdx.x / 4, c = threadIdx.x % 4;
  const auto* q = reinterpret_cast<const uint4*>(queries + t * Q + kv * 16 * Dim);
  uint4 query[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int g = 0; g < 4; ++g) query[i][g] = q[(r + i * 8) * 16 + g * 4 + c];
  float accum[16][4] = {};
  float peak[2] = {-1e30f, -1e30f}, mass[2] = {};
  for (int k = begin; k < stop; k += 16) {
    float scores[2][4] = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int time = location(k + j * 8 + r);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        auto a = query[0][g], b = query[1][g];
        uint4 key = load8<Global>(cache, kv, time, g * 4 + c);
        mma16(scores[j], a.x, b.x, a.y, b.y, key.x, key.y);
        mma16(scores[j], a.z, b.z, a.w, b.w, key.z, key.w);
      }
    }
    unsigned weights[2][2];
    normalize_tile(scores, k, c, end, weights, peak, mass, accum);
#pragma unroll
    for (int group = 0; group < 2; ++group) {
      uint4 vb[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        vb[j] = load8<Global>(cache, 2 + kv, location(k + (j / 2) * 8 + 2 * c + j % 2), r + 8 * group);
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        unsigned pair[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          auto a = reinterpret_cast<unsigned*>(&vb[j * 2])[d / 2];
          auto b = reinterpret_cast<unsigned*>(&vb[j * 2 + 1])[d / 2];
          pair[j] = __byte_perm(a, b, d % 2 ? 0x7632 : 0x5410);
        }
        mma16(accum[group * 8 + d], weights[0][0], weights[1][0], weights[0][1], weights[1][1], pair[0],
              pair[1]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int head = t * Heads + kv * 16 + r + i * 8;
    float* dst = partial_row(partial, head - offset * Heads, parts, split, c, peak[i], mass[i]);
// Every lane owns two contiguous groups of eight channels. Vector
// stores give each warp a full sector per pair of stores per lane.
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int d = g * 64 + (2 * c + h) * 8;
        if (parts == 1) {
#pragma unroll
          for (int j = 0; j < 8; ++j) out[head * Dim + d + j] = accum[g * 8 + j][i * 2 + h] / mass[i];
        } else {
#pragma unroll
          for (int j = 0; j < 8; j += 4) {
            int x = g * 8 + j, y = i * 2 + h;
            *reinterpret_cast<float4*>(dst + d + j) =
                make_float4(accum[x][y], accum[x + 1][y], accum[x + 2][y], accum[x + 3][y]);
          }
        }
      }
    }
  }
}
// One warp owns 16 GQA heads, including the running softmax state.
// Both shared-memory paths supply the same BF16 operands to each MMA.
struct QueryTile {
  uint4 query[2][4];
  float accum[16][4] = {};
  float peak[2] = {-1e30f, -1e30f}, mass[2] = {};
  __device__ __forceinline__ QueryTile(const BF* queries, int safe_t, int kv) {
    int r = threadIdx.x % 32 / 4, c = threadIdx.x % 4;
    const auto* q = reinterpret_cast<const uint4*>(queries + safe_t * Q + kv * 16 * Dim);

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int g = 0; g < 4; ++g) query[i][g] = q[(r + i * 8) * 16 + g * 4 + c];
  }
  template <bool Expanded = false, bool Fast = false, int Rows>
  __device__ __forceinline__ void update(const uint4 (&tile)[2][Rows][16], int shift, int k, int end) {
    int r = threadIdx.x % 32 / 4, c = threadIdx.x % 4;
    float scores[2][4] = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int time = j * 8 + r + shift;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        auto a = query[0][g], b = query[1][g];
        uint4 key = Expanded ? tile[0][j * 8 + g * 2 + threadIdx.x % 32 / 16][threadIdx.x % 16]
                             : tile[0][time][(g * 4 + c) ^ ((time % 2) * 4)];
        mma16(scores[j], a.x, b.x, a.y, b.y, key.x, key.y);
        mma16(scores[j], a.z, b.z, a.w, b.w, key.z, key.w);
      }
    }
    unsigned weights[2][2];
    if (Fast && k + 16 <= end)
      normalize_tile<Fast>(scores, 0, c, 16, weights, peak, mass, accum);
    else
      normalize_tile<Fast>(scores, k, c, end, weights, peak, mass, accum);
    if constexpr (Expanded) {
#pragma unroll
      for (int g = 0; g < 8; ++g)
        accumulate_pair(accum, g, weights, tile[1][g * 2 + threadIdx.x % 32 / 16][threadIdx.x % 16]);
    } else
      apply_values(tile[1], shift, weights, accum);
  }
  template <bool Single = false>
  __device__ __forceinline__ void store(float* partial, int t, int offset, int parts, int split,
                                        int kv) {
    int r = threadIdx.x % 32 / 4, c = threadIdx.x % 4;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int head = (t - offset) * (Single ? 16 : Heads) + (Single ? 0 : kv * 16) + r + i * 8;
      float* dst = partial_row(partial, head, parts, split, c, peak[i], mass[i]);
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        int index = d * 8 + c * 2;
        *reinterpret_cast<float2*>(dst + index) = make_float2(accum[d][i * 2], accum[d][i * 2 + 1]);
      }
    }
  }
};

// During prefill each KV head is read by hundreds of query positions.
// Expand the original 4-bit cache once per layer and batch. Lay out K
// and the transposed V in the order consumed by the tensor cores.
struct ExpandedTile {
  uint4 data[2][16][16];
};
static_assert(sizeof(ExpandedTile) == staging_elements(16) * sizeof(BF));

// Rank the keys furthest from the local mean. Each complete segment is
// scored once when it leaves the dense recent window. Ties use absolute
// position so replay after an edit produces the same selection.
__global__ void select_keys(Cache cache, SparseRange range) {
  static_assert(SparseSegment == Dim && SparseSegment == 128);
  int d = threadIdx.x, head = blockIdx.y;
  int base = range.ready + blockIdx.x * SparseSegment;
  __shared__ uint4 keys[SparseSegment][17];
  __shared__ float mean[Dim], scores[SparseSegment];
  for (int i = d / 16; i < SparseSegment; i += 8)
    keys[i][d % 16] = load8<true>(cache, head, base + i, d % 16);
  __syncthreads();
  float sum = 0.f;
#pragma unroll 4
  for (int i = 0; i < SparseSegment; ++i) sum += float(reinterpret_cast<const BF*>(keys[i])[d]);
  mean[d] = sum / SparseSegment;
  __syncthreads();
  float distance = 0.f;
#pragma unroll 4
  for (int i = 0; i < Dim; ++i) {
    float delta = float(reinterpret_cast<const BF*>(keys[d])[i]) - mean[i];
    distance = fmaf(delta, delta, distance);
  }
  float score = isfinite(distance) ? distance : -1.f;
  scores[d] = score;
  __syncthreads();
  int rank = 0;
#pragma unroll 4
  for (int i = 0; i < SparseSegment; ++i) rank += scores[i] > score || (scores[i] == score && i < d);
  if (rank < SparseSelected) {
    int off = (base - SparseHeader) / SparseSegment * SparseSelected;
    range.index->keys[head][off + rank] = base + d;
  }
}

template <bool Sparse>
__global__ void expand_head(ExpandedTile* dst, Cache cache, int length, int kv, SparseRange range = {},
                            int n = 0) {
  int row = threadIdx.x / 16, d = threadIdx.x % 16;
  int t = min(int(blockIdx.x) * 16 + row, length - 1);
  if constexpr (Sparse) {
    // The causal mask indexes the compact rows. Only rows strictly
    // before this batch can be remapped into the selected key set.
    if (!blockIdx.x && !threadIdx.x && !kv) range.index->start = length - n;
    if (t >= SparseHeader) {
      int skipped = range.omitted();
      t = t < range.end - skipped ? range.index->keys[kv][t - SparseHeader] : t + skipped;
    }
  }
  auto& out = dst[blockIdx.x].data;
  int index = (row / 8 * 4 + d / 4) * 32 + (row % 8) * 4 + d % 4;
  out[0][index / 16][index % 16] = load8<true>(cache, kv, t, d);
  __shared__ uint4 tmp[16][16];
  tmp[row][d ^ (row % 8)] = load8<true>(cache, kv + 2, t, d);
  __syncthreads();
  out[1][row][d] = transpose_values(tmp, 0, threadIdx.x / 32);
}
template <int W, int Stages>
__global__ __launch_bounds__(W * 32,
                             W == 8 ? 2 : 3) void staged_attention(const BF* queries, const int* start,
                                                                   const ExpandedTile* cache, int parts,
                                                                   float* partial, int offset, int count,
                                                                   int kv) {
  static_assert(W == 4 || W == 8);
  int warp = threadIdx.x / 32, split = blockIdx.y;
  int pad = (*start + offset) % W;
  int t = offset + int(blockIdx.x) * W - pad + warp;
  int safe_t = max(offset, min(offset + count - 1, t));
  int end = *start + safe_t + 1, active = active_splits(end);
  if (split >= active) return;
  int tiles = (end + 15) / 16;
  int begin = tiles * split / active, stop = tiles * (split + 1) / active;
  QueryTile tile(queries, safe_t, kv);
  __shared__ ExpandedTile stage[Stages];
  auto fetch = [&](int k, int slot) {
    if (k < stop) {
      auto* dst = reinterpret_cast<uint4*>(&stage[slot]);
      const auto* src = reinterpret_cast<const uint4*>(&cache[k]);
#pragma unroll
      for (int j = 0; j < 16 / W; ++j) {
        int x = threadIdx.x + j * (W * 32);
        unsigned address = __cvta_generic_to_shared(dst + x);
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::"r"(address), "l"(src + x) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int i = 0; i < Stages - 1; ++i) fetch(begin + i, i);
  // Start the pipeline at slot zero for each split. The previous read
  // slot is free after the next barrier, independent of the split offset.
  int slot = 0, next = Stages - 1;
  constexpr int Unroll = W == 4 ? 2 : 1;
#pragma unroll Unroll
  for (int k = begin; k < stop; ++k) {
    asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 2) : "memory");
    __syncthreads();
    fetch(k + Stages - 1, next);
    tile.update<true, W == 8>(stage[slot].data, 0, k * 16, end);
    next = slot;
    slot = slot == Stages - 1 ? 0 : slot + 1;
  }
  if (t == safe_t) tile.store<true>(partial, t, offset, parts, split, kv);
}
// Four-row groups start exactly at a short follow-up, even if it starts
// inside a key tile. Wide prompt groups align once to the absolute grid.
template <int W, bool Tree = false>
__global__ __launch_bounds__(W * 32, W == 4 ? 3 : 1) void cooperative(const BF* queries,
                                                                      const int* start, Cache cache,
                                                                      int parts, float* partial,
                                                                      int offset, int count,
                                                                      const Branch* paths = nullptr) {
  int warp = threadIdx.x / 32, kv = blockIdx.z, split = blockIdx.y;
  int pad = Tree || W == 4 ? 0 : (*start + offset) % W;
  if (int(blockIdx.x) * W >= count + pad) return;
  int t = int(blockIdx.x) * W + warp - pad + offset;
  int safe_t = max(offset, min(offset + count - 1, t));
  int end = *start + (Tree ? paths[safe_t].depth : safe_t) + 1;
  int active = active_splits(end), tiles = (end + 15) / 16;
  int own_first = 16 * (tiles * split / active), own_last = 16 * (tiles * (split + 1) / active);
  int begin = own_first, stop = own_last;
  if constexpr (Tree || W == 4) {
    // The possible query ends span at most two key tiles. Split counts
    // can change only at a tile boundary. Fetch the union of the two
    // ranges and let each warp accumulate its original tiles, in order.
    // All warps must reach every barrier, even if one has no work.
    static_assert(BlockSize <= 16);
    int first = *start + 1 + (Tree ? 0 : offset + int(blockIdx.x) * W);
    int last = Tree ? *start + BlockSize : min(first + W - 1, *start + offset + count);
    int low = active_splits(first), high = active_splits(last);
    // For trees, flash handles the last split with the ancestor map.
    if (split >= high - int(Tree)) return;
    int a = (first + 15) / 16, b = (last + 15) / 16;
    begin = 16 * min(a * split / low, b * split / high);
    stop = 16 * max(a * (split + 1) / low, b * (split + 1) / high);
  } else if (split >= active)
    return;
  QueryTile tile(queries, safe_t, kv);
  __shared__ uint4 sm[2][2][16][16];
  struct Raw {
    unsigned codes;
    __half2 params;
  };
  Raw pending[8 / W][2];
  const int last = *start + offset + count - 1;
  auto fetch = [&](int k) {
#pragma unroll
    for (int z = 0; z < 8 / W; ++z) {
      int index = threadIdx.x + z * (W * 32);
      int i = index / 16, d = index % 16;
      int time = min(last, k + i);
#pragma unroll
      for (int which = 0; which < 2; ++which) {
        const Packed& p =
            static_cast<const Packed*>(cache.data)[(kv + which * 2) * cache.capacity + time];
        pending[z][which] = {p.codes[d], p.params[d / 4]};
      }
    }
  };
  fetch(begin);
  for (int k = begin; k < stop; k += 16) {
    int stage = (k / 16) % 2;

#pragma unroll
    for (int z = 0; z < 8 / W; ++z) {
      int index = threadIdx.x + z * (W * 32);
      int i = index / 16, d = index % 16;
#pragma unroll
      for (int which = 0; which < 2; ++which) {
        auto [codes, params] = pending[z][which];
        auto result = unpack8(codes, params);
        sm[stage][which][i][d ^ (which ? (i % 8) : ((i % 2) * 4))] = result;
      }
    }
    if (k + 16 < stop) fetch(k + 16);
    __syncthreads();
    if constexpr (Tree) {
      if (k >= own_first && k < own_last) tile.update<false, true>(sm[stage], 0, 0, 16);
    } else if constexpr (W == 4) {
      if (split < active && k >= own_first && k < own_last) {
        // Only the final split can include a partially visible key tile.
        if (split + 1 < active)
          tile.update<false, true>(sm[stage], 0, 0, 16);
        else
          tile.update(sm[stage], 0, k, end);
      }
    } else
      tile.update(sm[stage], 0, k, end);
  }
  if (t == safe_t && split < active - int(Tree)) tile.store(partial, t, offset, parts, split, kv);
}

// Sixteen query rows per CTA (8 warps x 2 rows/warp) share each unpacked
// 16-key KV tile in shared memory, cutting DRAM KV reads 4x on trees and
// follow-up edits while staging the second query row in 32 KiB static smem.
template <bool Tree = false>
__global__ __launch_bounds__(256, 1) void cooperative2(const BF* queries, const int* start, Cache cache,
                                                       int parts, float* partial, int offset, int count,
                                                       const Branch* paths = nullptr) {
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
  int kv = blockIdx.z, split = blockIdx.y;
  int base_t = offset + int(blockIdx.x) * 16;
  if (base_t >= offset + count) return;
  static_assert(BlockSize <= 16);
  int first = *start + 1 + (Tree ? 0 : base_t);
  int last = Tree ? *start + BlockSize : min(first + 15, *start + offset + count);
  int low = active_splits(first), high = active_splits(last);
  if (split >= high - int(Tree)) return;
  int a = (first + 15) / 16, b = (last + 15) / 16;
  int begin = 16 * min(a * split / low, b * split / high);
  int stop = 16 * max(a * (split + 1) / low, b * (split + 1) / high);

  int t0 = base_t + warp, t1 = base_t + warp + 8;
  int safe0 = min(offset + count - 1, t0), safe1 = min(offset + count - 1, t1);
  int end0 = *start + (Tree ? paths[safe0].depth : safe0) + 1;
  int end1 = *start + (Tree ? paths[safe1].depth : safe1) + 1;
  int active0 = active_splits(end0), tiles0 = (end0 + 15) / 16;
  int active1 = active_splits(end1), tiles1 = (end1 + 15) / 16;
  int own_first0 = 16 * (tiles0 * split / active0), own_last0 = 16 * (tiles0 * (split + 1) / active0);
  int own_first1 = 16 * (tiles1 * split / active1), own_last1 = 16 * (tiles1 * (split + 1) / active1);

  QueryTile tile0(queries, safe0, kv);
  __shared__ uint4 q1_sm[8][2][4][32];
  {
    const auto* q = reinterpret_cast<const uint4*>(queries + safe1 * Q + kv * 16 * Dim);
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int g = 0; g < 4; ++g) q1_sm[warp][i][g][lane] = q[(r + i * 8) * 16 + g * 4 + c];
  }
  float accum1[16][4] = {};
  float peak1[2] = {-1e30f, -1e30f}, mass1[2] = {};

  __shared__ uint4 sm[2][2][16][16];
  struct Raw {
    unsigned codes;
    __half2 params;
  };
  Raw pending[2];
  const int limit = *start + offset + count - 1;
  auto fetch = [&](int k) {
    int i = threadIdx.x / 16, d = threadIdx.x % 16;
    int time = min(limit, k + i);
#pragma unroll
    for (int which = 0; which < 2; ++which) {
      const Packed& p =
          static_cast<const Packed*>(cache.data)[(kv + which * 2) * cache.capacity + time];
      pending[which] = {p.codes[d], p.params[d / 4]};
    }
  };
  auto update1 = [&](const uint4 (&tile)[2][16][16], int k, int end, bool fast_norm) {
    float scores[2][4] = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int time = j * 8 + r;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        auto qa = q1_sm[warp][0][g][lane], qb = q1_sm[warp][1][g][lane];
        uint4 key = tile[0][time][(g * 4 + c) ^ ((time % 2) * 4)];
        mma16(scores[j], qa.x, qb.x, qa.y, qb.y, key.x, key.y);
        mma16(scores[j], qa.z, qb.z, qa.w, qb.w, key.z, key.w);
      }
    }
    unsigned weights[2][2];
    if (fast_norm)
      normalize_tile<true>(scores, 0, c, 16, weights, peak1, mass1, accum1);
    else
      normalize_tile<false>(scores, k, c, end, weights, peak1, mass1, accum1);
    apply_values(tile[1], 0, weights, accum1);
  };

  fetch(begin);
  for (int k = begin; k < stop; k += 16) {
    int stage = (k / 16) % 2;
    int i = threadIdx.x / 16, d = threadIdx.x % 16;
#pragma unroll
    for (int which = 0; which < 2; ++which) {
      auto [codes, params] = pending[which];
      sm[stage][which][i][d ^ (which ? (i % 8) : ((i % 2) * 4))] = unpack8(codes, params);
    }
    if (k + 16 < stop) fetch(k + 16);
    __syncthreads();
    if (split < active0 - int(Tree) && k >= own_first0 && k < own_last0) {
      if (Tree || split + 1 < active0)
        tile0.update<false, true>(sm[stage], 0, 0, 16);
      else
        tile0.update(sm[stage], 0, k, end0);
    }
    if (split < active1 - int(Tree) && k >= own_first1 && k < own_last1)
      update1(sm[stage], k, end1, Tree || split + 1 < active1);
  }
  if (t0 == safe0 && split < active0 - int(Tree)) tile0.store(partial, t0, offset, parts, split, kv);
  if (t1 == safe1 && split < active1 - int(Tree)) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int head = (t1 - offset) * Heads + kv * 16 + r + i * 8;
      float* dst = partial_row(partial, head, parts, split, c, peak1[i], mass1[i]);
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        int index = d * 8 + c * 2;
        *reinterpret_cast<float2*>(dst + index) = make_float2(accum1[d][i * 2], accum1[d][i * 2 + 1]);
      }
    }
  }
}
// Once the local window is full, advancing by one query shifts each
// 16-key tile by one slot. Stage the union of the overlapping reads.
template <int W>
__global__ void sliding(const BF* queries, const int* start, Cache cache, int parts, float* partial,
                        int offset, int count) {
  int warp = threadIdx.x / 32;
  int kv = blockIdx.z, split = blockIdx.y;
  int t = offset + blockIdx.x * W + warp, safe_t = min(offset + count - 1, t);
  int end = *start + t + 1;
  int first = *start + offset + int(blockIdx.x) * W + 1 - Window;
  constexpr int splits = active_splits(Window);
  constexpr int tiles = Window / 16;
  int begin = first + 16 * (tiles * split / splits), stop = first + 16 * (tiles * (split + 1) / splits);
  QueryTile tile(queries, safe_t, kv);
  constexpr int Entries = (16 + W - 1 + 2 * W - 1) / (2 * W);
  __shared__ uint4 sm[2][2][16 + W][16];
  uint4 pending[Entries][2];
  auto fetch = [&](int k) {
#pragma unroll
    for (int z = 0; z < Entries; ++z) {
      int index = threadIdx.x + z * (W * 32);
      int i = index / 16, d = index % 16;
      if (i < 16 + W - 1) {
        int time = min(*start + offset + count - 1, k + i);
        pending[z][0] = load8<false>(cache, kv, time, d);
        pending[z][1] = load8<false>(cache, kv + 2, time, d);
      }
    }
  };
  fetch(begin);
  for (int k = begin; k < stop; k += 16) {
    int stage = (k / 16) % 2;
#pragma unroll
    for (int z = 0; z < Entries; ++z) {
      int index = threadIdx.x + z * (W * 32);
      int i = index / 16, d = index % 16;
      if (i < 16 + W - 1) {
        sm[stage][0][i][d ^ ((i % 2) * 4)] = pending[z][0];
        sm[stage][1][i][d ^ (i % 8)] = pending[z][1];
      }
    }
    if (k + 16 < stop) fetch(k + 16);
    __syncthreads();
    tile.update(sm[stage], warp, k + warp, end);
  }
  if (t == safe_t) tile.store(partial, t, offset, parts, split, kv);
}

template <bool Single = false, bool Fixed = false>
__global__ void merge(const float* partial, BF* out, int stride, int offset, const int* start,
                      bool global, const Branch* paths, int kv = 0) {
  int head = blockIdx.x + offset * Heads, d = threadIdx.x;
  if constexpr (Single) head = (blockIdx.x / 16 + offset) * Heads + kv * 16 + blockIdx.x % 16;
  int parts = stride;
  if constexpr (!Fixed) {
    int history = *start + (paths ? paths[head / Heads].depth : head / Heads) + 1;
    parts = active_splits(global ? history : min(Window, history));
  }
  const float* src = partial + blockIdx.x * stride * PartialSize;
  const auto* stats = reinterpret_cast<const float2*>(src + stride * Dim);
  __shared__ float scale[512];
  // A block reduction with a negative identity handles all-negative scores.
  __shared__ float maxima[4];
  float peak = -1e30f;
  for (int i = d; i < parts; i += Dim) peak = fmaxf(peak, stats[i].x);
  peak = warp_reduce<true>(peak);
  if (d % 32 == 0) maxima[d / 32] = peak;
  __syncthreads();
  peak = warp_reduce<true>(d % 32 < 4 ? maxima[d % 32] : -1e30f);
  float mass = 0;
  for (int i = d; i < parts; i += Dim) {
    float w = __expf(stats[i].x - peak);
    scale[i] = w;
    mass += w * stats[i].y;
  }
  mass = block_reduce(mass);
  float result = 0;
#pragma unroll 8
  for (int i = 0; i < parts; ++i) result += src[i * Dim + d] * scale[i];
  out[head * Dim + d] = result / mass;
}
#include "fast_prefill.cuh"

// Each thread owns one column for the whole path. Copy in increasing order.
// Sources are monotonically increasing and can only move toward earlier slots.
__global__ void compact(CacheBank bank, uint4* features, int start, Branch path) {
  int row = blockIdx.x, d = threadIdx.x;
  if (row < Layers) {
    bool global = row % 4 == 3;
    auto cache = bank.layers[row];
    int width = global ? 5 : 16;
    if (d >= 4 * width) return;
    auto* col = static_cast<uint4*>(cache.data) + (d / width) * cache.capacity * width + d % width;
    for (int i = 1; i <= path.depth; ++i) {
      int from = start + path.path[i], to = start + i;
      if (from != to)
        col[(global ? to : to % Ring) * width] = col[(global ? from : from % Ring) * width];
    }
  } else {
    constexpr int width = FeatureCount * Hidden / 8;
    int j = (row - Layers) * blockDim.x + d;
    if (j >= width) return;
    for (int i = 1; i <= path.depth; ++i)
      if (path.path[i] != i)
        features[((start + i) % Ring) * width + j] =
            features[((start + path.path[i]) % Ring) * width + j];
  }
}
}  // namespace

void gather_path(cudaStream_t s, CacheBank bank, BF* features, int start, Branch path) {
  int blocks = features ? (FeatureCount * Hidden / 8 + 63) / 64 : 0;
  compact<<<Layers + blocks, 64, 0, s>>>(bank, reinterpret_cast<uint4*>(features), start, path);
  GPU(cudaGetLastError());
}
void rotary(cudaStream_t s, const int* start, BF* trig, int n, const Branch* branches) {
  angles<<<(n * 64 + 255) / 256, 256, 0, s>>>(start, trig, n, branches);
}
void prepare(cudaStream_t s, BF* q, const BF* k, const BF* v, const BF* trig, const int* start,
             Cache cache, bool global, int n) {
  if (global)
    store_heads<true><<<n * 9, 128, 0, s>>>(q, k, v, trig, start, cache, n);
  else
    store_heads<false><<<n * 9, 128, 0, s>>>(q, k, v, trig, start, cache, n);
}
void prepare_cache(cudaStream_t s, const BF* k, const BF* v, const int* start, Cache cache, int n) {
  store_heads<true, true><<<n, 128, 0, s>>>(nullptr, k, v, nullptr, start, cache, n);
}
void attention(cudaStream_t s, const BF* q, BF* out, const int* start, Cache cache, bool global, int n,
               int bucket, float* partial, const Branch* paths, std::span<BF> staging,
               SparseRange sparse, bool dynamic_start, bool fast, StreamBranch* branch) {
  if (sparse.index) {
    check(global && !paths && sparse.ready >= SparseHeader && sparse.ready <= sparse.end &&
              sparse.ready % SparseSegment == 0 && sparse.end % SparseSegment == 0 &&
              sparse.end <= bucket - n && bucket <= cache.capacity && bucket <= MaxContext,
          "Invalid sparse prefill range");
    if (sparse.ready < sparse.end) {
      dim3 grid((sparse.end - sparse.ready) / SparseSegment, 2);
      select_keys<<<grid, SparseSegment, 0, s>>>(cache, sparse);
    }
    bucket -= sparse.omitted();
    start = &sparse.index->start;
  }
  if (fast) {
    check(global && !paths && !dynamic_start && bucket - n >= SparseRecent && bucket <= cache.capacity &&
              staging.size() >= fast_staging_elements(bucket),
          "Invalid mixed-precision prefill");
    fast_prefill::apply(s, q, out, n, bucket, cache, staging, partial, sparse);
    return;
  }
  int history = global ? bucket : std::min(Window, bucket);
  int parts = active_splits(history);
  size_t needed = staging_elements(bucket);
  bool wide = bucket >= WidePrefill && staging.size() >= needed + 64 * StagedPartial;
  if (global && !paths && (n > MaxVerify || sparse.index) && parts > 1 && staging.size() >= needed) {
    auto* data = reinterpret_cast<ExpandedTile*>(staging.data());
    // For short and medium prompts keep the partial outputs in L2.
    // For long prompts, raise reuse of each K/V read across more queries.
    int width = wide ? 8 : 4;
    int step = std::max(16, 8192 / parts / width * width);
    if (wide) {
      partial = reinterpret_cast<float*>(staging.data() + needed);
      size_t rows = (staging.size() - needed) / StagedPartial;
      step = rows >= 512 ? 512 : rows >= 256 ? 256 : rows >= 128 ? 128 : 64;
    }
    for (int kv = 0; kv < 2; ++kv) {
      if (sparse.index)
        expand_head<true><<<(bucket + 15) / 16, 256, 0, s>>>(data, cache, bucket, kv, sparse, n);
      else
        expand_head<false><<<(bucket + 15) / 16, 256, 0, s>>>(data, cache, bucket, kv);
      for (int off = 0; off < n;) {
        int pad = (bucket - n + off) % width;
        int count = std::min(step - pad, n - off);
        dim3 grid((count + pad + width - 1) / width, parts);
        if (wide)
          staged_attention<8, 4><<<grid, 256, 0, s>>>(q, start, data, parts, partial, off, count, kv);
        else
          staged_attention<4, 3><<<grid, 128, 0, s>>>(q, start, data, parts, partial, off, count, kv);
        merge<true><<<count * 16, Dim, 0, s>>>(partial, out, parts, off, start, true, nullptr, kv);
        off += count;
      }
    }
    return;
  }
  check(!sparse.index, "Insufficient sparse prefill workspace");
  // Avoid writing more partial rows than the L2 cache can retain for
  // mid-length prompts. Long rows benefit more from sharing across 8-16 tokens.
  bool shared = global && (paths ? (n >= 8 && bucket >= 16384) || (n == 4 && bucket >= 131072)
                                 : (n >= 3 && bucket >= 4096) || (n == 2 && bucket >= 131072));
  bool local_full = !global && !paths && n > MaxVerify && bucket - n + 1 >= Window;
  bool use16 = shared && paths && n >= 16 && bucket > DefaultContext;
  // A captured graph can replay at any offset in its length bucket.
  // Choose the eight-row aligned path only when its padding is known on the host.
  bool aligned = n % 8 == 0 && bucket % 8 == 0;
  bool wide_group = !paths && !dynamic_start && bucket >= 229376 &&
                    (n >= 128 || (n <= MaxVerify && aligned));
  int width = !shared ? 1 : use16 ? 16 : wide_group ? 8 : 4;
  int warps = use16 ? MaxWarps : (global && bucket >= 196608 ? 8192 : 5120);
  int step = warps / (2 * parts * width) * width;
  for (int off = 0; off < n;) {
    // Large prompt batches use the actual length, outside CUDA graphs.
    // Align once after a partial prefix hit. Repeating the same padding
    // on each chunk can double the work at the longest contexts.
    int pad = !paths && !use16 && width == 8 ? (bucket - n + off) % width : 0;
    int count = std::min(step - pad, n - off);
    dim3 grid(count, parts, 2);
    if (local_full) {
      grid.x = (count + 3) / 4;
      sliding<4><<<grid, 128, 0, s>>>(q, start, cache, parts, partial, off, count);
    } else if (paths && shared) {
      // Only the last split reads the ancestor map. It writes a disjoint
      // slot per head while the main stream processes the shared prefix.
      // The merge below needs both sets of partial sums.
      cudaStream_t tail_stream = branch ? branch->begin(s) : s;
      dim3 tail(count, 1, 2);
      flash<true, true, true>
          <<<tail, 32, 0, tail_stream>>>(q, out, start, cache, parts, partial, off, paths);
      grid.x = (count + width - 1) / width;
      if (use16)
        cooperative2<true><<<grid, 256, 0, s>>>(q, start, cache, parts, partial, off, count, paths);
      else if (width == 8)
        cooperative<8, true><<<grid, 256, 0, s>>>(q, start, cache, parts, partial, off, count, paths);
      else
        cooperative<4, true><<<grid, 128, 0, s>>>(q, start, cache, parts, partial, off, count, paths);
      if (branch) branch->join(s);
    } else if (paths && global)
      flash<true, true><<<grid, 32, 0, s>>>(q, out, start, cache, parts, partial, off, paths);
    else if (paths)
      flash<false, true><<<grid, 32, 0, s>>>(q, out, start, cache, parts, partial, off, paths);
    else if (shared) {
      grid.x = (count + pad + width - 1) / width;
      if (use16)
        cooperative2<false><<<grid, 256, 0, s>>>(q, start, cache, parts, partial, off, count);
      else if (width == 8)
        cooperative<8><<<grid, 256, 0, s>>>(q, start, cache, parts, partial, off, count);
      else
        cooperative<4><<<grid, 128, 0, s>>>(q, start, cache, parts, partial, off, count);
    } else if (global)
      flash<true><<<grid, 32, 0, s>>>(q, out, start, cache, parts, partial, off);
    else
      flash<false><<<grid, 32, 0, s>>>(q, out, start, cache, parts, partial, off);
    if (parts > 1) merge<><<<count * Heads, Dim, 0, s>>>(partial, out, parts, off, start, global, paths);
    off += count;
  }
}
}  // namespace glimmer
