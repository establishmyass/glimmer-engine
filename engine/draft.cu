#include <algorithm>

#include <cub/block/block_radix_sort.cuh>

#include "draft.h"
#include "tensor.cuh"

namespace glimmer::draft {
namespace {
constexpr int KVStride = 2 * KVWidth;
constexpr int Tile = 4096, Tiles = (Vocab + Tile - 1) / Tile;
constexpr int ContextBatch = 256;

// W4A16 uses the assistant's fractional offsets, without target activation rounding.
__device__ __forceinline__ uint4 expand(unsigned codes, float offset, float scale) {
  // Put each nibble in the mantissa of 16.f. The checkpoint's FP16
  // offsets lie in [-15,-0.4], so subtracting 16 is exact in FP32.
  // This avoids eight integer conversions per packed word.
  const float bias = offset - 16.f;
  auto unpack = [&](unsigned q) { return __uint_as_float(0x41800000u | ((q & 15u) << 19)) + bias; };
  uint4 v;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float a = unpack(codes >> (8 * j));
    float b = unpack(codes >> (8 * j + 4));
    reinterpret_cast<unsigned*>(&v)[j] = pack_bf(a * scale, b * scale);
  }
  return v;
}
struct DraftProjection {
  Matrix weight;
  BF* out;
};
struct DraftBundle {
  DraftProjection first, second;
};
template <int Count>
__device__ __forceinline__ DraftProjection select_draft(const DraftBundle& b, int& row) {
  if constexpr (Count == 1) return b.first;
  if (row < b.first.weight.rows) return b.first;
  row -= b.first.weight.rows;
  return b.second;
}

// M output channels by N positions per warp. Long feature projections
// amortize weight reconstruction across 64 positions. For narrow outputs,
// several warps share a dot product and sum the FP32 partials in order.
template <bool Packed, int Split, int M = 16, int N = 16, int Count = 1, int Warps = Split>
__global__ __launch_bounds__(32 * Warps, Split == 8 && N == 16 ? 4 : 1) void product(
    const BF* x, DraftBundle bundle, const BF* dense, BF* dense_out, int n, int m, int width) {
  static_assert(N % BlockSize == 0 && N <= BlockSize * MaxParallel);
  int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
  int warp = threadIdx.x / 32;
  int row = (Split == 1 ? blockIdx.x * (blockDim.x / 32) + warp : blockIdx.x) * M;
  int t = blockIdx.y * N;
  Matrix matrix{};
  BF* out = dense_out;
  if constexpr (Packed) {
    auto p = select_draft<Count>(bundle, row);
    matrix = p.weight;
    out = p.out;
    m = matrix.rows;
    width = matrix.width;
  }
  if (row >= m) return;
  int groups = width / 256;
  float acc[N / 16][M / 8][4] = {};
  constexpr int Unroll = Split == 1 && N >= 32 ? 2 : 1;
#pragma unroll Unroll
  for (int g = warp % Split; g < groups; g += Split) {
    float offset[M / 8], scale[M / 8];
#pragma unroll
    for (int i = 0; i < M / 8; ++i) {
      int index = (row + r + i * 8) * groups + g;
      if constexpr (Packed) {
        offset[i] = matrix.offset[index];
        scale[i] = matrix.scale[index];
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int k = j * 4 + c;
      uint4 code[M / 8];
#pragma unroll
      for (int i = 0; i < M / 8; ++i) {
        if constexpr (Packed) {
          int col = ((row / 8 + i) * groups + g) * 256 + (k / 16) * 128 + r * 16 + k % 16;
          code[i] = expand(matrix.codes[col], offset[i], scale[i]);
        } else {
          int group = (row + i * 8 + r) * groups + g;
          code[i] = reinterpret_cast<const uint4*>(dense)[group * 32 + k];
        }
      }
#pragma unroll
      for (int b = 0; b < N / 16; ++b) {
        int tok = t + 16 * b + r;
        auto* first = reinterpret_cast<const uint4*>(x + min(n - 1, tok) * width);
        auto* second = reinterpret_cast<const uint4*>(x + min(n - 1, tok + 8) * width);
        uint4 p = first[g * 32 + k], q = second[g * 32 + k];
#pragma unroll
        for (int i = 0; i < M / 8; ++i) {
          uint4 y = code[i];
          mma16(acc[b][i], p.x, q.x, p.y, q.y, y.x, y.y);
          mma16(acc[b][i], p.z, q.z, p.w, q.w, y.z, y.w);
        }
      }
    }
  }
  if constexpr (Split > 1) {
    __shared__ float4 sums[N / BlockSize][Split][32][M / 8];
#pragma unroll
    for (int b = 0; b < N / BlockSize; ++b)
#pragma unroll
      for (int i = 0; i < M / 8; ++i) {
        auto a = acc[b][i];
        sums[b][warp][lane][i] = make_float4(a[0], a[1], a[2], a[3]);
      }
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int b = 0; b < N / BlockSize; ++b)
#pragma unroll
      for (int d = 1; d < Split; ++d)
#pragma unroll
        for (int i = 0; i < M / 8; ++i) {
          auto v = sums[b][d][lane][i];
          auto a = acc[b][i];
          a[0] += v.x;
          a[1] += v.y;
          a[2] += v.z;
          a[3] += v.w;
        }
  }
#pragma unroll
  for (int b = 0; b < N / 16; ++b)
#pragma unroll
    for (int i = 0; i < M / 8; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int pos = t + b * 16 + r + 8 * h;
        if (pos < n)
          *reinterpret_cast<unsigned*>(out + pos * m + row + i * 8 + 2 * c) =
              pack_bf(acc[b][i][2 * h], acc[b][i][2 * h + 1]);
      }
}
void product4(cudaStream_t s, const BF* x, Matrix w, BF* out, int n = BlockSize, bool bulk = false) {
  DraftBundle bundle{{w, out}, {}};
  auto run = [&]<int Split, int M = 16, int N = 16, int Warps = Split>() {
    constexpr int rows = M * Warps / Split;
    dim3 grid((w.rows + rows - 1) / rows, (n + N - 1) / N);
    product<true, Split, M, N, 1, Warps><<<grid, 32 * Warps, 0, s>>>(x, bundle, nullptr, nullptr, n,
                                                                     w.rows, w.width);
  };
  if (bulk || n > BlockSize) {
    if (w.width > FF)
      run.template operator()<1, 16, 64>();
    else
      run.template operator()<1, 16, 16, 4>();
  } else if (w.rows == Vocab)
    run.template operator()<1, 16, 16, 4>();
  else if (w.rows == FF || w.rows == KVWidth)
    run.template operator()<8>();
  else
    run.template operator()<4>();
}
void product4_pair(cudaStream_t s, const BF* x, Matrix w1, BF* out1, Matrix w2, BF* out2,
                   int n = BlockSize, bool bulk = false) {
  DraftBundle bundle{{w1, out1}, {w2, out2}};
  int total_rows = w1.rows + w2.rows;
  auto run = [&]<int Split, int M = 16, int N = 16, int Warps = Split>() {
    constexpr int rows = M * Warps / Split;
    dim3 grid((total_rows + rows - 1) / rows, (n + N - 1) / N);
    product<true, Split, M, N, 2, Warps><<<grid, 32 * Warps, 0, s>>>(x, bundle, nullptr, nullptr, n,
                                                                     total_rows, w1.width);
  };
  if (bulk || n > BlockSize)
    run.template operator()<1, 16, 16, 4>();
  else
    run.template operator()<8>();
}
// Each sequence supplies exactly one 16-token block. Share the W4
// expansion across blocks while keeping the original split-K summation
// order, even for the narrow assistant projections.
void project_blocks(cudaStream_t s, const BF* x, Matrix w, BF* out, int count) {
  if (count == 1) return product4(s, x, w, out);
  DraftBundle bundle{{w, out}, {}};
  auto project = [&]<int Blocks>() {
    constexpr int N = BlockSize * Blocks;
    auto run = [&]<int Split, int Width, int Warps = Split>() {
      constexpr int rows = 16 * Warps / Split;
      product<true, Split, 16, Width, 1, Warps>
          <<<dim3((w.rows + rows - 1) / rows, N / Width), Warps * 32, 0, s>>>(x, bundle, nullptr, nullptr,
                                                                              N, w.rows, w.width);
    };
    if (w.rows == Vocab)
      run.template operator()<1, N, 4>();
    else if (w.rows == KVWidth)
      run.template operator()<8, BlockSize>();
    else if (w.rows == FF)
      // Two 32-row tiles keep the eight-way split in registers.
      run.template operator()<8, Blocks == 4 ? 32 : N>();
    else
      run.template operator()<4, N>();
  };
  if (count == 2)
    project.template operator()<2>();
  else if (count == 3)
    project.template operator()<3>();
  else
    project.template operator()<4>();
}
void project_blocks_pair(cudaStream_t s, const BF* x, Matrix w1, BF* out1, Matrix w2, BF* out2,
                         int count) {
  if (count == 1) return product4_pair(s, x, w1, out1, w2, out2);
  DraftBundle bundle{{w1, out1}, {w2, out2}};
  int total_rows = w1.rows + w2.rows;
  auto project = [&]<int Blocks>() {
    constexpr int N = BlockSize * Blocks;
    auto run = [&]<int Width>() {
      product<true, 8, 16, Width, 2, 8><<<dim3((total_rows + 15) / 16, N / Width), 8 * 32, 0, s>>>(
          x, bundle, nullptr, nullptr, N, total_rows, w1.width);
    };
    if (w1.rows == KVWidth)
      run.template operator()<BlockSize>();
    else
      run.template operator()<Blocks == 4 ? 32 : N>();
  };
  if (count == 2)
    project.template operator()<2>();
  else if (count == 3)
    project.template operator()<3>();
  else
    project.template operator()<4>();
}
void product16(cudaStream_t s, const BF* x, const BF* w, BF* out, int rows, int count) {
  product<false, 8, 8, 16, 1, 8>
      <<<dim3(rows / 8, count), 256, 0, s>>>(x, {}, w, out, BlockSize * count, rows, Hidden);
}
__global__ void seed(Matrix embed, BF* out, const int2* state) {
  int t = blockIdx.x;
  int token = t ? Mask : state->y;
  for (int i = threadIdx.x; i < Hidden / 8; i += blockDim.x) {
    int group = token * (Hidden / 256) + i / 32;
    unsigned q = embed.codes[token * (Hidden / 8) + i];
    reinterpret_cast<uint4*>(out + t * Hidden)[i] =
        expand(q, float(embed.offset[group]), float(embed.scale[group]));
  }
}
template <bool Output>
__global__ void convolve(const BF* input, const BF* base, const BF* coeff, BF* result) {
  int t = blockIdx.x;
  int side = Output ? 1 : 0;
  const auto* x = input + t * Hidden;
  base += side * 2 * Hidden;
  coeff += t * Coeff + side * 2 * Groups;
  for (int j = threadIdx.x; j < Hidden; j += blockDim.x) {
    float v = float(x[j]) * (float(base[j]) + float(coeff[j / 16]));
    if (t % BlockSize)
      v += float(x[j - Hidden]) * (float(base[j + Hidden]) + float(coeff[j / 16 + Groups]));
    result[t * Hidden + j] = Output ? float(result[t * Hidden + j]) + bf(v) : v;
  }
}
// The anchor and mask embeddings form a bidirectional block. Only projected
// target states are committed to this cache. Speculative rows stay separate.
template <bool Commit>
__global__ void qk(BF* q, BF* k, const BF* v, const BF* qnorm, const BF* knorm, BF* cache, int start,
                   const int2* state = nullptr) {
  if constexpr (!Commit) start = state->x;
  int t = blockIdx.y;
  int h = blockIdx.x;
  bool query = !Commit && h >= 8;
  int offset = (query ? t * Q + (h - 8) * Dim : t * KVWidth + h * Dim);
  BF* src = (query ? q : k) + offset;
  auto* weight = query ? qnorm : knorm;
  int d = threadIdx.x;
  float a = src[d], b = src[d + 64];
  float inv = rsqrtf(block_reduce(a * a + b * b) / 128.f + 1.e-5f);
  a = bf((a * inv) * float(weight[d]));
  b = bf((b * inv) * float(weight[d + 64]));
  float theta = (start + t) * powf(500000.f, -d / 64.f);
  float cs = bf(cosf(theta)), sn = bf(sinf(theta));
  BF* dst = Commit ? cache + ((start + t) % Ring) * KVStride + h * Dim : src;
  dst[d] = bf(a * cs) - bf(b * sn);
  dst[d + 64] = bf(b * cs) + bf(a * sn);
  if (Commit) {
    dst[d + KVWidth] = v[offset + d];
    dst[d + KVWidth + 64] = v[offset + d + 64];
  }
}
// Tile 16 positions from a single assistant head together. All queries can
// see the entire speculative block. Only the left edge of the prior window
// changes with t. Each warp produces a disjoint partial softmax.
template <int Parts, int W>
__global__ void draft_tiles(const BF* query, const BF* key, const BF* value, const BF* cache,
                            float* partial, int pos, const int2* state) {
  if (state) pos = state->x;
  int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4, warp = threadIdx.x / 32;
  int head = blockIdx.x, group = (head / 4) * Dim, split = blockIdx.y * W + warp;
  int first = max(0, pos - Window + 1), end = pos + BlockSize;
  int tiles = (end - first + 15) / 16;
  int begin = first + 16 * (tiles * split / Parts), stop = first + 16 * (tiles * (split + 1) / Parts);
  uint4 q[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto* row = reinterpret_cast<const uint4*>(query + (r + 8 * i) * Q + head * Dim);
#pragma unroll
    for (int d = 0; d < 4; ++d) q[i][d] = row[4 * d + c];
  }
  float accum[16][4] = {}, peak[2] = {-1e30f, -1e30f}, mass[2] = {};
  __shared__ uint4 sm[W][16][16];
  for (int k = begin; k < stop; k += 16) {
    float scores[2][4] = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int time = min(k + 8 * j + r, end - 1);
      auto* kp = time >= pos ? key + (time - pos) * KVWidth : cache + (time % Ring) * KVStride;
      auto* row = reinterpret_cast<const uint4*>(kp + group);
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        auto a = q[0][d], b = q[1][d], x = row[d * 4 + c];
        mma16(scores[j], a.x, b.x, a.y, b.y, x.x, x.y);
        mma16(scores[j], a.z, b.z, a.w, b.w, x.z, x.w);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int t = i * 2 + lane / 16, d = lane % 16, time = min(k + t, end - 1);
      auto* vp =
          time >= pos ? value + (time - pos) * KVWidth : cache + (time % Ring) * KVStride + KVWidth;
      sm[warp][t][d ^ (t % 8)] = reinterpret_cast<const uint4*>(vp + group)[d];
    }
    unsigned weights[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float best = peak[i];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          int at = k + 8 * j + 2 * c + h;
          auto& y = scores[j][2 * i + h];
          y = at < end && at >= pos + r + 8 * i - Window + 1 ? y * .0883883476483f : -1e30f;
          best = fmaxf(best, y);
        }
      }
      best = max4(best);
      float f = __expf(peak[i] - best), total = 0;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float a = __expf(scores[j][2 * i] - best), b = __expf(scores[j][2 * i + 1] - best);
        total += a + b;
        weights[i][j] = pack_bf(a, b);
      }
      peak[i] = best;
      mass[i] = mass[i] * f + sum4(total);
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        accum[d][2 * i] *= f;
        accum[d][2 * i + 1] *= f;
      }
    }
    __syncwarp();
    apply_values(sm[warp], 0, weights, accum);
    __syncwarp();
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float* dst = partial + (((r + 8 * i) * Heads + head) * Parts + split) * PartialSize;
    if (!c) {
      dst[Dim] = peak[i];
      dst[Dim + 1] = mass[i];
    }
#pragma unroll
    for (int d = 0; d < 16; ++d)
      *reinterpret_cast<float2*>(dst + d * 8 + c * 2) =
          make_float2(accum[d][2 * i], accum[d][2 * i + 1]);
  }
}
template <int Parts>
__global__ void combine_draft(const float* partial, BF* out) {
  int row = blockIdx.x, d = threadIdx.x;
  const auto* ptr = partial + row * Parts * PartialSize;
  __shared__ float weights[Parts];
  __shared__ float mass;
  if (d < 32) {
    float peak = -1e30f;
#pragma unroll
    for (int i = d; i < Parts; i += 32) peak = fmaxf(peak, ptr[i * PartialSize + Dim]);
    peak = warp_reduce<true>(peak);
    float sum = 0;
#pragma unroll
    for (int i = d; i < Parts; i += 32) {
      weights[i] = __expf(ptr[i * PartialSize + Dim] - peak);
      sum += weights[i] * ptr[i * PartialSize + Dim + 1];
    }
    sum = warp_sum(sum);
    if (!d) mass = sum;
  }
  __syncthreads();
  float y = 0;
#pragma unroll 8
  for (int i = 0; i < Parts; ++i) y += ptr[i * PartialSize + d] * weights[i];
  out[row * Dim + d] = y / mass;
}

__device__ __forceinline__ unsigned rank_key(float v, int i) {
  unsigned bits = __float_as_uint(v) >> 16;
  if (bits == 0x8000) bits = 0;
  bits ^= (bits & 0x8000) ? 0xffff : 0x8000;
  return (bits << 16) | (0xffff - i);
}
template <bool Final>
__global__ void top16(const BF* logits, Candidate* candidates, Proposal* result) {
  static_assert(Tile <= 65536 && Tiles * Top <= 65536);
  int t = blockIdx.y + 1, lane = threadIdx.x;
  constexpr int Count = Final ? (Tiles * Top + 255) / 256 : Tile / 256;
  const BF* row = Final ? nullptr : logits + t * Vocab;
  const Candidate* tmp = Final ? candidates + t * Tiles * Top : nullptr;
  unsigned keys[Count];
#pragma unroll
  for (int j = 0; j < Count; ++j) {
    int i = j * 256 + lane;
    if constexpr (Final) {
      keys[j] = i < Tiles * Top ? rank_key(tmp[i].score, i) : 0;
    } else {
      int index = blockIdx.x * Tile + i;
      keys[j] = index < Vocab ? rank_key(float(row[index]), i) : 0;
    }
  }
  using Sort = cub::BlockRadixSort<unsigned, 256, Count>;
  __shared__ typename Sort::TempStorage scratch;
  Sort(scratch).SortDescendingBlockedToStriped(keys);
  if (lane < Top) {
    int i = 0xffff - (keys[0] & 0xffff);
    if constexpr (Final)
      result->candidates[t][lane] = tmp[i];
    else {
      int id = blockIdx.x * Tile + i;
      candidates[(t * Tiles + blockIdx.x) * Top + lane] = {float(row[id]), id};
    }
  }
}
// The assistant predicts pairwise corrections. Evaluate all possible
// predecessors in parallel so that alternative paths use their own scores.
__global__ void score_pairs(Proposal* result, const BF* hidden, const BF* prev, const BF* next,
                            const int2* state) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int t = blockIdx.x + 1, row = blockIdx.y;
  if (t == 1 && row) return;
  int last = t == 1 ? state->y : result->candidates[t - 1][row].id;
  auto cand = result->candidates[t][warp];
  float score = 0;
#pragma unroll
  for (int i = 0; i < Rank / 32; ++i) {
    int j = lane + i * 32;
    score +=
        float(hidden[t * Rank + j]) * float(prev[last * Rank + j]) * float(next[cand.id * Rank + j]);
  }
  score = warp_sum(score);
  if (!lane) result->transition[t][row][warp] = cand.score + score;
}

void attention_block(cudaStream_t s, const BF* q, const BF* k, const BF* v, const BF* cache, BF* out,
                     int pos, float* partial, const int2* state) {
  auto run = [&]<int Parts, int W>() {
    draft_tiles<Parts, W><<<dim3(Heads, Parts / W), 32 * W, 0, s>>>(q, k, v, cache, partial, pos, state);
    combine_draft<Parts><<<Heads * BlockSize, Dim, 0, s>>>(partial, out);
  };
  if (pos < 768)
    run.template operator()<8, 2>();
  else
    run.template operator()<16, 4>();
}
}  // namespace

void attend(cudaStream_t s, const BF* q, const BF* k, const BF* v, const BF* cache, BF* out, int pos,
            float* partial) {
  attention_block(s, q, k, v, cache, out, pos, partial, nullptr);
}

Drafter::Drafter(Runtime& runtime)
    : Drafter(runtime, std::make_shared<Model>(runtime.config().draft_root)) {
}
Drafter::Drafter(Runtime& runtime, std::shared_ptr<const Model> model)
    : target_(runtime),
      weights_(std::move(model)),
      model_(*weights_),
      cache_(size_t(Depth) * Ring * KVStride),
      encoded_(ContextBatch * Hidden),
      x_(MaxParallel * BlockSize * Hidden),
      work_(MaxParallel * BlockSize * Hidden),
      coef_(MaxParallel * BlockSize * Coeff),
      input_(MaxParallel * BlockSize * Hidden),
      q_(MaxParallel * BlockSize * Q),
      k_(ContextBatch * KVWidth),
      v_(ContextBatch * KVWidth),
      attention_(MaxParallel * BlockSize * Q),
      gate_(MaxParallel * BlockSize * FF),
      up_(MaxParallel * BlockSize * FF),
      projection_(MaxParallel * BlockSize * Rank),
      logits_(MaxParallel * BlockSize * Vocab),
      candidates_(BlockSize * Tiles * Top),
      device_(1) {
  target_.enable_features();
}
// A short last slice of a large projection uses the same accumulation
// order as the rest, even when the feature ring wraps inside the slice.
void Drafter::append(int start, int n, bool bulk) {
  auto s = target_.stream();
  const BF* src = target_.features() + size_t(start % Ring) * FeatureCount * Hidden;
  product4(s, src, model_.fc, encoded_.get(), n, bulk);
  norm(s, encoded_.get(), encoded_.get(), model_.hidden_norm, n, false, false);
  for (int i = 0; i < Depth; ++i) {
    auto& l = model_.layers[i];
    product4_pair(s, encoded_.get(), l.k, k_.get(), l.v, v_.get(), n, bulk);
    qk<true><<<dim3(8, n), 64, 0, s>>>(nullptr, k_.get(), v_.get(), nullptr, l.knorm,
                                       cache_.get() + i * Ring * KVStride, start);
  }
}
Proposal Drafter::propose(int anchor) {
  auto s = target_.stream();
  int pos = target_.position();
  check(pos >= committed_ && anchor >= 0 && anchor < Vocab, "Invalid DFlash-2 context");
  // A small edit near the end of a long document can move the left edge
  // of the window backwards. Project just the missing rows. The target
  // ring already contains the entire attention window after reuse.
  int window_start = std::max(0, pos - Window + 1);
  for (int left = window_start; left < first_;) {
    int n = std::min({ContextBatch, first_ - left, Ring - left % Ring});
    append(left, n, true);
    left += n;
  }
  first_ = std::min(first_, window_start);
  if (committed_ < pos - Window) first_ = committed_ = pos - Window;
  first_ = std::max(first_, pos - Ring);
  bool bulk = pos - committed_ > BlockSize;
  while (committed_ < pos) {
    int n = std::min({ContextBatch, pos - committed_, Ring - committed_ % Ring});
    append(committed_, n, bulk);
    committed_ += n;
  }
  // Only the anchor and the absolute position change between blocks.
  // Capture one graph per attention split count. The prefix append above
  // is variable in length and may wrap in the feature ring.
  host_state_[0] = {pos, anchor};
  state_.upload(host_state_.data(), 1, s);
  if (auto* batch = target_.batcher(); batch && batch->decoders() > 1) {
    Step step{target_, BlockSize, BlockSize, int(pos >= 768),         nullptr, nullptr,
              0,       {},        true,      target_.config().graphs, this};
    batch->run(step);
  } else
    single();
  device_.download(host_proposal_.data(), 1, s);
  target_.sync();
  return host_proposal_[0];
}
void Drafter::single() {
  auto s = target_.stream();
  Step item{target_, BlockSize, BlockSize, int(target_.position() >= 768), nullptr, nullptr,
            0,       {},        true,      target_.config().graphs,        this};
  Step* ptr = &item;
  auto block = [&] { forward({&ptr, 1}); };
  if (item.graph) {
    Graph& graph = proposals_[item.bucket];
    if (!graph.exec) graph.capture(s, block);
    GPU(cudaGraphLaunch(graph.exec, s));
  } else
    block();
}
void Drafter::forward(std::span<Step*> work) {
  auto s = target_.stream();
  int count = work.size();
  int n = count * BlockSize;
  auto x = x_.get(), tmp = work_.get(), in = input_.get();
  auto each = [&](auto f) {
    for (int b = 0; b < count; ++b) f(*work[b]->proposal, b * BlockSize);
  };
  each([&](Drafter& d, int off) {
    seed<<<BlockSize, 256, 0, s>>>(target_.decoder().embed, x + off * Hidden, d.state_.get());
  });
  for (int i = 0; i < Depth; ++i) {
    auto& l = model_.layers[i];
    auto begin = [&](const BF* scale, Conv conv) {
      norm(s, x, tmp, scale, n, false, false);
      product16(s, tmp, conv.project, coef_.get(), Coeff, count);
      convolve<false><<<n, 512, 0, s>>>(tmp, conv.base, coef_.get(), in);
    };
    begin(l.first, l.attention);
    project_blocks(s, in, l.q, q_.get(), count);
    project_blocks_pair(s, in, l.k, k_.get(), l.v, v_.get(), count);
    each([&](Drafter& d, int off) {
      auto q = q_.get() + off * Q, k = k_.get() + off * KVWidth, v = v_.get() + off * KVWidth;
      qk<false><<<dim3(Heads + 8, BlockSize), 64, 0, s>>>(q, k, nullptr, l.qnorm, l.knorm, nullptr, 0,
                                                          d.state_.get());
      // Head logits are not live until after the last layer.
      static_assert(AttentionFloats * sizeof(float) <= BlockSize * Vocab * sizeof(BF));
      attention_block(s, q, k, v, d.cache_.get() + i * Ring * KVStride, attention_.get() + off * Q,
                      d.target_.position(), reinterpret_cast<float*>(logits_.get()), d.state_.get());
    });
    project_blocks(s, attention_.get(), l.o, tmp, count);
    convolve<true><<<n, 512, 0, s>>>(tmp, l.attention.base, coef_.get(), x);
    begin(l.second, l.mlp);
    project_blocks(s, in, l.gate, gate_.get(), count);
    project_blocks(s, in, l.up, up_.get(), count);
    gate(s, up_.get(), gate_.get(), n, FF, true);
    project_blocks(s, up_.get(), l.down, tmp, count);
    convolve<true><<<n, 512, 0, s>>>(tmp, l.mlp.base, coef_.get(), x);
  }
  norm(s, x, tmp, model_.final_norm, n, false, false);
  product16(s, tmp, model_.selector, projection_.get(), Rank, count);
  project_blocks(s, tmp, target_.decoder().head, logits_.get(), count);
  each([&](Drafter& d, int off) {
    top16<false><<<dim3(Tiles, BlockSize - 1), 256, 0, s>>>(logits_.get() + off * Vocab,
                                                            candidates_.get(), nullptr);
    top16<true><<<dim3(1, BlockSize - 1), 256, 0, s>>>(nullptr, candidates_.get(), d.device_.get());
    score_pairs<<<dim3(BlockSize - 1, Top), Top * 32, 0, s>>>(
        d.device_.get(), projection_.get() + off * Rank, model_.prev, model_.next, d.state_.get());
  });
}
}  // namespace glimmer::draft
