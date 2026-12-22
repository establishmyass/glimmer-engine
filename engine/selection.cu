#include <math_constants.h>

#include <cub/block/block_radix_sort.cuh>

#include "kernels.h"

namespace glimmer {
namespace {
constexpr int Items = 16;

// finish() produces BF16 scores in float storage. This bijection sorts finite
// scores, treats signed zeros alike and breaks ties by the smaller token ID.
// At stage two the list is already ordered by tile, then by rank within tile.
__device__ __forceinline__ unsigned rank_key(float v, int i) {
  unsigned bits = __float_as_uint(v) >> 16;
  if (bits == 0x8000) bits = 0;
  bits ^= (bits & 0x8000) ? 0xffff : 0x8000;
  return (bits << 16) | (0xffff - i);
}

template <bool Final, int K>
__global__ void select_best(const float* logits, Choice* partial, Choice* result) {
  constexpr int Threads = ChoiceTile<K> / Items;
  int tile = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
  const float* row = logits + t * Vocab;
  Choice* tmp = partial + t * ChoiceTiles<K> * K;
  unsigned keys[Items], key = 0;
  constexpr int Count = Final ? ChoiceTiles<K> * K : Vocab;
  constexpr int Visits = Final && K == 1 ? 1 : Items;
#pragma unroll
  for (int j = 0; j < Visits; ++j) {
    int i = j * Threads + lane;
    int index = tile * ChoiceTile<K> + i;
    unsigned value = index < Count ? rank_key(Final ? tmp[i].score : row[index], i) : 0;
    if constexpr (K == 1)
      key = max(key, value);
    else
      keys[j] = value;
  }
  if constexpr (K == 1) {
    __shared__ unsigned winners[Threads / 32];
    key = __reduce_max_sync(0xffffffff, key);
    if (!(lane % 32)) winners[lane / 32] = key;
    __syncthreads();
    if (lane >= 32) return;
    key = __reduce_max_sync(0xffffffff, lane < Threads / 32 ? winners[lane] : 0u);
  } else {
    using Sort = cub::BlockRadixSort<unsigned, Threads, Items>;
    __shared__ typename Sort::TempStorage scratch;
    Sort(scratch).SortDescendingBlockedToStriped(keys);
    key = keys[0];
  }
  if (lane < K) {
    int i = 0xffff - (key & 0xffff);
    if constexpr (Final)
      result[t * K + lane] = tmp[i];
    else {
      int id = tile * ChoiceTile<K> + i;
      tmp[tile * K + lane] = {row[id], id};
    }
  }
}
// Candidates whose scores depend on the accepted path must be available
// even when they were outside the original top-k. Exclude them from the
// common shortlist and return their raw scores separately.
__global__ void separate(float* logits, const int* ids, int count, Choice* saved) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int id = ids[i], t = blockIdx.y;
  auto& v = logits[t * Vocab + id];
  saved[t * count + i] = {v, id};
  v = -CUDART_INF_F;
}

template <int K>
void select(cudaStream_t s, const float* scores, Choice* result, Choice* tmp, int n) {
  constexpr int Threads = ChoiceTile<K> / Items;
  static_assert(ChoiceTiles<K> * K <= ChoiceTile<K>);
  static_assert(Vocab % ChoiceTile<K> == 0 || Vocab % ChoiceTile<K> >= K);
  select_best<false, K><<<dim3(ChoiceTiles<K>, n), Threads, 0, s>>>(scores, tmp, result);
  select_best<true, K><<<dim3(1, n), Threads, 0, s>>>(scores, tmp, result);
}
}  // namespace

void separate_choices(cudaStream_t s, float* logits, const int* ids, int count, int rows,
                      Choice* saved) {
  separate<<<dim3((count + 127) / 128, rows), 128, 0, s>>>(logits, ids, count, saved);
}
void top_choices(cudaStream_t s, const float* scores, Choice* result, Choice* tmp, int n, int k) {
  if (k == 1)
    select<1>(s, scores, result, tmp, n);
  else if (k == WideShortlist)
    select<WideShortlist>(s, scores, result, tmp, n);
  else
    select<Shortlist>(s, scores, result, tmp, n);
}
}  // namespace glimmer
