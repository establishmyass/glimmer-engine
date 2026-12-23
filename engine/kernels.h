#pragma once
#include <span>

#include "weights.h"
namespace glimmer {
__host__ __device__ constexpr bool split_bytes(int n) {
  return n > 1 && n < 64;
}
struct Activations {
  int2* codes;   // INT8, split into high and low nibbles for verification batches.
  float* scale;  // FP16 rounded, promoted to FP32.
  int* sums;     // [group, token], sums over groups of 256.
};
struct Cache {
  void* data;
  int capacity;  // Ring for local, user context for global.
};
// Speculative rows are physically consecutive. Each one may attend only
// to the prefix and to the rows along its path, including the row itself.
struct Branch {
  int depth;
  unsigned char path[BlockSize];
};
struct CacheBank {
  Cache layers[Layers];
};
void gather_path(cudaStream_t, CacheBank, BF* features, int start, Branch selected);
constexpr int MaxWarps = 16384;
constexpr int PartialSize = Dim + 4;
constexpr int Shortlist = 64, WideShortlist = 256;
template <int K>
inline constexpr int ChoiceTile = K <= Shortlist ? 4096 : 8192;
template <int K>
inline constexpr int ChoiceTiles = (Vocab + ChoiceTile<K> - 1) / ChoiceTile<K>;
constexpr int ChoiceScratch = ChoiceTiles<WideShortlist> * WideShortlist;
static_assert(ChoiceScratch >= ChoiceTiles<Shortlist> * Shortlist);
struct Choice {
  float score;
  int id;
};
constexpr int MaxSeparate = 2048;
void separate_choices(cudaStream_t, float* logits, const int* ids, int count, int rows, Choice* saved);
void top_choices(cudaStream_t, const float* logits, Choice* result, Choice* intermediate, int n, int k);
static_assert(Ring >= Window + MaxBatch);
void save_features(cudaStream_t, const BF* x, BF* ring, int slot, int n, const int* pos);
void embeddings(cudaStream_t, Matrix table, const int* ids, BF* x, int n, const BF* media);
void norm(cudaStream_t, const BF* in, BF* out, const BF* weight, int n, bool residual, bool centered);
void residual_quantize(cudaStream_t s, const BF* in, BF* residual, const BF* after, const BF* before,
                       Activations a, int n);
void gate_quantize(cudaStream_t s, const BF* x, const BF* g, Activations a, int n, bool swiglu);
void quantize(cudaStream_t, const BF* in, Activations a, int n, int width);
// Target linear projections require tiled codes. Call once at model load.
void tile_matrix(cudaStream_t, Matrix matrix);
void linear(cudaStream_t, Matrix matrix, Activations a, BF* out, int n);
void project_heads(cudaStream_t, const DecoderLayer&, Activations, BF* q, BF* k, BF* v, BF* gate, int n);
void project_cache(cudaStream_t, const DecoderLayer&, Activations, BF* k, BF* v, int n);
void project_mlp(cudaStream_t, const DecoderLayer&, Activations, BF* up, BF* swish, int n);
void gate(cudaStream_t, BF* values, const BF* gates, int n, int width, bool swiglu);
void finish(cudaStream_t, const BF* head, float* logits, int n);
void pack_scores(cudaStream_t, const float* logits, BF* packed, int n);
void rotary(cudaStream_t, const int* start, BF* trig, int n, const Branch* branches = nullptr);
void prepare(cudaStream_t, BF* query, const BF* key, const BF* value, const BF* trig, const int* start,
             Cache cache, bool global, int n);
void prepare_cache(cudaStream_t, const BF* key, const BF* value, const int* start, Cache cache, int n);
// Temporary unpacked K and V for a single global KV head at a time.
inline constexpr size_t staging_elements(int n) {
  return size_t((n + 15) / 16) * 16 * 2 * Dim;
}
// 32 rows per tile. One signed byte for K, one E4M3 byte for V
// and one FP32 key scale per row. Scratch sizes use BF16 elements.
inline constexpr size_t fast_staging_elements(int n) {
  return size_t((n + 31) / 32) * 32 * (2 * Dim + sizeof(float)) / sizeof(BF);
}
inline constexpr int FastStart = 16384;
inline constexpr int WidePrefill = 131072;
// One query, one 16-head group, up to 512 partial outputs in FP32.
inline constexpr size_t StagedPartial = 16ull * 512 * PartialSize * sizeof(float) / sizeof(BF);
// Optional text prefill. Select representatives separately for each layer
// and KV head. The original keys, values and RoPE positions remain intact.
constexpr int SparseStart = 32768, SparseHeader = 4096, SparseRecent = 8192;
constexpr int SparseSegment = 128, SparseSelected = 16;
struct SparseIndex {
  int start;
  int keys[2][(MaxContext - SparseHeader) / SparseSegment * SparseSelected];
};
struct SparseRange {
  SparseIndex* index = nullptr;
  int ready = SparseHeader, end = SparseHeader;
  __host__ __device__ int omitted() const {
    return (end - SparseHeader) / SparseSegment * (SparseSegment - SparseSelected);
  }
};
void attention(cudaStream_t, const BF* query, BF* output, const int* start, Cache cache, bool global,
               int n, int bucket, float* partial, const Branch* branches = nullptr,
               std::span<BF> staging = {}, SparseRange sparse = {}, bool dynamic_start = false,
               bool fast = false, StreamBranch* branch = nullptr);
}  // namespace glimmer
