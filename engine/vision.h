#pragma once
#include <functional>
#include <span>

#include "weights.h"
namespace glimmer {
namespace vision {
inline constexpr int Width = 1536, HeadDim = 96, Inner = 8960, Pixel = 14, Depth = 50, PatchWidth = 1176;
struct Affine {
  const unsigned char* u4;
  const signed char* i8;
  const F16 *scale, *minimum;
  const BF* bias;
  int rows, width;
};
struct LayerNorm {
  const BF *weight, *bias;
};
struct Block {
  LayerNorm first, second;
  Affine q, k, v, out, fc1, fc2;
};
struct Model {
  Weights store;
  const BF *patch, *position, *adapter1, *adapter2, *projection;
  LayerNorm pre, post;
  std::array<Block, Depth> layers;
  explicit Model(const fs::path& root, bool inspect_only = false);
};
// Both frames are RGB24 in raster order. Pass the same frame twice for a still.
struct Frames {
  int width, height;
  std::span<const unsigned char> first, second;
  bool video;
  int count() const {
    int cell = video ? 56 : 28;
    return (width / cell) * (height / cell);
  }
};
using Trace = std::function<void(int, const BF*, size_t)>;
void encode(cudaStream_t stream, const Model& model, const Frames& input, BF* features,
            const std::function<bool()>& cancel = {}, const Trace& trace = {});
}  // namespace vision
}  // namespace glimmer
