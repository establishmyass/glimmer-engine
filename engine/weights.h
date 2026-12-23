#pragma once
#include <array>
#include <unordered_map>
#include <vector>

#include "device.h"
namespace glimmer {
// The file storage is contiguous. Pointers returned by tensor() live as long as the store.
enum class WeightSet { Text, Vision, Draft };
struct Matrix;
class Weights {
  struct Tensor {
    const unsigned char* data;
    std::string type;
    std::vector<size_t> shape;
    mutable bool used = false;
  };
  std::vector<Buffer<unsigned char>> shards_;
  std::vector<std::array<uint64_t, 5>> revisions_;
  std::unordered_map<std::string, Tensor> tensors_;
  bool gguf_ = false;
  void load_gguf(const fs::path& root, WeightSet set, bool inspect_only);

 public:
  explicit Weights(const fs::path& root, WeightSet set, bool inspect_only = false);
  bool is_gguf() const { return gguf_; }
  template <class T>
  const T* tensor(const std::string& name, std::initializer_list<size_t> shape) const {
    auto it = tensors_.find(name);
    check(it != tensors_.end(), "Checkpoint is missing " + name);
    const auto& t = it->second;
    constexpr const char* type = std::is_same_v<T, BF>            ? "BF16"
                                 : std::is_same_v<T, F16>         ? "F16"
                                 : std::is_same_v<T, signed char> ? "I8"
                                                                  : "U8";
    check(t.type == type && t.shape == std::vector<size_t>(shape),
          "Unexpected dtype or shape for " + name);
    t.used = true;
    return reinterpret_cast<const T*>(t.data);
  }
  Matrix matrix(const std::string& name, size_t rows, size_t width) const;
  void check_all() const;
  size_t bytes() const;
  const auto& revisions() const { return revisions_; }
};
struct Matrix {
  const unsigned* codes;
  const F16 *scale, *offset;
  int rows, width;
};
struct DecoderLayer {
  const BF *pre_attn, *post_attn, *pre_ff, *post_ff;
  Matrix query, key, value, gate, output, up, swish, down;
};
struct Decoder {
  Weights store;
  Matrix embed, head;
  std::array<DecoderLayer, Layers> layer;
  const BF* norm;
  explicit Decoder(const fs::path& root, bool inspect_only = false);
};
}  // namespace glimmer
