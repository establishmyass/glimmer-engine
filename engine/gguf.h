#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "weights.h"

namespace glimmer {

enum class GgmlType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_1 = 3,
  Q8_0 = 8,
  Q4_K = 12,
  BF16 = 30,
};

struct GgufValue {
  using Variant = std::variant<uint64_t, int64_t, double, bool, std::string, std::vector<std::string>,
                               std::vector<int64_t>, std::vector<uint64_t>, std::vector<double>,
                               std::vector<bool>>;
  Variant data;
};

struct GgufTensor {
  std::string name;
  std::vector<size_t> dims;  // GGML order: dims[0] is innermost/contiguous.
  uint32_t type = 0;
  uint64_t abs_offset = 0;
  size_t bytes = 0;
};

class GgufFile {
 public:
  explicit GgufFile(const fs::path& path, bool load_large_arrays = true);
  GgufFile(const GgufFile&) = delete;
  GgufFile& operator=(const GgufFile&) = delete;
  ~GgufFile();

  const fs::path& path() const { return path_; }
  size_t file_size() const { return size_; }
  uint32_t version() const { return version_; }
  uint64_t data_offset() const { return data_offset_; }
  const std::array<uint64_t, 5>& revision() const { return revision_; }

  bool has(std::string_view key) const;
  const std::string& str(std::string_view key) const;
  int64_t i64(std::string_view key) const;
  uint64_t u64(std::string_view key) const;
  double f64(std::string_view key) const;
  bool boolean(std::string_view key) const;
  const std::vector<std::string>& str_array(std::string_view key) const;
  std::vector<int64_t> int_array(std::string_view key) const;
  const std::vector<bool>& bool_array(std::string_view key) const;

  const std::unordered_map<std::string, GgufTensor>& tensors() const { return tensors_; }
  const GgufTensor& tensor(const std::string& name) const;
  void read(void* dst, size_t count, size_t offset) const;

 private:
  fs::path path_;
  int fd_ = -1;
  size_t size_ = 0;
  std::array<uint64_t, 5> revision_{};
  uint32_t version_ = 0;
  uint64_t data_offset_ = 0;
  std::unordered_map<std::string, GgufValue> kv_;
  std::unordered_map<std::string, GgufTensor> tensors_;
};

// Block converters from GGUF quantized layouts into Glimmer's native GPU layouts.
void unpack_q4k_block(const unsigned char* src144, unsigned char* dst_codes128, F16& dst_scale,
                      F16& dst_offset, std::string_view tensor_name);
void unpack_q4_1_block(const unsigned char* src20, unsigned char* dst_codes16, F16& dst_scale,
                       F16& dst_min);
void unpack_q8_0_block(const unsigned char* src34, signed char* dst_i8_32, F16& dst_scale);

// Convert llama.cpp interleaved RoPE row index [heads, head_dim/2, 2] back to
// HuggingFace / Glimmer split-half row index [heads, 2, head_dim/2].
inline size_t rope_unpermute_row(size_t gguf_row, size_t head_dim) {
  const size_t head = gguf_row / head_dim;
  const size_t k = gguf_row % head_dim;
  return head * head_dim + ((k & 1u) ? (head_dim / 2 + k / 2) : (k / 2));
}

bool is_gguf_file(const fs::path& path);
bool is_gguf_target(const fs::path& root);
fs::path resolve_gguf_path(const fs::path& root, WeightSet set, bool required = true);
bool has_draft_checkpoint(const fs::path& draft_root);
bool has_vision_checkpoint(const fs::path& vision_root);

}  // namespace glimmer
