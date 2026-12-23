#include "gguf.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>

#include "transfer.h"
#include "vision.h"

namespace glimmer {
namespace {

constexpr uint32_t GgufMagic = 0x46554747u;  // "GGUF" little-endian
constexpr size_t MaxHeaderBytes = 256u << 20;

size_t ggml_type_bytes(uint32_t type, const std::vector<size_t>& dims) {
  check(!dims.empty(), "GGUF tensor has zero dimensions");
  size_t block = 1, block_bytes = 0;
  switch (static_cast<GgmlType>(type)) {
    case GgmlType::F32:
      block = 1;
      block_bytes = 4;
      break;
    case GgmlType::F16:
    case GgmlType::BF16:
      block = 1;
      block_bytes = 2;
      break;
    case GgmlType::Q4_1:
      block = 32;
      block_bytes = 20;
      break;
    case GgmlType::Q8_0:
      block = 32;
      block_bytes = 34;
      break;
    case GgmlType::Q4_K:
      block = 256;
      block_bytes = 144;
      break;
    default:
      throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(type) +
                               ". Use the Meta INT4 QAT GGUF (Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf).");
  }
  check(dims[0] > 0 && dims[0] % block == 0, "GGUF tensor innermost dimension is not block-aligned");
  size_t total = dims[0] / block;
  for (size_t i = 1; i < dims.size(); ++i) {
    check(dims[i] > 0 && total <= SIZE_MAX / dims[i], "GGUF tensor shape overflow");
    total *= dims[i];
  }
  check(total <= SIZE_MAX / block_bytes, "GGUF tensor byte size overflow");
  return total * block_bytes;
}

class HeaderReader {
  const GgufFile& file_;
  std::vector<unsigned char> buf_;
  size_t pos_ = 0;

  void ensure(size_t need) {
    check(need <= file_.file_size() && pos_ <= file_.file_size() - need,
          "Truncated GGUF header in " + file_.path().string());
    if (pos_ + need <= buf_.size()) return;
    size_t next = std::max(buf_.size() * 2, pos_ + need);
    next = std::min(next, std::min(file_.file_size(), MaxHeaderBytes));
    check(pos_ + need <= next, "GGUF header exceeds 256 MiB limit in " + file_.path().string());
    size_t old = buf_.size();
    buf_.resize(next);
    file_.read(buf_.data() + old, next - old, old);
  }

 public:
  explicit HeaderReader(const GgufFile& file) : file_(file) {
    size_t initial = std::min(file.file_size(), size_t(32u << 20));
    buf_.resize(initial);
    if (initial) file_.read(buf_.data(), initial, 0);
  }

  size_t offset() const { return pos_; }

  template <class T>
  T read() {
    ensure(sizeof(T));
    T value{};
    std::memcpy(&value, buf_.data() + pos_, sizeof(T));
    pos_ += sizeof(T);
    return value;
  }

  std::string read_string() {
    uint64_t len = read<uint64_t>();
    check(len <= (16u << 20), "Excessive GGUF string length");
    ensure(size_t(len));
    std::string out(reinterpret_cast<const char*>(buf_.data() + pos_), size_t(len));
    pos_ += size_t(len);
    return out;
  }

  void skip_string() {
    uint64_t len = read<uint64_t>();
    check(len <= (16u << 20), "Excessive GGUF string length");
    ensure(size_t(len));
    pos_ += size_t(len);
  }

  void skip_value(uint32_t vtype) {
    switch (vtype) {
      case 0:
      case 1:
      case 7:
        ensure(1);
        pos_ += 1;
        return;
      case 2:
      case 3:
        ensure(2);
        pos_ += 2;
        return;
      case 4:
      case 5:
      case 6:
        ensure(4);
        pos_ += 4;
        return;
      case 8:
        skip_string();
        return;
      case 10:
      case 11:
      case 12:
        ensure(8);
        pos_ += 8;
        return;
      case 9: {
        uint32_t elem = read<uint32_t>();
        uint64_t len = read<uint64_t>();
        check(len <= (4u << 20), "Excessive GGUF array length");
        size_t elem_size = elem == 0 || elem == 1 || elem == 7    ? 1
                           : elem == 2 || elem == 3               ? 2
                           : elem == 4 || elem == 5 || elem == 6  ? 4
                           : elem == 10 || elem == 11 || elem == 12 ? 8
                                                                   : 0;
        if (elem_size) {
          check(len <= SIZE_MAX / elem_size, "GGUF array size overflow");
          size_t bytes = size_t(len) * elem_size;
          ensure(bytes);
          pos_ += bytes;
        } else {
          for (uint64_t i = 0; i < len; ++i) skip_value(elem);
        }
        return;
      }
      default:
        throw std::runtime_error("Unsupported GGUF metadata value type " + std::to_string(vtype));
    }
  }

  bool read_value(uint32_t vtype, bool load_large_arrays, GgufValue& out) {
    switch (vtype) {
      case 0:
        out.data = uint64_t(read<uint8_t>());
        return true;
      case 1:
        out.data = int64_t(read<int8_t>());
        return true;
      case 2:
        out.data = uint64_t(read<uint16_t>());
        return true;
      case 3:
        out.data = int64_t(read<int16_t>());
        return true;
      case 4:
        out.data = uint64_t(read<uint32_t>());
        return true;
      case 5:
        out.data = int64_t(read<int32_t>());
        return true;
      case 6:
        out.data = double(read<float>());
        return true;
      case 7: {
        uint8_t b = read<uint8_t>();
        check(b <= 1, "Invalid GGUF boolean value");
        out.data = bool(b);
        return true;
      }
      case 8:
        out.data = read_string();
        return true;
      case 10:
        out.data = read<uint64_t>();
        return true;
      case 11:
        out.data = read<int64_t>();
        return true;
      case 12:
        out.data = read<double>();
        return true;
      case 9: {
        uint32_t elem = read<uint32_t>();
        uint64_t len = read<uint64_t>();
        check(len <= (4u << 20), "Excessive GGUF array length");
        if (!load_large_arrays && len > 256) {
          size_t elem_size = elem == 0 || elem == 1 || elem == 7    ? 1
                             : elem == 2 || elem == 3               ? 2
                             : elem == 4 || elem == 5 || elem == 6  ? 4
                             : elem == 10 || elem == 11 || elem == 12 ? 8
                                                                     : 0;
          if (elem_size) {
            check(len <= SIZE_MAX / elem_size, "GGUF array size overflow");
            ensure(size_t(len) * elem_size);
            pos_ += size_t(len) * elem_size;
          } else {
            for (uint64_t i = 0; i < len; ++i) skip_value(elem);
          }
          return false;
        }
        if (elem == 8) {
          std::vector<std::string> v;
          v.reserve(size_t(len));
          for (uint64_t i = 0; i < len; ++i) v.push_back(read_string());
          out.data = std::move(v);
          return true;
        }
        if (elem == 7) {
          std::vector<bool> v;
          v.reserve(size_t(len));
          for (uint64_t i = 0; i < len; ++i) {
            uint8_t b = read<uint8_t>();
            check(b <= 1, "Invalid GGUF boolean array element");
            v.push_back(bool(b));
          }
          out.data = std::move(v);
          return true;
        }
        if (elem == 1 || elem == 3 || elem == 5 || elem == 11) {
          std::vector<int64_t> v;
          v.reserve(size_t(len));
          for (uint64_t i = 0; i < len; ++i) {
            if (elem == 1)
              v.push_back(read<int8_t>());
            else if (elem == 3)
              v.push_back(read<int16_t>());
            else if (elem == 5)
              v.push_back(read<int32_t>());
            else
              v.push_back(read<int64_t>());
          }
          out.data = std::move(v);
          return true;
        }
        if (elem == 0 || elem == 2 || elem == 4 || elem == 10) {
          std::vector<uint64_t> v;
          v.reserve(size_t(len));
          for (uint64_t i = 0; i < len; ++i) {
            if (elem == 0)
              v.push_back(read<uint8_t>());
            else if (elem == 2)
              v.push_back(read<uint16_t>());
            else if (elem == 4)
              v.push_back(read<uint32_t>());
            else
              v.push_back(read<uint64_t>());
          }
          out.data = std::move(v);
          return true;
        }
        if (elem == 6 || elem == 12) {
          std::vector<double> v;
          v.reserve(size_t(len));
          for (uint64_t i = 0; i < len; ++i)
            v.push_back(elem == 6 ? double(read<float>()) : read<double>());
          out.data = std::move(v);
          return true;
        }
        for (uint64_t i = 0; i < len; ++i) skip_value(elem);
        return false;
      }
      default:
        throw std::runtime_error("Unsupported GGUF metadata value type " + std::to_string(vtype));
    }
  }
};

std::string lower_str(std::string s) {
  for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

size_t align16(size_t n) {
  return (n + 15u) & ~size_t(15u);
}

struct WorkSlice {
  enum Kind { Q4K, Q4_1, Q8_0, DenseBF, VisionPatch } kind = DenseBF;
  uint64_t src_off = 0;
  uint64_t src_off2 = 0;
  uint32_t src_type = 0;
  size_t count = 0;  // blocks for quant, elements for DenseBF, rows for VisionPatch
  unsigned char* dst0 = nullptr;
  unsigned char* dst1 = nullptr;
  unsigned char* dst2 = nullptr;
  bool subtract_one = false;
  size_t blocks_per_row = 0;
  size_t rope_head_dim = 0;
  std::string name;
};

void convert_dense_to_bf(const unsigned char* raw, uint32_t src_type, size_t count, bool subtract_one,
                         BF* dst) {
  if (src_type == static_cast<uint32_t>(GgmlType::BF16)) {
    if (!subtract_one) {
      std::memcpy(dst, raw, count * sizeof(BF));
      return;
    }
    for (size_t i = 0; i < count; ++i) {
      BF v;
      std::memcpy(&v, raw + i * 2, 2);
      dst[i] = BF(float(v) - 1.f);
    }
  } else if (src_type == static_cast<uint32_t>(GgmlType::F32)) {
    for (size_t i = 0; i < count; ++i) {
      float v;
      std::memcpy(&v, raw + i * 4, 4);
      dst[i] = BF(subtract_one ? v - 1.f : v);
    }
  } else if (src_type == static_cast<uint32_t>(GgmlType::F16)) {
    for (size_t i = 0; i < count; ++i) {
      F16 v;
      std::memcpy(&v, raw + i * 2, 2);
      dst[i] = BF(subtract_one ? float(v) - 1.f : float(v));
    }
  } else {
    throw std::runtime_error("Unsupported dense GGUF dtype " + std::to_string(src_type));
  }
}

void validate_constant_norm(const GgufFile& file, const GgufTensor& t, float expected) {
  check(t.dims == std::vector<size_t>{Dim}, "Unexpected QK norm shape for " + t.name);
  check(t.type == static_cast<uint32_t>(GgmlType::F32) ||
            t.type == static_cast<uint32_t>(GgmlType::BF16) ||
            t.type == static_cast<uint32_t>(GgmlType::F16),
        "Unexpected QK norm dtype for " + t.name);
  std::vector<unsigned char> raw(t.bytes);
  file.read(raw.data(), raw.size(), t.abs_offset);
  for (size_t i = 0; i < Dim; ++i) {
    float v = 0.f;
    if (t.type == static_cast<uint32_t>(GgmlType::F32))
      std::memcpy(&v, raw.data() + i * 4, 4);
    else if (t.type == static_cast<uint32_t>(GgmlType::BF16)) {
      BF b;
      std::memcpy(&b, raw.data() + i * 2, 2);
      v = float(b);
    } else {
      F16 h;
      std::memcpy(&h, raw.data() + i * 2, 2);
      v = float(h);
    }
    check(std::abs(v - expected) < 1e-3f,
          "Unexpected non-constant value in " + t.name + " (expected " + std::to_string(expected) + ")");
  }
}

void validate_text_meta(const GgufFile& file) {
  check(file.str("general.architecture") == "muse-glimmer",
        "Expected muse-glimmer GGUF architecture");
  check(file.i64("muse-glimmer.block_count") == Layers &&
            file.i64("muse-glimmer.embedding_length") == Hidden &&
            file.i64("muse-glimmer.feed_forward_length") == FF &&
            file.i64("muse-glimmer.attention.head_count") == Heads &&
            file.i64("muse-glimmer.attention.head_count_kv") == 2 &&
            file.i64("muse-glimmer.attention.key_length") == Dim &&
            file.i64("muse-glimmer.attention.value_length") == Dim &&
            file.i64("muse-glimmer.attention.sliding_window") == Window &&
            file.i64("muse-glimmer.vocab_size") == Vocab,
        "Incompatible Muse Glimmer 1.5 30B GGUF dimensions");
  if (file.has("muse-glimmer.final_logit_softcapping"))
    check(std::abs(file.f64("muse-glimmer.final_logit_softcapping") - 20.0) < 1e-4,
          "Incompatible final logit softcapping in GGUF");
  if (file.has("muse-glimmer.logit_scale"))
    check(std::abs(file.f64("muse-glimmer.logit_scale") - 0.19611613513818404) < 1e-5,
          "Incompatible logit scale in GGUF");
  if (file.has("muse-glimmer.attention.sliding_window_pattern")) {
    const auto& swa = file.bool_array("muse-glimmer.attention.sliding_window_pattern");
    check(swa.size() == Layers, "Invalid sliding_window_pattern length in GGUF");
    for (int i = 0; i < Layers; ++i)
      check(swa[i] == (i % 4 != 3), "Incompatible sliding attention schedule in GGUF");
  }
}

void validate_vision_meta(const GgufFile& file) {
  check(file.str("general.architecture") == "clip", "Expected clip mmproj GGUF architecture");
  check(file.boolean("clip.has_vision_encoder"), "GGUF mmproj has no vision encoder");
  check(file.str("clip.vision.projector_type") == "muse-glimmer-1.5",
        "Expected muse-glimmer-1.5 vision projector GGUF");
  check(file.i64("clip.vision.projection_dim") == Hidden &&
            file.i64("clip.vision.patch_size") == vision::Pixel &&
            file.i64("clip.vision.embedding_length") == vision::Width &&
            file.i64("clip.vision.feed_forward_length") == vision::Inner &&
            file.i64("clip.vision.block_count") == vision::Depth &&
            file.i64("clip.vision.attention.head_count") == 16 &&
            file.i64("clip.vision.spatial_merge_size") == 2,
        "Incompatible Glimmer 1.5 vision GGUF configuration");
}

void validate_draft_meta(const GgufFile& file) {
  check(file.str("general.architecture") == "dflash", "Expected dflash GGUF architecture");
  check(file.i64("dflash.block_count") == 5 && file.i64("dflash.embedding_length") == Hidden &&
            file.i64("dflash.feed_forward_length") == FF &&
            file.i64("dflash.attention.head_count") == Heads &&
            file.i64("dflash.attention.head_count_kv") == 8 &&
            file.i64("dflash.attention.key_length") == Dim &&
            file.i64("dflash.attention.value_length") == Dim &&
            file.i64("dflash.attention.sliding_window") == Window &&
            file.i64("dflash.block_size") == BlockSize &&
            file.i64("dflash.conv_kernel_size") == 2 &&
            file.i64("dflash.conv_group_size") == 16 &&
            file.i64("dflash.selector_rank") == 256 &&
            file.i64("dflash.selector_top_k") == 16 &&
            !file.boolean("dflash.attention.causal"),
        "Incompatible DFlash-2 GGUF configuration");
  auto targets = file.int_array("dflash.target_layers");
  const std::vector<int64_t> gguf_layers{2, 14, 26, 38, 50};
  const std::vector<int64_t> zero_based{1, 13, 25, 37, 49};
  check(targets == gguf_layers || targets == zero_based,
        "Incompatible DFlash-2 target_layers in GGUF");
}

}  // namespace

GgufFile::GgufFile(const fs::path& path, bool load_large_arrays) : path_(path) {
  fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0)
    throw std::runtime_error("Cannot open GGUF file " + path.string() +
                             ". Run ./download.sh gguf or pass --model PATH.");
  struct stat st{};
  if (fstat(fd_, &st) || st.st_size < 24 || !S_ISREG(st.st_mode)) {
    close(fd_);
    fd_ = -1;
    throw std::runtime_error("Invalid GGUF file " + path.string());
  }
  size_ = size_t(st.st_size);
  revision_ = {st.st_dev, st.st_ino, size_, uint64_t(st.st_ctim.tv_sec), uint64_t(st.st_ctim.tv_nsec)};

  try {
    HeaderReader r(*this);
    uint32_t magic = r.read<uint32_t>();
    check(magic == GgufMagic, "Invalid GGUF magic in " + path.string());
    version_ = r.read<uint32_t>();
    check(version_ == 2 || version_ == 3, "Unsupported GGUF version " + std::to_string(version_));
    uint64_t n_tensors = r.read<uint64_t>();
    uint64_t n_kv = r.read<uint64_t>();
    check(n_tensors <= 16384 && n_kv <= 4096, "Unexpected GGUF header counts in " + path.string());

    kv_.reserve(size_t(n_kv));
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string key = r.read_string();
      uint32_t vtype = r.read<uint32_t>();
      GgufValue val;
      if (r.read_value(vtype, load_large_arrays, val)) kv_.emplace(std::move(key), std::move(val));
    }

    uint64_t alignment = 32;
    if (has("general.alignment")) {
      alignment = u64("general.alignment");
      check(alignment >= 1 && alignment <= 4096 && (alignment & (alignment - 1)) == 0,
            "Invalid GGUF alignment");
    }

    struct RawTensor {
      std::string name;
      std::vector<size_t> dims;
      uint32_t type;
      uint64_t rel_offset;
    };
    std::vector<RawTensor> raw;
    raw.reserve(size_t(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
      RawTensor t;
      t.name = r.read_string();
      uint32_t nd = r.read<uint32_t>();
      check(nd >= 1 && nd <= 4, "Invalid GGUF tensor rank for " + t.name);
      t.dims.resize(nd);
      for (uint32_t d = 0; d < nd; ++d) t.dims[d] = size_t(r.read<uint64_t>());
      t.type = r.read<uint32_t>();
      t.rel_offset = r.read<uint64_t>();
      raw.push_back(std::move(t));
    }

    data_offset_ = (r.offset() + alignment - 1) / alignment * alignment;
    check(data_offset_ <= size_, "GGUF header exceeds file size in " + path.string());

    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(raw.size());
    tensors_.reserve(raw.size());
    for (auto& rt : raw) {
      size_t bytes = ggml_type_bytes(rt.type, rt.dims);
      check(rt.rel_offset <= size_ - data_offset_ && bytes <= size_ - data_offset_ - rt.rel_offset,
            "GGUF tensor out of file bounds: " + rt.name);
      uint64_t abs_off = data_offset_ + rt.rel_offset;
      ranges.emplace_back(abs_off, abs_off + bytes);
      auto [it, inserted] = tensors_.emplace(
          rt.name, GgufTensor{rt.name, std::move(rt.dims), rt.type, abs_off, bytes});
      check(inserted, "Duplicate GGUF tensor name: " + it->first);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
      check(ranges[i - 1].second <= ranges[i].first, "Overlapping tensor ranges in " + path.string());
  } catch (...) {
    close(fd_);
    fd_ = -1;
    throw;
  }
}

GgufFile::~GgufFile() {
  if (fd_ >= 0) close(fd_);
}

void GgufFile::read(void* dst, size_t count, size_t offset) const {
  size_t done = 0;
  while (done < count) {
    auto n = pread(fd_, static_cast<unsigned char*>(dst) + done, count - done, off_t(offset + done));
    if (n < 0 && errno == EINTR) continue;
    check(n > 0, "Failed to read complete GGUF payload from " + path_.string());
    done += size_t(n);
  }
}

bool GgufFile::has(std::string_view key) const {
  return kv_.contains(std::string(key));
}

const std::string& GgufFile::str(std::string_view key) const {
  auto it = kv_.find(std::string(key));
  check(it != kv_.end(), "GGUF missing metadata key " + std::string(key));
  auto* p = std::get_if<std::string>(&it->second.data);
  check(p != nullptr, "GGUF metadata key is not a string: " + std::string(key));
  return *p;
}

int64_t GgufFile::i64(std::string_view key) const {
  auto it = kv_.find(std::string(key));
  check(it != kv_.end(), "GGUF missing metadata key " + std::string(key));
  if (auto* p = std::get_if<int64_t>(&it->second.data)) return *p;
  if (auto* p = std::get_if<uint64_t>(&it->second.data)) {
    check(*p <= uint64_t(std::numeric_limits<int64_t>::max()), "GGUF integer overflow");
    return int64_t(*p);
  }
  throw std::runtime_error("GGUF metadata key is not an integer: " + std::string(key));
}

uint64_t GgufFile::u64(std::string_view key) const {
  auto it = kv_.find(std::string(key));
  check(it != kv_.end(), "GGUF missing metadata key " + std::string(key));
  if (auto* p = std::get_if<uint64_t>(&it->second.data)) return *p;
  if (auto* p = std::get_if<int64_t>(&it->second.data)) {
    check(*p >= 0, "Negative GGUF integer for " + std::string(key));
    return uint64_t(*p);
  }
  throw std::runtime_error("GGUF metadata key is not an integer: " + std::string(key));
}

double GgufFile::f64(std::string_view key) const {
  auto it = kv_.find(std::string(key));
  check(it != kv_.end(), "GGUF missing metadata key " + std::string(key));
  if (auto* p = std::get_if<double>(&it->second.data)) return *p;
  if (auto* p = std::get_if<int64_t>(&it->second.data)) return double(*p);
  if (auto* p = std::get_if<uint64_t>(&it->second.data)) return double(*p);
  throw std::runtime_error("GGUF metadata key is not a number: " + std::string(key));
}

bool GgufFile::boolean(std::string_view key) const {
  auto it = kv_.find(std::string(key));
  check(it != kv_.end(), "GGUF missing metadata key " + std::string(key));
  auto* p = std::get_if<bool>(&it->second.data);
  check(p != nullptr, "GGUF metadata key is not a boolean: " + std::string(key));
  return *p;
}

const std::vector<std::string>& GgufFile::str_array(std::string_view key) const {
  auto it = kv_.find(std::string(key));
  check(it != kv_.end(), "GGUF missing metadata key " + std::string(key));
  auto* p = std::get_if<std::vector<std::string>>(&it->second.data);
  check(p != nullptr, "GGUF metadata key is not a string array: " + std::string(key));
  return *p;
}

std::vector<int64_t> GgufFile::int_array(std::string_view key) const {
  auto it = kv_.find(std::string(key));
  check(it != kv_.end(), "GGUF missing metadata key " + std::string(key));
  if (auto* p = std::get_if<std::vector<int64_t>>(&it->second.data)) return *p;
  if (auto* p = std::get_if<std::vector<uint64_t>>(&it->second.data)) {
    std::vector<int64_t> out;
    out.reserve(p->size());
    for (uint64_t v : *p) out.push_back(int64_t(v));
    return out;
  }
  throw std::runtime_error("GGUF metadata key is not an integer array: " + std::string(key));
}

const std::vector<bool>& GgufFile::bool_array(std::string_view key) const {
  auto it = kv_.find(std::string(key));
  check(it != kv_.end(), "GGUF missing metadata key " + std::string(key));
  auto* p = std::get_if<std::vector<bool>>(&it->second.data);
  check(p != nullptr, "GGUF metadata key is not a boolean array: " + std::string(key));
  return *p;
}

const GgufTensor& GgufFile::tensor(const std::string& name) const {
  auto it = tensors_.find(name);
  check(it != tensors_.end(), "GGUF file " + path_.string() + " is missing tensor " + name);
  return it->second;
}

void unpack_q4k_block(const unsigned char* src144, unsigned char* dst_codes128, F16& dst_scale,
                      F16& dst_offset, std::string_view tensor_name) {
  F16 d, dmin;
  std::memcpy(&d, src144, 2);
  std::memcpy(&dmin, src144 + 2, 2);
  const unsigned char* sc_raw = src144 + 4;
  const unsigned char* qs = src144 + 16;

  const uint8_t sc0 = sc_raw[0] & 63u;
  const uint8_t m0 = sc_raw[4] & 63u;
  bool uniform = true;
  for (int j = 1; j < 4; ++j) {
    if ((sc_raw[j] & 63u) != sc0 || (sc_raw[j + 4] & 63u) != m0) uniform = false;
  }
  for (int j = 4; j < 8; ++j) {
    uint8_t sc = (sc_raw[j + 4] & 0x0fu) | ((sc_raw[j - 4] >> 6) << 4);
    uint8_t m = (sc_raw[j + 4] >> 4) | ((sc_raw[j] >> 6) << 4);
    if (sc != sc0 || m != m0) uniform = false;
  }
  if (!uniform) {
    throw std::runtime_error(
        "GGUF Q4_K tensor '" + std::string(tensor_name) +
        "' has non-uniform 32-element sub-block scales. Use the Meta INT4 QAT uniform Q4_K GGUF (" +
        std::string(GgufMainFile) + ").");
  }

  const float scale_f = float(F16(float(d) * float(sc0)));
  dst_scale = F16(scale_f);
  dst_offset = scale_f != 0.f ? F16(-float(dmin) * float(m0) / scale_f) : F16(0.f);

  for (int chunk = 0; chunk < 4; ++chunk) {
    const unsigned char* s = qs + chunk * 32;
    unsigned char* o = dst_codes128 + chunk * 32;
    for (int k = 0; k < 16; ++k) {
      unsigned char b0 = s[2 * k], b1 = s[2 * k + 1];
      o[k] = static_cast<unsigned char>((b0 & 0x0fu) | ((b1 & 0x0fu) << 4));
      o[k + 16] = static_cast<unsigned char>((b0 >> 4) | (b1 & 0xf0u));
    }
  }
}

void unpack_q4_1_block(const unsigned char* src20, unsigned char* dst_codes16, F16& dst_scale,
                       F16& dst_min) {
  std::memcpy(&dst_scale, src20, 2);
  std::memcpy(&dst_min, src20 + 2, 2);
  const unsigned char* qs = src20 + 4;
  for (int k = 0; k < 8; ++k) {
    unsigned char b0 = qs[2 * k], b1 = qs[2 * k + 1];
    dst_codes16[k] = static_cast<unsigned char>((b0 & 0x0fu) | ((b1 & 0x0fu) << 4));
    dst_codes16[k + 8] = static_cast<unsigned char>((b0 >> 4) | (b1 & 0xf0u));
  }
}

void unpack_q8_0_block(const unsigned char* src34, signed char* dst_i8_32, F16& dst_scale) {
  std::memcpy(&dst_scale, src34, 2);
  std::memcpy(dst_i8_32, src34 + 2, 32);
}

bool is_gguf_file(const fs::path& path) {
  return lower_str(path.extension().string()) == ".gguf";
}

bool is_gguf_target(const fs::path& root) {
  if (root.empty()) return false;
  if (is_gguf_file(root)) return true;
  std::error_code ec;
  if (!fs::is_directory(root, ec)) return false;
  if (fs::exists(root / "model.safetensors.index.json", ec) ||
      fs::exists(root / "model.safetensors", ec))
    return false;
  for (const auto& entry : fs::directory_iterator(root, ec)) {
    if (entry.is_regular_file(ec) && is_gguf_file(entry.path())) return true;
  }
  return false;
}

fs::path resolve_gguf_path(const fs::path& root, WeightSet set, bool required) {
  if (is_gguf_file(root)) {
    if (!required && !fs::is_regular_file(root)) return {};
    return root;
  }
  std::error_code ec;
  if (!fs::is_directory(root, ec)) {
    if (!required) return {};
    throw std::runtime_error("Cannot find GGUF path " + root.string() +
                             ". Run ./download.sh gguf or pass --model PATH.");
  }

  const char* preferred = set == WeightSet::Text     ? GgufMainFile
                          : set == WeightSet::Vision ? GgufVisionFile
                                                     : GgufDraftFile;
  if (fs::is_regular_file(root / preferred, ec)) return root / preferred;

  std::vector<fs::path> all, qat;
  for (const auto& entry : fs::directory_iterator(root, ec)) {
    if (!entry.is_regular_file(ec) || !is_gguf_file(entry.path())) continue;
    auto name = lower_str(entry.path().filename().string());
    bool is_mmproj = name.starts_with("mmproj");
    bool is_dflash = name.starts_with("dflash");
    bool match = set == WeightSet::Vision  ? is_mmproj
                 : set == WeightSet::Draft ? is_dflash
                                           : (!is_mmproj && !is_dflash);
    if (!match) continue;
    all.push_back(entry.path());
    if (name.find("int4") != std::string::npos) qat.push_back(entry.path());
  }
  if (qat.size() == 1) return qat[0];
  if (all.size() == 1) return all[0];
  if (!required) return {};
  if (all.empty()) {
    std::string kind = set == WeightSet::Text ? "text" : set == WeightSet::Vision ? "vision mmproj" : "dflash";
    throw std::runtime_error("No " + kind + " GGUF file found in " + root.string() +
                             ". Run ./download.sh gguf or specify the .gguf file directly.");
  }
  throw std::runtime_error("Multiple matching GGUF files in " + root.string() +
                           ". Specify the exact .gguf path (expected " + std::string(preferred) + ").");
}

bool has_draft_checkpoint(const fs::path& draft_root) {
  if (draft_root.empty()) return false;
  std::error_code ec;
  if (is_gguf_file(draft_root)) return fs::is_regular_file(draft_root, ec);
  if (fs::is_regular_file(draft_root / "model.safetensors", ec)) return true;
  if (fs::is_directory(draft_root, ec)) return !resolve_gguf_path(draft_root, WeightSet::Draft, false).empty();
  return false;
}

bool has_vision_checkpoint(const fs::path& vision_root) {
  if (vision_root.empty()) return false;
  std::error_code ec;
  if (is_gguf_file(vision_root)) return fs::is_regular_file(vision_root, ec);
  if (fs::is_regular_file(vision_root / "model-00004-of-00004.safetensors", ec)) return true;
  if (fs::is_directory(vision_root, ec))
    return !resolve_gguf_path(vision_root, WeightSet::Vision, false).empty();
  return false;
}

void Weights::load_gguf(const fs::path& root, WeightSet set, bool inspect_only) {
  gguf_ = true;
  const fs::path file_path = resolve_gguf_path(root, set, true);
  GgufFile file(file_path, /*load_large_arrays=*/false);
  revisions_.push_back(file.revision());

  if (set == WeightSet::Text)
    validate_text_meta(file);
  else if (set == WeightSet::Vision)
    validate_vision_meta(file);
  else
    validate_draft_meta(file);

  struct PendingReg {
    std::string glimmer_name;
    std::string dtype;
    std::vector<size_t> shape;
    size_t offset = 0;
  };
  struct PendingCopy {
    WorkSlice::Kind kind = WorkSlice::DenseBF;
    uint64_t src_off = 0, src_off2 = 0;
    uint32_t src_type = 0;
    size_t total = 0;
    size_t dst_off0 = 0, dst_off1 = 0, dst_off2 = 0;
    bool subtract_one = false;
    size_t blocks_per_row = 0;
    size_t rope_head_dim = 0;
    std::string name;
  };

  std::vector<PendingReg> regs;
  std::vector<PendingCopy> copies;
  std::unordered_set<std::string> consumed;
  size_t cursor = 0;

  auto alloc = [&](const std::string& glimmer_name, std::string dtype, std::vector<size_t> shape,
                   size_t elem_bytes) -> size_t {
    size_t elems = 1;
    for (size_t d : shape) elems *= d;
    size_t off = cursor;
    regs.push_back({glimmer_name, std::move(dtype), std::move(shape), off});
    cursor = align16(cursor + elems * elem_bytes);
    return off;
  };

  auto consume = [&](const std::string& gg_name) -> const GgufTensor& {
    const auto& t = file.tensor(gg_name);
    consumed.insert(gg_name);
    return t;
  };

  auto add_q4k = [&](const std::string& gg_name, const std::string& glimmer_prefix, size_t rows,
                     size_t width, size_t rope_head_dim = 0) {
    const auto& t = consume(gg_name);
    check(t.type == static_cast<uint32_t>(GgmlType::Q4_K),
          "Expected Q4_K for " + gg_name + " (use Meta INT4 QAT GGUF)");
    check(t.dims == std::vector<size_t>{width, rows}, "Unexpected shape for GGUF tensor " + gg_name);
    check(rope_head_dim == 0 || (rope_head_dim % 2 == 0 && rows % rope_head_dim == 0),
          "Invalid RoPE head_dim for GGUF tensor " + gg_name);
    size_t off_codes = alloc(glimmer_prefix + ".weight_packed", "U8", {rows, width / 2}, 1);
    size_t off_scale = alloc(glimmer_prefix + ".weight_scale", "F16", {rows, width / 256}, 2);
    size_t off_offset = alloc(glimmer_prefix + ".weight_offset", "F16", {rows, width / 256}, 2);
    copies.push_back({WorkSlice::Q4K, t.abs_offset, 0, t.type, rows * (width / 256), off_codes,
                      off_scale, off_offset, false, width / 256, rope_head_dim, gg_name});
  };

  auto add_q4_1 = [&](const std::string& gg_name, const std::string& glimmer_prefix, size_t rows,
                      size_t width, size_t rope_head_dim = 0) {
    const auto& t = consume(gg_name);
    check(t.type == static_cast<uint32_t>(GgmlType::Q4_1),
          "Expected Q4_1 for " + gg_name + " (use mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)");
    check(t.dims == std::vector<size_t>{width, rows}, "Unexpected shape for GGUF tensor " + gg_name);
    check(rope_head_dim == 0 || (rope_head_dim % 2 == 0 && rows % rope_head_dim == 0),
          "Invalid RoPE head_dim for GGUF tensor " + gg_name);
    size_t off_codes = alloc(glimmer_prefix + ".weight_packed", "U8", {rows, width / 2}, 1);
    size_t off_scale = alloc(glimmer_prefix + ".weight_scale", "F16", {rows, width / 32}, 2);
    size_t off_min = alloc(glimmer_prefix + ".weight_min", "F16", {rows, width / 32}, 2);
    copies.push_back({WorkSlice::Q4_1, t.abs_offset, 0, t.type, rows * (width / 32), off_codes,
                      off_scale, off_min, false, width / 32, rope_head_dim, gg_name});
  };

  auto add_q8_0 = [&](const std::string& gg_name, const std::string& glimmer_prefix, size_t rows,
                      size_t width) {
    const auto& t = consume(gg_name);
    check(t.type == static_cast<uint32_t>(GgmlType::Q8_0),
          "Expected Q8_0 for " + gg_name + " (use mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)");
    check(t.dims == std::vector<size_t>{width, rows}, "Unexpected shape for GGUF tensor " + gg_name);
    size_t off_i8 = alloc(glimmer_prefix + ".weight", "I8", {rows, width}, 1);
    size_t off_scale = alloc(glimmer_prefix + ".weight_scale", "F16", {rows, width / 32}, 2);
    copies.push_back({WorkSlice::Q8_0, t.abs_offset, 0, t.type, rows * (width / 32), off_i8, off_scale,
                      0, false, width / 32, 0, gg_name});
  };

  auto add_bf = [&](const std::string& gg_name, const std::string& glimmer_name,
                    std::vector<size_t> expected_gg_dims, std::vector<size_t> glimmer_shape,
                    bool subtract_one = false, size_t rope_head_dim = 0) {
    const auto& t = consume(gg_name);
    check(t.type == static_cast<uint32_t>(GgmlType::BF16) ||
              t.type == static_cast<uint32_t>(GgmlType::F32) ||
              t.type == static_cast<uint32_t>(GgmlType::F16),
          "Expected BF16/F32/F16 for " + gg_name);
    check(t.dims == expected_gg_dims, "Unexpected shape for GGUF tensor " + gg_name);
    size_t elems = 1;
    for (size_t d : glimmer_shape) elems *= d;
    size_t rows = glimmer_shape.empty() ? 1 : glimmer_shape[0];
    size_t row_elems = elems / rows;
    check(rope_head_dim == 0 || (rope_head_dim % 2 == 0 && rows % rope_head_dim == 0),
          "Invalid RoPE head_dim for GGUF tensor " + gg_name);
    size_t off = alloc(glimmer_name, "BF16", std::move(glimmer_shape), 2);
    copies.push_back({WorkSlice::DenseBF, t.abs_offset, 0, t.type, elems, off, 0, 0, subtract_one,
                      row_elems, rope_head_dim, gg_name});
  };

  if (set == WeightSet::Text) {
    std::string prefix = "model.language_model.";
    add_q4k("token_embd.weight", prefix + "embed_tokens", Vocab, Hidden);
    add_q4k("output.weight", "lm_head", Vocab, Hidden);
    add_bf("output_norm.weight", prefix + "norm.weight", {Hidden}, {Hidden}, /*subtract_one=*/false);
    for (int i = 0; i < Layers; ++i) {
      auto gp = "blk." + std::to_string(i) + ".";
      auto lp = prefix + "layers." + std::to_string(i) + ".";
      add_bf(gp + "attn_norm.weight", lp + "input_layernorm.weight", {Hidden}, {Hidden}, true);
      add_bf(gp + "post_attention_norm.weight", lp + "post_attention_layernorm.weight", {Hidden},
             {Hidden}, true);
      add_bf(gp + "ffn_norm.weight", lp + "pre_feedforward_layernorm.weight", {Hidden}, {Hidden}, true);
      add_bf(gp + "post_ffw_norm.weight", lp + "post_feedforward_layernorm.weight", {Hidden}, {Hidden},
             true);
      add_q4k(gp + "attn_q.weight", lp + "self_attn.q_proj", Q, Hidden, Dim);
      add_q4k(gp + "attn_k.weight", lp + "self_attn.k_proj", KV, Hidden, Dim);
      add_q4k(gp + "attn_v.weight", lp + "self_attn.v_proj", KV, Hidden);
      add_q4k(gp + "attn_gate.weight", lp + "self_attn.gate_proj", Q, Hidden);
      add_q4k(gp + "attn_output.weight", lp + "self_attn.o_proj", Hidden, Q);
      add_q4k(gp + "ffn_up.weight", lp + "mlp.up_proj", FF, Hidden);
      add_q4k(gp + "ffn_gate.weight", lp + "mlp.gate_proj", FF, Hidden);
      add_q4k(gp + "ffn_down.weight", lp + "mlp.down_proj", Hidden, FF);
      // Verify synthesized constant QK-norm vectors match Glimmer's fused Q scale (3.87) and unit K.
      validate_constant_norm(file, consume(gp + "attn_q_norm.weight"), 3.87f);
      validate_constant_norm(file, consume(gp + "attn_k_norm.weight"), 1.0f);
    }
  } else if (set == WeightSet::Vision) {
    using namespace vision;
    std::string vp = "model.vision_tower.";
    const auto& p0 = consume("v.patch_embd.weight");
    const auto& p1 = consume("v.patch_embd.weight.1");
    check(p0.dims == std::vector<size_t>{Pixel, Pixel, 3, Width} && p1.dims == p0.dims,
          "Unexpected vision patch embedding shape in GGUF");
    check(p0.type == p1.type && (p0.type == static_cast<uint32_t>(GgmlType::F32) ||
                                 p0.type == static_cast<uint32_t>(GgmlType::BF16) ||
                                 p0.type == static_cast<uint32_t>(GgmlType::F16)),
          "Unexpected vision patch embedding dtype in GGUF");
    size_t off_patch = alloc(vp + "patch_embedder.patch_embedding.weight", "BF16", {Width, PatchWidth}, 2);
    copies.push_back({WorkSlice::VisionPatch, p0.abs_offset, p1.abs_offset, p0.type, Width, off_patch,
                      0, 0, false, 0, 0, "v.patch_embd.weight"});

    add_bf("v.position_embd.weight", vp + "patch_embedder.position_embedding_table.weight", {Width, 1024},
           {1024, Width});
    add_bf("v.pre_ln.weight", vp + "ln_pre.weight", {Width}, {Width});
    add_bf("v.pre_ln.bias", vp + "ln_pre.bias", {Width}, {Width});
    add_bf("v.post_ln.weight", vp + "ln_post.weight", {Width}, {Width});
    add_bf("v.post_ln.bias", vp + "ln_post.bias", {Width}, {Width});
    for (int i = 0; i < Depth; ++i) {
      auto gp = "v.blk." + std::to_string(i) + ".";
      auto lp = vp + "layers." + std::to_string(i) + ".";
      add_bf(gp + "ln1.weight", lp + "norm1.weight", {Width}, {Width});
      add_bf(gp + "ln1.bias", lp + "norm1.bias", {Width}, {Width});
      add_bf(gp + "ln2.weight", lp + "norm2.weight", {Width}, {Width});
      add_bf(gp + "ln2.bias", lp + "norm2.bias", {Width}, {Width});
      add_q4_1(gp + "attn_q.weight", lp + "attn.q_proj", Width, Width, HeadDim);
      add_bf(gp + "attn_q.bias", lp + "attn.q_proj.bias", {Width}, {Width}, false, HeadDim);
      add_q4_1(gp + "attn_k.weight", lp + "attn.k_proj", Width, Width, HeadDim);
      add_bf(gp + "attn_k.bias", lp + "attn.k_proj.bias", {Width}, {Width}, false, HeadDim);
      add_q8_0(gp + "attn_v.weight", lp + "attn.v_proj", Width, Width);
      add_bf(gp + "attn_v.bias", lp + "attn.v_proj.bias", {Width}, {Width});
      add_q4_1(gp + "attn_out.weight", lp + "attn.proj", Width, Width);
      add_bf(gp + "attn_out.bias", lp + "attn.proj.bias", {Width}, {Width});
      add_q4_1(gp + "ffn_up.weight", lp + "mlp.fc1", Inner, Width);
      add_bf(gp + "ffn_up.bias", lp + "mlp.fc1.bias", {Inner}, {Inner});
      add_q8_0(gp + "ffn_down.weight", lp + "mlp.fc2", Width, Inner);
      add_bf(gp + "ffn_down.bias", lp + "mlp.fc2.bias", {Width}, {Width});
    }
    add_bf("mm.0.weight", "model.vision_adapter.fc1.weight", {6144, 4096}, {4096, 6144});
    add_bf("mm.1.weight", "model.vision_adapter.fc2.weight", {4096, 4096}, {4096, 4096});
    add_bf("mm.2.weight", "model.vision_projection.weight", {4096, Hidden}, {Hidden, 4096});
  } else {
    constexpr int DraftDepth = 5, DraftKV = 1024, DraftRank = 256, DraftCoeff = 4 * (Hidden / 16);
    add_q4k("fc.weight", "fc", Hidden, Hidden * FeatureCount);
    add_bf("enc.output_norm.weight", "hidden_norm.weight", {Hidden}, {Hidden});
    add_bf("output_norm.weight", "norm.weight", {Hidden}, {Hidden});
    add_bf("selector_hidden.weight", "candidate_selector.hidden_projection.weight", {Hidden, DraftRank},
           {DraftRank, Hidden});
    add_bf("selector_predecessor.weight", "candidate_selector.predecessor_codebook", {DraftRank, Vocab},
           {Vocab, DraftRank});
    add_bf("selector_successor.weight", "candidate_selector.successor_codebook", {DraftRank, Vocab},
           {Vocab, DraftRank});
    for (int i = 0; i < DraftDepth; ++i) {
      auto gp = "blk." + std::to_string(i) + ".";
      auto lp = "layers." + std::to_string(i) + ".";
      add_bf(gp + "attn_norm.weight", lp + "input_layernorm.weight", {Hidden}, {Hidden});
      add_bf(gp + "ffn_norm.weight", lp + "post_attention_layernorm.weight", {Hidden}, {Hidden});
      add_bf(gp + "attn_q_norm.weight", lp + "self_attn.q_norm.weight", {Dim}, {Dim});
      add_bf(gp + "attn_k_norm.weight", lp + "self_attn.k_norm.weight", {Dim}, {Dim});
      add_q4k(gp + "attn_q.weight", lp + "self_attn.q_proj", Q, Hidden);
      add_q4k(gp + "attn_k.weight", lp + "self_attn.k_proj", DraftKV, Hidden);
      add_q4k(gp + "attn_v.weight", lp + "self_attn.v_proj", DraftKV, Hidden);
      add_q4k(gp + "attn_output.weight", lp + "self_attn.o_proj", Hidden, Q);
      add_q4k(gp + "ffn_gate.weight", lp + "mlp.gate_proj", FF, Hidden);
      add_q4k(gp + "ffn_up.weight", lp + "mlp.up_proj", FF, Hidden);
      add_q4k(gp + "ffn_down.weight", lp + "mlp.down_proj", Hidden, FF);
      add_bf(gp + "attn_conv_base", lp + "attention_conv.base_kernel", {Hidden, 2, 2}, {2, 2, Hidden});
      add_bf(gp + "attn_conv_proj.weight", lp + "attention_conv.kernel_projection.weight",
             {Hidden, DraftCoeff}, {DraftCoeff, Hidden});
      add_bf(gp + "ffn_conv_base", lp + "mlp_conv.base_kernel", {Hidden, 2, 2}, {2, 2, Hidden});
      add_bf(gp + "ffn_conv_proj.weight", lp + "mlp_conv.kernel_projection.weight",
             {Hidden, DraftCoeff}, {DraftCoeff, Hidden});
    }
  }

  for (const auto& [name, _] : file.tensors())
    check(consumed.contains(name), "Unrecognized GGUF tensor " + name + " in " + file_path.string());

  const size_t expected_bytes = set == WeightSet::Vision  ? 1655198720ull
                                : set == WeightSet::Draft ? 1750399488ull
                                                          : 14364686336ull;
  check(cursor == expected_bytes, "Unexpected converted GGUF byte size");

  auto& buf = shards_.emplace_back(inspect_only ? 0 : cursor);
  unsigned char* gpu_base = inspect_only ? nullptr : buf.get();
  tensors_.reserve(regs.size());
  for (auto& reg : regs) {
    tensors_.emplace(
        std::move(reg.glimmer_name),
        Tensor{inspect_only ? nullptr : gpu_base + reg.offset, std::move(reg.dtype), std::move(reg.shape)});
  }
  if (inspect_only) return;

  // Split every tensor into <= 2 MiB chunks so all worker threads and CUDA
  // streams stay balanced across large matrices like embeddings and lm_head.
  std::vector<WorkSlice> slices;
  slices.reserve(copies.size() * 4);
  for (const auto& c : copies) {
    if (c.kind == WorkSlice::Q4K) {
      constexpr size_t MaxBlocks = 8192;  // 8192*144 = 1.18 MB read, 8192*132 = 1.08 MB pinned
      size_t step = MaxBlocks;
      if (c.rope_head_dim > 0) {
        size_t head_blocks = c.rope_head_dim * c.blocks_per_row;
        check(head_blocks <= MaxBlocks, "RoPE head exceeds Q4_K transfer chunk");
        step = (MaxBlocks / head_blocks) * head_blocks;
      }
      for (size_t done = 0; done < c.total; done += step) {
        size_t n = std::min(step, c.total - done);
        slices.push_back({WorkSlice::Q4K, c.src_off + done * 144, 0, c.src_type, n,
                          gpu_base + c.dst_off0 + done * 128, gpu_base + c.dst_off1 + done * 2,
                          gpu_base + c.dst_off2 + done * 2, false, c.blocks_per_row, c.rope_head_dim,
                          c.name});
      }
    } else if (c.kind == WorkSlice::Q4_1) {
      constexpr size_t MaxBlocks = 65536;  // 65536*20 = 1.31 MB read & pinned
      size_t step = MaxBlocks;
      if (c.rope_head_dim > 0) {
        size_t head_blocks = c.rope_head_dim * c.blocks_per_row;
        check(head_blocks <= MaxBlocks, "RoPE head exceeds Q4_1 transfer chunk");
        step = (MaxBlocks / head_blocks) * head_blocks;
      }
      for (size_t done = 0; done < c.total; done += step) {
        size_t n = std::min(step, c.total - done);
        slices.push_back({WorkSlice::Q4_1, c.src_off + done * 20, 0, c.src_type, n,
                          gpu_base + c.dst_off0 + done * 16, gpu_base + c.dst_off1 + done * 2,
                          gpu_base + c.dst_off2 + done * 2, false, c.blocks_per_row, c.rope_head_dim,
                          c.name});
      }
    } else if (c.kind == WorkSlice::Q8_0) {
      constexpr size_t MaxBlocks = 32768;  // 32768*34 = 1.11 MB read & pinned
      for (size_t done = 0; done < c.total; done += MaxBlocks) {
        size_t n = std::min(MaxBlocks, c.total - done);
        slices.push_back({WorkSlice::Q8_0, c.src_off + done * 34, 0, c.src_type, n,
                          gpu_base + c.dst_off0 + done * 32, gpu_base + c.dst_off1 + done * 2,
                          nullptr, false, c.blocks_per_row, 0, c.name});
      }
    } else if (c.kind == WorkSlice::DenseBF) {
      const size_t src_elem = c.src_type == static_cast<uint32_t>(GgmlType::F32) ? 4 : 2;
      const size_t max_elems = (transfer::Chunk / src_elem);
      size_t step = max_elems;
      if (c.rope_head_dim > 0) {
        size_t head_elems = c.rope_head_dim * c.blocks_per_row;
        check(head_elems <= max_elems, "RoPE head exceeds dense transfer chunk");
        step = (max_elems / head_elems) * head_elems;
      }
      for (size_t done = 0; done < c.total; done += step) {
        size_t n = std::min(step, c.total - done);
        slices.push_back({WorkSlice::DenseBF, c.src_off + done * src_elem, 0, c.src_type, n,
                          gpu_base + c.dst_off0 + done * 2, nullptr, nullptr, c.subtract_one,
                          c.blocks_per_row, c.rope_head_dim, c.name});
      }
    } else if (c.kind == WorkSlice::VisionPatch) {
      constexpr size_t HalfRow = vision::PatchWidth / 2;  // 588
      const size_t src_elem = c.src_type == static_cast<uint32_t>(GgmlType::F32) ? 4 : 2;
      constexpr size_t MaxRows = 384;  // 384 * 1176 * 2 = 903 KB pinned
      for (size_t done = 0; done < c.total; done += MaxRows) {
        size_t n = std::min(MaxRows, c.total - done);
        slices.push_back({WorkSlice::VisionPatch, c.src_off + done * HalfRow * src_elem,
                          c.src_off2 + done * HalfRow * src_elem, c.src_type, n,
                          gpu_base + c.dst_off0 + done * vision::PatchWidth * 2, nullptr, nullptr,
                          false, 0, 0, c.name});
      }
    }
  }

  transfer::parallel([&](size_t worker, unsigned char* block, Stream& stream) {
    std::vector<unsigned char> raw(transfer::Chunk);
    for (size_t i = worker; i < slices.size(); i += transfer::Workers) {
      const auto& s = slices[i];
      if (s.kind == WorkSlice::Q4K) {
        file.read(raw.data(), s.count * 144, s.src_off);
        unsigned char* codes = block;
        auto* scales = reinterpret_cast<F16*>(block + s.count * 128);
        auto* offsets = scales + s.count;
        if (s.rope_head_dim == 0) {
          for (size_t b = 0; b < s.count; ++b)
            unpack_q4k_block(raw.data() + b * 144, codes + b * 128, scales[b], offsets[b], s.name);
        } else {
          const size_t bpr = s.blocks_per_row;
          const size_t rows = s.count / bpr;
          for (size_t g = 0; g < rows; ++g) {
            const size_t dst_r = rope_unpermute_row(g, s.rope_head_dim);
            for (size_t cb = 0; cb < bpr; ++cb) {
              const size_t src_b = g * bpr + cb;
              const size_t dst_b = dst_r * bpr + cb;
              unpack_q4k_block(raw.data() + src_b * 144, codes + dst_b * 128, scales[dst_b],
                               offsets[dst_b], s.name);
            }
          }
        }
        GPU(cudaMemcpyAsync(s.dst0, codes, s.count * 128, cudaMemcpyHostToDevice, stream));
        GPU(cudaMemcpyAsync(s.dst1, scales, s.count * 2, cudaMemcpyHostToDevice, stream));
        GPU(cudaMemcpyAsync(s.dst2, offsets, s.count * 2, cudaMemcpyHostToDevice, stream));
      } else if (s.kind == WorkSlice::Q4_1) {
        file.read(raw.data(), s.count * 20, s.src_off);
        unsigned char* codes = block;
        auto* scales = reinterpret_cast<F16*>(block + s.count * 16);
        auto* mins = scales + s.count;
        if (s.rope_head_dim == 0) {
          for (size_t b = 0; b < s.count; ++b)
            unpack_q4_1_block(raw.data() + b * 20, codes + b * 16, scales[b], mins[b]);
        } else {
          const size_t bpr = s.blocks_per_row;
          const size_t rows = s.count / bpr;
          for (size_t g = 0; g < rows; ++g) {
            const size_t dst_r = rope_unpermute_row(g, s.rope_head_dim);
            for (size_t cb = 0; cb < bpr; ++cb) {
              const size_t src_b = g * bpr + cb;
              const size_t dst_b = dst_r * bpr + cb;
              unpack_q4_1_block(raw.data() + src_b * 20, codes + dst_b * 16, scales[dst_b],
                                mins[dst_b]);
            }
          }
        }
        GPU(cudaMemcpyAsync(s.dst0, codes, s.count * 16, cudaMemcpyHostToDevice, stream));
        GPU(cudaMemcpyAsync(s.dst1, scales, s.count * 2, cudaMemcpyHostToDevice, stream));
        GPU(cudaMemcpyAsync(s.dst2, mins, s.count * 2, cudaMemcpyHostToDevice, stream));
      } else if (s.kind == WorkSlice::Q8_0) {
        file.read(raw.data(), s.count * 34, s.src_off);
        auto* i8 = reinterpret_cast<signed char*>(block);
        auto* scales = reinterpret_cast<F16*>(block + s.count * 32);
        for (size_t b = 0; b < s.count; ++b)
          unpack_q8_0_block(raw.data() + b * 34, i8 + b * 32, scales[b]);
        GPU(cudaMemcpyAsync(s.dst0, i8, s.count * 32, cudaMemcpyHostToDevice, stream));
        GPU(cudaMemcpyAsync(s.dst1, scales, s.count * 2, cudaMemcpyHostToDevice, stream));
      } else if (s.kind == WorkSlice::DenseBF) {
        if (s.rope_head_dim > 0) {
          const size_t src_elem = s.src_type == static_cast<uint32_t>(GgmlType::F32) ? 4 : 2;
          file.read(raw.data(), s.count * src_elem, s.src_off);
          const size_t row_elems = s.blocks_per_row;
          const size_t rows = s.count / row_elems;
          auto* dst = reinterpret_cast<BF*>(block);
          for (size_t g = 0; g < rows; ++g) {
            const size_t dst_r = rope_unpermute_row(g, s.rope_head_dim);
            convert_dense_to_bf(raw.data() + g * row_elems * src_elem, s.src_type, row_elems,
                                s.subtract_one, dst + dst_r * row_elems);
          }
        } else if (s.src_type == static_cast<uint32_t>(GgmlType::BF16) && !s.subtract_one) {
          file.read(block, s.count * 2, s.src_off);
        } else {
          const size_t src_elem = s.src_type == static_cast<uint32_t>(GgmlType::F32) ? 4 : 2;
          file.read(raw.data(), s.count * src_elem, s.src_off);
          convert_dense_to_bf(raw.data(), s.src_type, s.count, s.subtract_one,
                              reinterpret_cast<BF*>(block));
        }
        GPU(cudaMemcpyAsync(s.dst0, block, s.count * 2, cudaMemcpyHostToDevice, stream));
      } else if (s.kind == WorkSlice::VisionPatch) {
        constexpr size_t HalfRow = vision::PatchWidth / 2;  // 588
        const size_t src_elem = s.src_type == static_cast<uint32_t>(GgmlType::F32) ? 4 : 2;
        const size_t half_bytes = s.count * HalfRow * src_elem;
        file.read(raw.data(), half_bytes, s.src_off);
        file.read(raw.data() + half_bytes, half_bytes, s.src_off2);
        auto* dst = reinterpret_cast<BF*>(block);
        for (size_t r = 0; r < s.count; ++r) {
          convert_dense_to_bf(raw.data() + r * HalfRow * src_elem, s.src_type, HalfRow, false,
                              dst + r * vision::PatchWidth);
          convert_dense_to_bf(raw.data() + half_bytes + r * HalfRow * src_elem, s.src_type, HalfRow,
                              false, dst + r * vision::PatchWidth + HalfRow);
        }
        GPU(cudaMemcpyAsync(s.dst0, block, s.count * vision::PatchWidth * 2, cudaMemcpyHostToDevice,
                            stream));
      }
      stream.sync();
    }
  });
}

}  // namespace glimmer
