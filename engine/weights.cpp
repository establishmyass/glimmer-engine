#include "weights.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>

#include "gguf.h"
#include "json.h"
#include "transfer.h"

namespace glimmer {
namespace {
struct File {
  int fd;
  size_t size;
  std::array<uint64_t, 5> revision;
  explicit File(const fs::path& path) : fd(open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
    if (fd < 0)
      throw std::runtime_error("Cannot open " + path.string() +
                               ". Run ./download.sh int4 or pass --model DIR.");
    struct stat st{};
    if (fstat(fd, &st) || st.st_size < 8 || !S_ISREG(st.st_mode)) {
      close(fd);
      throw std::runtime_error("Invalid weights file " + path.string());
    }
    size = st.st_size;
    // Invalidate in-memory KV on reload if a weight shard was replaced
    // or modified. Read metadata and payload from the same descriptor.
    revision = {st.st_dev, st.st_ino, size, uint64_t(st.st_ctim.tv_sec), uint64_t(st.st_ctim.tv_nsec)};
  }
  File(const File&) = delete;
  ~File() { close(fd); }
  void read(void* dst, size_t count, size_t offset) const {
    size_t done = 0;
    while (done < count) {
      auto n = pread(fd, static_cast<unsigned char*>(dst) + done, count - done, offset + done);
      if (n < 0 && errno == EINTR) continue;
      check(n > 0, "Failed to read complete weight shard");
      done += size_t(n);
    }
  }
};
// Read straight into three 2 MiB buffers, avoiding the cost of mapping and
// unmapping every page on each reload. Each worker owns a nonblocking stream
// and pread leaves the file position independent of the other workers.
void upload_shard(unsigned char* dst, const File& file, size_t offset, size_t bytes) {
  transfer::parallel([&](size_t worker, unsigned char* block, Stream& stream) {
    for (size_t i = worker * transfer::Chunk; i < bytes; i += transfer::Workers * transfer::Chunk) {
      size_t count = std::min(transfer::Chunk, bytes - i);
      file.read(block, count, offset + i);
      GPU(cudaMemcpyAsync(dst + i, block, count, cudaMemcpyHostToDevice, stream));
      stream.sync();
    }
  });
}
void validate_config(const fs::path& root) {
  const auto config = Json::parse(read_file(root / "config.json"));
  const auto& t = config.at("text_config");
  check(config.at("model_type") == "muse_glimmer" && t["hidden_size"] == Hidden &&
            t["num_hidden_layers"] == Layers && t["num_attention_heads"] == Heads &&
            t["num_key_value_heads"] == 2 && t["head_dim"] == Dim && t["intermediate_size"] == FF &&
            t["vocab_size"] == Vocab && t["sliding_window"] == Window &&
            t["max_position_embeddings"] == MaxContext && t["qk_scale_factor"] == 3.87 &&
            t["final_logit_softcapping"] == 20 && t["rms_norm_eps"] == 1e-5 &&
            t["post_norm_eps"] == 1e-8 && t["output_multiplier"] == 0.19611613513818404,
        "Expected Muse Glimmer 1.5 30B configuration");
  for (int i = 0; i < Layers; ++i)
    check(t["layer_types"][i] == (i % 4 == 3 ? "full_attention" : "sliding_attention") &&
              t["layer_rope_theta"][i] == (i % 4 == 3 ? 0 : 500000),
          "Incompatible attention pattern");
  check(fs::exists(root / "packed_quant_config.json"),
        "Use the official -INT4 checkpoint. Set GLIMMER_MODEL to its directory.");
  const auto quant = Json::parse(read_file(root / "packed_quant_config.json"));
  check(quant["language_model"]["group_size"] == 256 &&
            quant["language_model"]["packing_order"] == "low_nibble_even_col",
        "Expected fractional Q4 weights with groups of 256");
}
}  // namespace

Weights::Weights(const fs::path& root, WeightSet set, bool inspect_only) {
  if (is_gguf_target(root)) {
    load_gguf(root, set, inspect_only);
    return;
  }
  bool vision = set == WeightSet::Vision, draft = set == WeightSet::Draft;
  if (!draft) validate_config(root);
  const auto index = Json::parse(read_file(root / "model.safetensors.index.json"));
  std::unordered_map<std::string, std::string> expected;
  for (const auto& [name, f] : index["weight_map"].items())
    if (draft || name.starts_with("model.vision") == vision) expected.emplace(name, f.as_string());
  size_t total = 0;
  for (int i = vision ? 4 : 1; i <= (vision ? 4 : draft ? 1 : 3); ++i) {
    const std::string filename =
        draft ? "model.safetensors" : "model-0000" + std::to_string(i) + "-of-00004.safetensors";
    File file(root / filename);
    revisions_.push_back(file.revision);
    uint64_t len;
    file.read(&len, 8, 0);
    check(len <= (16u << 20) && len < file.size - 8, "Invalid safetensors header in " + filename);
    std::string metadata(len, '\0');
    file.read(metadata.data(), len, 8);
    const auto header = Json::parse(metadata);
    size_t bytes = file.size - 8 - len;
    check(bytes <= (6ull << 30), "Unexpected shard size");
    std::vector<std::pair<size_t, size_t>> ranges;
    auto& buf = shards_.emplace_back(inspect_only ? 0 : bytes);
    for (const auto& [name, value] : header.items()) {
      if (name == "__metadata__") continue;
      check(expected.contains(name) && expected.at(name) == filename, "Index mismatch for " + name);
      const auto& type = value["dtype"].as_string();
      check(type == "BF16" || type == "F16" || type == "I8" || type == "U8", "Unexpected tensor dtype");
      auto shape = value["shape"].get<std::vector<size_t>>();
      auto bounds = value["data_offsets"].get<std::vector<size_t>>();
      check(bounds.size() == 2 && bounds[0] < bounds[1] && bounds[1] <= bytes && bounds[0] % 16 == 0,
            "Invalid boundaries for " + name);
      size_t size = type.ends_with("16") ? 2 : 1;
      for (size_t dim : shape) {
        check(dim && dim <= bytes / size, "Invalid tensor shape");
        size *= dim;
      }
      check(size == bounds[1] - bounds[0], "Byte count mismatch for " + name);
      ranges.emplace_back(bounds[0], bounds[1]);
      tensors_.emplace(name,
                       Tensor{inspect_only ? nullptr : buf.get() + bounds[0], type, std::move(shape)});
      expected.erase(name);
    }
    std::sort(ranges.begin(), ranges.end());
    size_t end = 0;
    for (auto [a, b] : ranges) {
      check(a == end, "Overlapping or missing data in " + filename);
      end = b;
    }
    check(end == bytes, "Trailing bytes in " + filename);
    if (!inspect_only) upload_shard(buf.get(), file, 8 + len, bytes);
    total += bytes;
  }
  check(expected.empty() && total == (vision  ? 1655198720ull
                                      : draft ? 1750399488ull
                                              : 14364686336ull),
        "Incomplete Glimmer INT4 checkpoint");
}
size_t Weights::bytes() const {
  size_t n = 0;
  for (const auto& shard : shards_) n += shard.bytes();
  return n;
}
void Weights::check_all() const {
  for (auto& [name, tensor] : tensors_) check(tensor.used, "Unrecognized tensor " + name);
}
Matrix Weights::matrix(const std::string& name, size_t rows, size_t width) const {
  auto prefix = name + ".weight";
  auto* codes = tensor<unsigned char>(prefix + "_packed", {rows, width / 2});
  return Matrix{reinterpret_cast<const unsigned*>(codes),
                tensor<F16>(prefix + "_scale", {rows, width / 256}),
                tensor<F16>(prefix + "_offset", {rows, width / 256}), int(rows), int(width)};
}
Decoder::Decoder(const fs::path& root, bool inspect_only) : store(root, WeightSet::Text, inspect_only) {
  std::string prefix = "model.language_model.";
  embed = store.matrix(prefix + "embed_tokens", Vocab, Hidden);
  head = store.matrix("lm_head", Vocab, Hidden);
  norm = store.tensor<BF>(prefix + "norm.weight", {Hidden});
  for (int i = 0; i < Layers; ++i) {
    auto l = prefix + "layers." + std::to_string(i) + ".";
    auto a = l + "self_attn.", m = l + "mlp.";
    auto& x = layer[i];
    x.pre_attn = store.tensor<BF>(l + "input_layernorm.weight", {Hidden});
    x.post_attn = store.tensor<BF>(l + "post_attention_layernorm.weight", {Hidden});
    x.pre_ff = store.tensor<BF>(l + "pre_feedforward_layernorm.weight", {Hidden});
    x.post_ff = store.tensor<BF>(l + "post_feedforward_layernorm.weight", {Hidden});
    x.query = store.matrix(a + "q_proj", Q, Hidden);
    x.key = store.matrix(a + "k_proj", KV, Hidden);
    x.value = store.matrix(a + "v_proj", KV, Hidden);
    x.gate = store.matrix(a + "gate_proj", Q, Hidden);
    x.output = store.matrix(a + "o_proj", Hidden, Q);
    x.up = store.matrix(m + "up_proj", FF, Hidden);
    x.swish = store.matrix(m + "gate_proj", FF, Hidden);
    x.down = store.matrix(m + "down_proj", Hidden, FF);
  }
  store.check_all();
}
}  // namespace glimmer
