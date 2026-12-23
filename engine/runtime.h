#pragma once
#include <algorithm>
#include <bitset>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>

#include "batch.h"
#include "kernels.h"
#include "pages.h"
namespace glimmer {
// Track how each part of the cache was computed. Tool results are often
// shorter than one large batch, and can start partway through it.
inline constexpr int PromptUnit = 128;
using PromptBlocks = std::bitset<MaxContext / PromptUnit>;
struct RuntimeConfig {
  fs::path root = model_path();
  int context = DefaultContext;
  int batch = MaxBatch;
  bool graphs = true, checkpoints = true, sparse_prefill = false, fast_prefill = false;
  bool idle_cache = false, ram_cache = false;
  bool paged_kv = false;
  std::string draft = "auto";
  fs::path vision_root;
  fs::path draft_root;
  std::string model_id() const;
  void normalize();
};
struct Memory {
  size_t total, free, weights, cache;
  std::string device;
};
// An inactive text prompt can survive a chat switch or automatic GPU
// release in RAM. No CUDA handles or model weights live here.
class PromptSnapshot {
  friend class Runtime;
  std::unique_ptr<unsigned char[]> data_;
  std::vector<int> ids_;
  std::vector<std::array<uint64_t, 5>> revisions_;
  std::map<int, std::unique_ptr<unsigned char[]>> checkpoints_;
  size_t bytes_ = 0;
  int restored_ = 0, water_ = 0;
  PromptBlocks sparse_, fast_;
  bool features_ = false;

 public:
  int tokens() const { return int(ids_.size()); }
  size_t bytes() const;
};
class Runtime;
// The server holds its admission lock while a new slot inspects an idle
// peer. Calling reserve ends that guarantee. Only owned data may survive.
struct PrefixSources {
  std::unique_ptr<PromptSnapshot> parked;
  Runtime* peer = nullptr;
  bool inherited = false;
  std::function<void(int)> reserve;
};
class Runtime {
  friend class Batcher;

 public:
  explicit Runtime(RuntimeConfig config, std::shared_ptr<const Decoder> shared = {},
                   Batcher* batcher = nullptr);
  Runtime(const Runtime&) = delete;
  ~Runtime();
  Memory memory() const;
  const RuntimeConfig& config() const { return cfg_; }
  int position() const { return position_; }
  int sparse_prompt_tokens() const { return int(sparse_.count()) * PromptUnit; }
  int fast_prompt_tokens() const { return int(fast_.count()) * PromptUnit; }
  int prompt_batch(int remaining = MaxContext, int shared_tokens = 0, int cached = 0) const;
  int earliest_rewind() const { return rewind_limit(high_water_, restored_); }
  size_t checkpoint_bytes() const;
  size_t host_window_bytes() const { return host_window_ ? window_bytes() : 0; }
  int ram_tokens() const { return spare_ ? spare_->tokens() : 0; }
  size_t ram_bytes() const { return spare_ ? spare_->bytes() : 0; }
  bool restored_from_ram() const { return from_ram_; }
  bool forked() const { return forked_; }
  // A new session taking over its source slot may keep the input alone.
  bool retain_prompt();
  // Reuse negative visual positions only after an exact attachment match.
  int reuse(std::span<const int> ids, bool matching_media = false, int shortlist = 0,
            std::optional<bool> sparse_prefill = {}, bool chat = false,
            std::optional<bool> fast_prefill = {}, PrefixSources sources = {});
  void remember_prompt();
  void protect_prompt(bool prefer_host = false);
  std::unique_ptr<PromptSnapshot> save_idle();
  std::unique_ptr<PromptSnapshot> park() { return save_prompt(); }
  void resume(PromptSnapshot& snapshot);
  void resume_idle(PromptSnapshot& snapshot);
  size_t kv_bytes() const { return cache_.bytes() + (pages_ ? pages_->bytes() : 0); }
  size_t write_budget(int prefix, int rows) const {
    return pages_ ? pages_->write_budget(prefix, rows) : 0;
  }
  void prepare_writes(int prefix);
  size_t extra_kv_bytes(int rows) const {
    if (!pages_) return 0;
    size_t size = pages_->needed(rows);
    return size > pages_->bytes() ? size - pages_->bytes() : 0;
  }
  void reserve_kv(int rows);
  void reserve_output(int rows);
  void trim_kv();
  void finish_request();
  Batcher* batcher() const { return batcher_; }
  void decoding(bool active) {
    decoding_ = active;
    if (active) {
      packed_steps_ = 0;
      peak_batch_ = 1;
    }
    if (batcher_) batcher_->set_decoding(active);
  }
  int packed_steps() const { return packed_steps_; }
  int last_batch() const { return last_batch_; }
  int peak_batch() const { return peak_batch_; }
  const auto& weights() const { return weights_; }
  // Retains the live prefix when it fits. A smaller capacity than the
  // current position clears the cache, leaving all model weights resident.
  void resize_context(int context);
  void rewind(int pos);
  void reset();
  void step(std::span<const int> tokens, int keep = 1, const BF* media = nullptr, int media_count = 0,
            int shortlist = 0, std::span<const Branch> branches = {},
            std::span<const int> separate = {});
  void commit(const Branch& selected);
  std::span<const float> logits(int row = -1) const;
  std::span<const Choice> choices(int row = -1) const {
    if (row < 0) row = kept_ - 1;
    check(shortlist_ && row >= 0 && row < kept_, "No choices for this position");
    return host_choices_.span().subspan(size_t(row) * shortlist_, shortlist_);
  }
  bool has_choices() const { return shortlist_ > 0; }
  std::span<const Choice> separate(int row = -1) const {
    if (row < 0) row = kept_ - 1;
    check(row >= 0 && row < kept_, "Invalid choices row");
    return host_separate_.span().subspan(size_t(row) * num_separate_, num_separate_);
  }
  void enable_features();
  const BF* features() const { return features_.get(); }
  const Decoder& decoder() const { return net_; }
  std::span<const int> tokens() const { return std::span(history_).first(position_); }
  cudaStream_t stream() const { return s_; }
  void sync() const { s_.sync(); }

 private:
  void forward(int n, std::span<Step*> work, const Stream& stream, ForwardBuffers& buffers);
  void execute(Step& step, ForwardBuffers* quick = nullptr);
  void collect(const Step& step, cudaStream_t stream, float* scores, BF* scratch);
  inline static std::atomic<uint64_t> next_revision_{1};
  uint64_t revision_ = next_revision_++;
  Batcher* batcher_ = nullptr;
  int budget_rows_ = 0;
  size_t reserved_ = 0;
  size_t free_vram() const;
  size_t available() const;
  bool decoding_ = false;
  int packed_steps_ = 0, peak_batch_ = 1, last_batch_ = 1;
  Buffer<BF>& staging_buffer();
  std::span<BF> prefill_staging(int n, int length);
  size_t window_bytes() const { return (Layers - Layers / 4) * size_t(Ring) * 1024 + features_.bytes(); }
  void clear_window();
  void transfer_window(bool restore);
  void copy_prefix(Runtime& source, int prefix, bool hit, bool saved, bool checkpoint);
  static int rewind_limit(int water, int restored) {
    return std::max(restored, water <= Ring ? 0 : water - Ring + Window - 1);
  }
  void reset_live();
  std::unique_ptr<PromptSnapshot> save_prompt();
  void restore_prompt(PromptSnapshot&, int prefix, bool checkpoint = false);
  void transfer_prompt(PromptSnapshot&, bool restore, int prefix, bool checkpoint = false);
  std::unique_ptr<PromptSnapshot> spare_;
  bool from_ram_ = false, forked_ = false;
  void checkpoint(int end);
  int pending_checkpoint_ = 0;
  void replay_scores(int shortlist);
  void transfer_local(unsigned char* host, int end, bool restore);
  // The global layers already keep every position. Only the local window
  // needs a checkpoint to resume a long prompt before the live ring.
  std::map<int, std::unique_ptr<unsigned char[]>> checkpoints_;
  int restored_ = 0;
  // The final prompt scores are independent of the sampler's RNG. A
  // separate snapshot protects long prompts during extended generation.
  int prompt_end_ = 0, prompt_k_ = 0, saved_water_ = 0;
  std::array<Choice, WideShortlist> prompt_scores_{};
  Buffer<float> prompt_logits_, pending_logits_;
  Buffer<unsigned char> saved_window_;
  std::unique_ptr<unsigned char[]> host_window_;
  std::string device_name_;
  RuntimeConfig cfg_;
  Stream s_;
  StreamBranch verification_;
  std::shared_ptr<const Decoder> weights_;
  const Decoder& net_;
  int position_ = 0, high_water_ = 0, kept_ = 0, request_end_ = 0;
  Buffer<BF> features_;
  std::vector<int> history_;
  mutable std::vector<float> host_logits_;
  // Full-vocabulary verification only. Keep at most one tree pinned.
  std::unique_ptr<uint16_t, decltype(&cudaFreeHost)> score_bits_{nullptr, cudaFreeHost};
  mutable std::bitset<MaxLookup> packed_scores_;
  bool tried_pinned_ = false;
  int shortlist_ = 0;
  PinnedBuffer<Choice> host_choices_;
  Buffer<Choice> choices_, intermediate_, separate_;
  Buffer<int> separate_ids_;
  PinnedBuffer<int> host_separate_ids_;
  int num_separate_ = 0;
  PinnedBuffer<Choice> host_separate_;
  Buffer<unsigned char> cache_;
  std::unique_ptr<GlobalPages> pages_;
  CacheBank kv_;
  Buffer<Branch> paths_;
  PinnedBuffer<Branch> host_paths_;
  Buffer<int> input_;
  PinnedBuffer<int> host_input_;
  std::shared_ptr<Buffer<BF>> staged_kv_;
  std::shared_ptr<ForwardBuffers> buffers_;
  // Optimized prompt blocks and the prefix already indexed in all
  // sparse global layers.
  PromptBlocks sparse_, fast_;
  int sparse_ready_ = SparseHeader;
  Buffer<SparseIndex> sparse_index_;
  std::map<int, Graph> graphs_;
};
}  // namespace glimmer
