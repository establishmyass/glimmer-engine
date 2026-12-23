#include "runtime.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstring>
#include <fstream>
#include <iterator>

#include "gguf.h"
#include "transfer.h"

namespace glimmer {
std::string RuntimeConfig::model_id() const {
  if (!is_gguf_target(root)) return ModelId;
  auto file = resolve_gguf_path(root, WeightSet::Text, false);
  return file.empty() ? std::string(ModelId) : file.stem().string();
}
void RuntimeConfig::normalize() {
  check(context > 0 && context <= MaxContext, "Context must be between 1 and 1048576");
  check(batch > 0 && batch <= MaxBatch, "Prompt batch must be between 1 and 2048");
  check(draft == "auto" || draft == "on" || draft == "off", "Expected --draft auto, on or off");
  check(!root.empty(), "Specify the path to the INT4 checkpoint or GGUF model");
  root = fs::weakly_canonical(root);
  const bool gguf = is_gguf_target(root);
  const fs::path dir = fs::is_directory(root) ? root : root.parent_path();
  if (vision_root.empty()) {
    vision_root = gguf ? resolve_gguf_path(dir, WeightSet::Vision, false) : root;
  } else {
    vision_root = fs::weakly_canonical(vision_root);
  }
  if (draft_root.empty()) {
    draft_root = gguf ? resolve_gguf_path(dir, WeightSet::Draft, false)
                      : root.parent_path() / (std::string(ModelId) + "-assistant");
  } else {
    draft_root = fs::weakly_canonical(draft_root);
  }
}
namespace {
constexpr int CheckpointStride = 8192, CheckpointCount = 16;
constexpr size_t CheckpointBytes = 39ull * Window * 1024;
static_assert(CheckpointStride % Ring == 0 && Window <= Ring);
static_assert(CheckpointStride % MaxBatch == 0 && MaxBatch % SparseSegment == 0 &&
              SparseRecent % SparseSegment == 0 && SparseStart % MaxBatch == 0 &&
              SparseStart >= SparseHeader + SparseRecent);
static_assert(MaxContext % MaxBatch == 0 && MaxBatch % PromptUnit == 0);
static_assert(FastStart % MaxBatch == 0 && FastStart >= SparseRecent);

// Plan each turn independently so a later tool result cannot change
// the precision of an earlier question. Keep the final question and
// its local window at reference precision. For tool data the mixed
// kernel can process smaller spans since it retains all global keys.
PromptBlocks prompt_blocks(std::span<const int> ids, int first, bool chat) {
  PromptBlocks result;
  const int n = ids.size();
  const int minimum = first + CheckpointStride + Window;
  if (n < minimum) return result;
  auto mark = [&](int from, int to) {
    for (int p = from; p < to; p += PromptUnit) result.set(p / PromptUnit);
  };
  if (!chat) {
    mark(first, (n - Window) / CheckpointStride * CheckpointStride);
    return result;
  }
  for (int begin = 0; begin < n;) {
    int end = std::find(ids.begin() + begin, ids.end(), Eot) - ids.begin();
    if (end + 1 >= minimum) {
      bool tool =
          first == FastStart && begin + 2 < end && ids[begin] == Start && ids[begin + 1] == ToolRole;
      int stride = tool ? PromptUnit : MaxBatch;
      int start = (std::max(first, begin) + stride - 1) / stride * stride;
      int past = (end - (tool ? PromptUnit : Window)) / stride * stride;
      // Amortize staging over at least 512 tool tokens.
      if (past - start >= (tool ? 512 : MaxBatch)) mark(start, past);
    }
    begin = end + 1;
  }
  return result;
}

int compatible_prefix(int n, const PromptBlocks& old, const PromptBlocks& next) {
  auto changed = old ^ next;
  if (changed.any())
    for (int i = 0; i * PromptUnit < n; ++i)
      if (changed[i]) return i * PromptUnit;
  return n;
}

bool host_headroom(size_t bytes = CheckpointBytes) {
  std::ifstream stats("/proc/meminfo");
  std::string key;
  while (stats >> key) {
    if (key == "MemAvailable:") {
      size_t kib = 0;
      return (stats >> kib) && kib > (2u << 20) + bytes / 1024;
    }
    std::getline(stats, key);
  }
  return false;
}
size_t cache_bytes(int context) {
  return 39ull * Ring * 1024 + size_t(context) * 13 * 320;
}
CacheBank bank(Buffer<unsigned char>& data, int context, GlobalPages* pages = nullptr) {
  CacheBank result{};
  size_t offset = 0;
  for (int i = 0; i < Layers; ++i) {
    bool global = i % 4 == 3;
    if (global && pages) {
      result.layers[i] = {pages->layer(i / 4), MaxContext};
      continue;
    }
    result.layers[i] = {data.get() + offset, global ? context : Ring};
    offset += global ? 320 * size_t(context) : 1024ull * Ring;
  }
  check(offset == data.bytes(), "Unexpected KV allocation");
  return result;
}
RuntimeConfig validate(RuntimeConfig c, bool shared, std::string& device_name) {
  c.normalize();
  int device = 0;
  GPU(cudaGetDevice(&device));
  cudaDeviceProp p{};
  GPU(cudaGetDeviceProperties(&p, device));
  check(p.major == 8 && p.minor == 9, "This build requires an SM 8.9 GPU, such as the RTX 4090");
  device_name = p.name;
  size_t free = 0, total = 0;
  GPU(cudaMemGetInfo(&free, &total));
  size_t needed =
      (shared ? 0 : 14364686336ull) + cache_bytes(c.paged_kv ? 0 : c.context) + (256ull << 20);
  check(free >= needed,
        "Insufficient free VRAM. Stop another GPU process or lower --context. Need at least " +
            std::to_string(needed >> 20) + " MiB, free " + std::to_string(free >> 20) + " MiB");
  return c;
}
std::shared_ptr<const Decoder> load_weights(cudaStream_t stream, const fs::path& root) {
  auto decoder = std::make_shared<Decoder>(root);
  for (auto& l : decoder->layer)
    for (auto w : {l.query, l.key, l.value, l.gate, l.output, l.swish, l.up, l.down})
      tile_matrix(stream, w);
  tile_matrix(stream, decoder->head);
  GPU(cudaStreamSynchronize(stream));
  return decoder;
}
}  // namespace
Runtime::Runtime(RuntimeConfig cfg, std::shared_ptr<const Decoder> shared, Batcher* batcher)
    : batcher_(batcher),
      cfg_(validate(cfg, bool(shared), device_name_)),
      s_(batcher ? -1 : 0),
      weights_(shared ? std::move(shared) : load_weights(s_, cfg_.root)),
      net_(*weights_),
      history_(cfg_.context) {
  size_t batch = cfg_.batch;
  if (cfg_.paged_kv) pages_ = std::make_unique<GlobalPages>(batcher_ ? &batcher_->shared_kv_ : nullptr);
  cache_.resize(cache_bytes(pages_ ? 0 : cfg_.context));
  kv_ = bank(cache_, cfg_.context, pages_.get());
  input_.resize(batch + 2);
  host_input_.resize(batch + 2);
  buffers_ = batcher_ ? batcher_->buffers(batch) : std::make_shared<ForwardBuffers>(batch);
  if (batcher_) pending_logits_.resize(Vocab);
  paths_.resize(MaxVerify);
  host_paths_.resize(MaxVerify);
  prompt_logits_.resize(Vocab);
  int rows = std::min(cfg_.batch, MaxLookup);
  choices_.resize(WideShortlist * rows);
  separate_ids_.resize(MaxSeparate);
  host_separate_ids_.resize(MaxSeparate);
  separate_.resize(MaxSeparate * rows);
  host_separate_.resize(MaxSeparate * rows);
  host_choices_.resize(WideShortlist * rows);
  intermediate_.resize(ChoiceScratch * rows);
  s_.sync();
}
Runtime::~Runtime() {
  cudaStreamSynchronize(s_);
}
int Runtime::prompt_batch(int remaining, int shared_tokens, int cached) const {
  // Wide projections help most early on. Keep cancellation and progress
  // responsive as full attention spends more time on each prompt token.
  int limit = position_ < 65536 ? MaxBatch : (position_ < 196608 ? 1024 : 512);
  if (position_ < MaxContext && (sparse_.any() || fast_.any())) {
    // Coalesce adjacent spans of the same precision. A final reference
    // suffix can cross a batch boundary in one pass. Checkpoints copy
    // the window ending at the boundary from the larger local ring.
    int block = position_ / PromptUnit;
    if (sparse_[block] || fast_[block]) limit = MaxBatch;
    if (sparse_[block] || fast_[block] || remaining > std::min(cfg_.batch, limit))
      limit = std::min(limit, MaxBatch - position_ % MaxBatch);
    limit = std::min({limit, remaining, cfg_.context - position_});
    for (int i = block + 1; i * PromptUnit < position_ + limit; ++i)
      if (sparse_[i] != sparse_[block] || fast_[i] != fast_[block]) {
        limit = i * PromptUnit - position_;
        break;
      }
  }
  // Keep early interleaved passes small for interactive clients. Increase
  // prompt work under sustained generation to keep the document moving.
  int decoders = batcher_ ? batcher_->interactive() : 0;
  if (decoders && position_ < MaxContext) {
    int rows = decoders == 1 ? 32 : 48;
    // A short follow-up to a cached conversation can spend most of its
    // time in small passes. Give it the sustained size from the start.
    // Test the whole new suffix, not just the last part of a long read.
    bool update = cached >= 8192 && request_end_ - cached <= 8192 && position_ < 65536 &&
                  !sparse_[position_ / PromptUnit];
    if (update || shared_tokens >= MaxBatch) rows = decoders == 1 ? 112 : 208;
    if (position_ >= 131072 && !fast_[position_ / PromptUnit]) rows = std::min(rows, 32);
    limit = std::min(limit, rows);
  }
  return std::min({cfg_.batch, limit, remaining});
}
Buffer<BF>& Runtime::staging_buffer() {
  if (!staged_kv_) {
    staged_kv_ = buffers_->staging.lock();
    if (!staged_kv_) {
      staged_kv_ = std::make_shared<Buffer<BF>>();
      buffers_->staging = staged_kv_;
    }
  }
  return *staged_kv_;
}
std::span<BF> Runtime::prefill_staging(int n, int length) {
  // Small batches do not amortize unpacking a complete KV head. These
  // launches also stay out of graphs, which embed device pointers.
  if (length < 8192 || n < (length >= 229376 ? 128 : 256)) return {};
  auto& buffer = staging_buffer();
  bool wide = length >= WidePrefill;
  size_t base = staging_elements(wide ? cfg_.context : std::min(cfg_.context, WidePrefill));
  if (buffer.size() < base + (wide ? 64 * StagedPartial : 0)) {
    buffer.resize(0);
    const auto free = available();
    // Allow wider query groups when spare VRAM is available. Shrink
    // the scratch space first, then fall back to direct unpacking.
    for (int count : {512, 256, 128, 64, 0}) {
      if (wide != (count > 0)) continue;
      if (count > std::max(n, 256)) continue;
      size_t elements = base + count * StagedPartial;
      if (free >= elements * sizeof(BF) + (1024ull << 20) && buffer.try_resize(elements)) break;
    }
  }
  return {buffer.get(), buffer.size()};
}
void Runtime::resize_context(int context) {
  check(context > 0 && context <= MaxContext, "Context must be between 1 and 1048576");
  if (context == cfg_.context) return;
  // Allocate first. A failed live resize must leave the old cache usable.
  s_.sync();
  staged_kv_.reset();
  if (pages_) {
    history_.resize(context);
    if (position_ > context) reset_live();
    if (ram_tokens() > context) spare_.reset();
    cfg_.context = context;
    pages_->trim(position_);
    return;
  }
  size_t bytes = cache_bytes(context);
  check(memory().free >= bytes,
        "Insufficient free VRAM for a live resize. Unload the model before switching context");
  auto history = std::vector<int>(context);
  Buffer<unsigned char> replacement(bytes);
  auto next = bank(replacement, context);
  if (position_ && position_ <= context) {
    std::copy_n(history_.begin(), position_, history.begin());
    for (int i = 0; i < Layers; ++i) {
      auto src = kv_.layers[i], dst = next.layers[i];
      if (i % 4 == 3) {
        // Both K heads and both V heads have a new stride.
        GPU(cudaMemcpy2DAsync(dst.data, size_t(context) * 80, src.data, size_t(cfg_.context) * 80,
                              size_t(position_) * 80, 4, cudaMemcpyDeviceToDevice, s_));
      } else
        GPU(cudaMemcpyAsync(dst.data, src.data, size_t(Ring) * 1024, cudaMemcpyDeviceToDevice, s_));
    }
    s_.sync();
  } else {
    reset_live();
  }
  graphs_.clear();  // Captured launches embed the original cache pointers.
  revision_ = next_revision_++;
  cache_.swap(replacement);
  history_.swap(history);
  kv_ = next;
  cfg_.context = context;
  if (ram_tokens() > context) spare_.reset();
}
Memory Runtime::memory() const {
  Memory m{};
  m.device = device_name_;
  GPU(cudaMemGetInfo(&m.free, &m.total));
  m.weights = net_.store.bytes();
  m.cache = kv_bytes();
  return m;
}
size_t Runtime::free_vram() const {
  size_t free = 0, total = 0;
  GPU(cudaMemGetInfo(&free, &total));
  return free;
}
void Runtime::prepare_writes(int prefix) {
  if (!pages_ || pages_->writable(prefix)) return;
  s_.sync();
  try {
    pages_->separate(prefix, s_);
  } catch (...) {
    // A failed remap may have shortened the range that is still valid.
    reset_live();
    pages_->trim(0);
    throw;
  }
}
void Runtime::reserve_kv(int rows) {
  check(rows >= 0 && rows <= cfg_.context, "Invalid KV extent");
  if (pages_ && pages_->needed(rows) > pages_->bytes()) {
    pages_->ensure(rows);
    if (reserved_) reserve_output(budget_rows_);
  }
}
size_t Runtime::available() const {
  const auto held = batcher_ ? batcher_->reserved() : reserved_;
  const auto free = free_vram();
  return free - std::min(free, held);
}
void Runtime::reserve_output(int rows) {
  // Admission accounts for the entire output budget. Defer the CUDA
  // mappings until decoding reaches each page. Small tool calls often
  // specify a 32K budget and stop after only a few hundred tokens.
  const size_t extra = extra_kv_bytes(rows);
  if (batcher_ && extra != reserved_) {
    if (extra > reserved_)
      batcher_->reserved_ += extra - reserved_;
    else
      batcher_->reserved_ -= reserved_ - extra;
  }
  budget_rows_ = rows;
  reserved_ = extra;
}
void Runtime::finish_request() {
  reserve_output(0);
  staged_kv_.reset();
  trim_kv();
}
void Runtime::trim_kv() {
  if (!pages_ || pages_->needed(position_) >= pages_->bytes()) return;
  s_.sync();
  pages_->trim(position_);
}
void Runtime::enable_features() {
  if (features_.get()) return;
  features_.resize(size_t(Ring) * FeatureCount * Hidden);
  graphs_.clear();
  revision_ = next_revision_++;
  reset();
}
void Runtime::reset() {
  spare_.reset();
  from_ram_ = forked_ = false;
  reset_live();
  trim_kv();
}
void Runtime::reset_live() {
  position_ = high_water_ = kept_ = request_end_ = 0;
  restored_ = 0;
  pending_checkpoint_ = 0;
  checkpoints_.clear();
  prompt_end_ = prompt_k_ = 0;
  clear_window();
  staged_kv_.reset();
  sparse_.reset();
  fast_.reset();
  sparse_ready_ = SparseHeader;
  sparse_index_.resize(0);
}
void Runtime::rewind(int pos) {
  check(pos >= 0 && pos <= position_, "Invalid cache position");
  if (!pos) return reset_live();
  check(pos >= earliest_rewind(), "Cannot rewind past retained sliding-window history");
  if (position_ != pos) kept_ = 0;
  if (pos < prompt_end_) {
    prompt_end_ = prompt_k_ = 0;
    clear_window();
  }
  if (pos < pending_checkpoint_) pending_checkpoint_ = 0;
  checkpoints_.erase(checkpoints_.upper_bound(pos), checkpoints_.end());
  sparse_ready_ = std::min(sparse_ready_, std::max(SparseHeader, pos / SparseSegment * SparseSegment));
  position_ = pos;
}

size_t Runtime::checkpoint_bytes() const {
  return checkpoints_.size() * CheckpointBytes;
}

size_t PromptSnapshot::bytes() const {
  return bytes_ + ids_.size() * sizeof(int) + checkpoints_.size() * CheckpointBytes;
}

void Runtime::transfer_prompt(PromptSnapshot& snapshot, bool restore, int prefix, bool checkpoint) {
  // An early edit resumes at a checkpoint. In that case only the global
  // prefix is needed from the snapshot. The checkpoint provides local KV,
  // and replay will regenerate a full window of assistant features.
  struct Part {
    unsigned char* device;
    unsigned char* ram;
    size_t size;
  };
  std::vector<Part> parts;
  unsigned char* host = snapshot.data_.get();
  auto region = [&](void* device, size_t size, size_t needed) {
    check(needed <= size, "Invalid prompt restore range");
    for (size_t i = 0; i < needed; i += transfer::Chunk)
      parts.push_back(
          {static_cast<unsigned char*>(device) + i, host + i, std::min(needed - i, transfer::Chunk)});
    host += size;
  };
  bool protected_copy = !restore && prompt_end_ < earliest_rewind();
  unsigned char* window = protected_copy ? saved_window_.get() : nullptr;
  unsigned char* ram = protected_copy ? host_window_.get() : nullptr;
  auto local = [&](void* live, size_t bytes) {
    if (ram) {
      std::memcpy(host, ram, bytes);
      host += bytes;
      ram += bytes;
    } else {
      region(window ? window : live, bytes, checkpoint ? 0 : bytes);
      if (window) window += bytes;
    }
  };
  for (int i = 0; i < Layers; ++i) {
    auto layer = kv_.layers[i];
    if (i % 4 == 3) {
      // K and V each have two heads. The GPU stride can change on resize.
      size_t width = size_t(snapshot.tokens()) * 80;
      for (int h = 0; h < 4; ++h)
        region(static_cast<unsigned char*>(layer.data) + h * size_t(layer.capacity) * 80, width,
               size_t(prefix) * 80);
    } else {
      local(layer.data, size_t(Ring) * 1024);
    }
  }
  if (snapshot.features_) local(features_.get(), features_.bytes());
  region(prompt_logits_.get(), prompt_logits_.bytes(), checkpoint ? 0 : prompt_logits_.bytes());
  check(size_t(host - snapshot.data_.get()) == snapshot.bytes_, "Invalid prompt snapshot size");
  // The independent copy streams must not race the last forward pass.
  s_.sync();
  transfer::parallel([&](size_t worker, unsigned char* block, Stream& stream) {
    size_t end = parts.size() * (worker + 1) / transfer::Workers;
    for (size_t i = parts.size() * worker / transfer::Workers; i < end; ++i) {
      auto [device, ram, count] = parts[i];
      if (restore) {
        std::memcpy(block, ram, count);
        GPU(cudaMemcpyAsync(device, block, count, cudaMemcpyHostToDevice, stream));
      } else {
        GPU(cudaMemcpyAsync(block, device, count, cudaMemcpyDeviceToHost, stream));
      }
      stream.sync();
      if (!restore) std::memcpy(ram, block, count);
    }
  });
}

std::unique_ptr<PromptSnapshot> Runtime::save_idle() {
  if (!cfg_.idle_cache) return {};
  if (auto current = save_prompt()) return current;
  return std::move(spare_);
}

bool Runtime::retain_prompt() {
  if (!pages_ || prompt_end_ < CheckpointStride ||
      std::any_of(history_.begin(), history_.begin() + prompt_end_, [](int id) { return id < 0; }))
    return false;
  if (prompt_end_ < earliest_rewind()) {
    if (!saved_water_ || prompt_end_ < rewind_limit(saved_water_, restored_)) return false;
    transfer_window(true);
    high_water_ = saved_water_;
  }
  rewind(prompt_end_);
  spare_.reset();
  return true;
}

std::unique_ptr<PromptSnapshot> Runtime::save_prompt() {
  if (prompt_end_ < CheckpointStride || (prompt_end_ < earliest_rewind() && !saved_water_) ||
      std::any_of(history_.begin(), history_.begin() + prompt_end_, [](int id) { return id < 0; }))
    return {};
  if (pending_checkpoint_) checkpoint(pending_checkpoint_);
  size_t bytes = cache_bytes(prompt_end_) + features_.bytes() + prompt_logits_.bytes();
  if (!host_headroom(bytes)) return {};
  auto snapshot = std::make_unique<PromptSnapshot>();
  snapshot->data_.reset(new (std::nothrow) unsigned char[bytes]);
  if (!snapshot->data_) return {};
  snapshot->bytes_ = bytes;
  snapshot->features_ = features_.get() != nullptr;
  snapshot->ids_.assign(history_.begin(), history_.begin() + prompt_end_);
  snapshot->revisions_ = net_.store.revisions();
  snapshot->water_ = prompt_end_ < earliest_rewind() ? saved_water_ : high_water_;
  snapshot->restored_ = restored_;
  snapshot->sparse_ = sparse_;
  snapshot->fast_ = fast_;
  transfer_prompt(*snapshot, false, snapshot->tokens());
  // The caller will retire or replace this prompt. Only move its edit
  // checkpoints after a successful copy of every device buffer.
  checkpoints_.erase(checkpoints_.upper_bound(prompt_end_), checkpoints_.end());
  snapshot->checkpoints_ = std::move(checkpoints_);
  return snapshot;
}

void Runtime::resume_idle(PromptSnapshot& snapshot) {
  if (cfg_.idle_cache) resume(snapshot);
}
void Runtime::resume(PromptSnapshot& snapshot) {
  // A request may override the server's prefill mode. Keep the original
  // boundary so reuse() can discard incompatible rows on the next turn.
  if (!snapshot.tokens() || snapshot.tokens() > cfg_.context ||
      snapshot.revisions_ != net_.store.revisions())
    return;
  restore_prompt(snapshot, snapshot.tokens());
}

void Runtime::restore_prompt(PromptSnapshot& snapshot, int prefix, bool checkpoint) {
  if (snapshot.features_) enable_features();
  reset_live();
  prepare_writes(0);
  // A shortened prompt can straddle a page boundary. Map and copy only
  // the global keys that will survive rewind, even for a recent edit.
  reserve_kv(prefix);
  transfer_prompt(snapshot, true, prefix, checkpoint);
  std::copy(snapshot.ids_.begin(), snapshot.ids_.end(), history_.begin());
  position_ = prompt_end_ = snapshot.tokens();
  high_water_ = snapshot.water_;
  restored_ = snapshot.restored_;
  sparse_ = snapshot.sparse_;
  fast_ = snapshot.fast_;
  checkpoints_ = std::move(snapshot.checkpoints_);
}

void Runtime::transfer_local(unsigned char* host, int end, bool restore) {
  // Every checkpoint is at a ring boundary. The final window is still
  // intact even when the most recent batch overshot that boundary.
  check(end % Ring == 0, "Invalid local checkpoint alignment");
  constexpr size_t column = Dim * sizeof(BF), span = Window * column, pitch = Ring * column;
  for (int i = 0; i < Layers; ++i)
    if (i % 4 != 3) {
      auto* src = static_cast<unsigned char*>(kv_.layers[i].data) + pitch - span;
      if (restore)
        GPU(cudaMemcpy2DAsync(src, pitch, host, span, span, 4, cudaMemcpyHostToDevice, s_));
      else
        GPU(cudaMemcpy2DAsync(host, span, src, pitch, span, 4, cudaMemcpyDeviceToHost, s_));
      host += 4 * span;
    }
  s_.sync();
}

void Runtime::checkpoint(int end) {
  pending_checkpoint_ = 0;
  std::unique_ptr<unsigned char[]> data;
  if (checkpoints_.size() == CheckpointCount) {
    // Keep the three most recent boundaries at full resolution, including
    // the new one. Thin the older prefix by powers of two, oldest first.
    // Reuse the evicted buffer so the host footprint never exceeds 1248 MiB.
    auto victim = std::min_element(
        checkpoints_.begin(), std::prev(checkpoints_.end(), 2), [](const auto& a, const auto& b) {
          return std::countr_zero(unsigned(a.first)) < std::countr_zero(unsigned(b.first));
        });
    data = std::move(victim->second);
    checkpoints_.erase(victim);
  } else {
    if (!host_headroom()) return;
    data.reset(new (std::nothrow) unsigned char[CheckpointBytes]);
    if (!data) return;
  }
  transfer_local(data.get(), end, false);
  checkpoints_.emplace(end, std::move(data));
}

void Runtime::copy_prefix(Runtime& source, int prefix, bool hit, bool saved, bool checkpoint) {
  check(!position_ && pages_ && source.pages_ && prefix <= source.prompt_end_ &&
            prefix <= cfg_.context && weights_ == source.weights_,
        "Invalid shared prompt");
  source.s_.sync();
  s_.sync();
  pages_->trim(0);
  pages_->share(*source.pages_, prefix, source.decoding_ ? &s_ : nullptr);
  // Only the global pages can be shared. Every write to the local
  // sliding window or draft features must affect this slot alone.
  if (checkpoint) {
    transfer_local(source.checkpoints_.at(prefix).get(), prefix, true);
  } else {
    auto* window =
        saved ? (source.host_window_ ? source.host_window_.get() : source.saved_window_.get()) : nullptr;
    auto copy = [&](void* dst, const void* live, size_t bytes) {
      GPU(cudaMemcpyAsync(
          dst, window ? window : live, bytes,
          saved && source.host_window_ ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice, s_));
      if (window) window += bytes;
    };
    for (int i = 0; i < Layers; ++i)
      if (i % 4 != 3) copy(kv_.layers[i].data, source.kv_.layers[i].data, size_t(Ring) * 1024);
    if (features_.get()) copy(features_.get(), source.features_.get(), features_.bytes());
    if (hit)
      GPU(cudaMemcpyAsync(prompt_logits_.get(), source.prompt_logits_.get(), prompt_logits_.bytes(),
                          cudaMemcpyDeviceToDevice, s_));
    s_.sync();
  }
  std::copy_n(source.history_.begin(), prefix, history_.begin());
  position_ = prefix;
  high_water_ = checkpoint ? prefix : saved ? source.saved_water_ : source.high_water_;
  restored_ = checkpoint ? prefix : source.restored_;
  prompt_end_ = hit ? prefix : 0;
  prompt_k_ = 0;
  sparse_ = source.sparse_;
  fast_ = source.fast_;
  forked_ = true;
}

int Runtime::reuse(std::span<const int> ids, bool matching_media, int shortlist,
                   std::optional<bool> sparse_prefill, bool chat, std::optional<bool> fast_prefill,
                   PrefixSources sources) {
  check(shortlist == 0 || shortlist == 1 || shortlist == Shortlist || shortlist == WideShortlist,
        "Invalid shortlist");
  check(ids.size() <= MaxContext, "Prompt exceeds maximum context");
  PromptBlocks sparse_blocks, fast_blocks;
  bool sparse_enabled = sparse_prefill.value_or(cfg_.sparse_prefill);
  bool fast_enabled = fast_prefill.value_or(cfg_.fast_prefill);
  if ((sparse_enabled || fast_enabled) &&
      std::none_of(ids.begin(), ids.end(), [](int id) { return id < 0; })) {
    if (sparse_enabled) sparse_blocks = prompt_blocks(ids, SparseStart, chat);
    if (fast_enabled) fast_blocks = prompt_blocks(ids, FastStart, chat);
  }
  // Check whether an edit is actually recoverable before copying a
  // potentially multi-GiB snapshot. Apply identical rules to both slots.
  struct Plan {
    int common = 0, reuse = 0;
    bool hit = false, window = false, checkpoint = false;
  };
  auto plan = [&](std::span<const int> previous, int end, int water, int restored, int saved,
                  const PromptBlocks& sparse, const PromptBlocks& fast, const auto& checkpoints) {
    Plan p;
    int& n = p.reuse;
    int limit = std::min(previous.size(), ids.size());
    while (n < limit && (previous[n] >= 0 || matching_media) && previous[n] == ids[n]) ++n;
    p.common = n;
    n = compatible_prefix(n, sparse, sparse_blocks);
    n = compatible_prefix(n, fast, fast_blocks);
    p.hit = n && n == int(ids.size()) && n == end;
    if (n && n == int(ids.size()) && !p.hit) --n;
    bool missing = features_.get() && restored && int(ids.size()) < restored + Window;
    if (!missing && n >= rewind_limit(water, restored)) return p;
    if (!missing && saved && n >= rewind_limit(saved, restored)) {
      p.window = true;
      n = std::min(n, end);
      return p;
    }
    // Checkpoints store only local KV. Replay at least one token for
    // fresh logits and a full assistant window if features are enabled.
    limit = std::min(n, int(ids.size()) - (features_.get() ? Window : 1));
    auto it = checkpoints.upper_bound(limit);
    n = it == checkpoints.begin() ? 0 : std::prev(it)->first;
    p.checkpoint = n > 0;
    p.hit = false;
    return p;
  };
  auto active =
      plan(tokens(), prompt_end_, high_water_, restored_, saved_water_, sparse_, fast_, checkpoints_);
  from_ram_ = forked_ = false;
  auto& parked = sources.parked;
  if (sources.inherited) {
    if (active.reuse < CheckpointStride)
      active = {};
    else
      forked_ = true;
  }
  if (auto* peer = sources.peer; peer && !position_ && !parked && pages_ && peer->pages_ &&
                                 peer->prompt_end_ >= CheckpointStride && peer->weights_ == weights_ &&
                                 bool(peer->features_.get()) == bool(features_.get()) &&
                                 !matching_media) {
    // An opt-in fork can only inherit the submitted text prompt. Exclude
    // completions, uncommitted candidates and all attachment positions.
    auto input = peer->tokens().first(peer->prompt_end_);
    if (std::none_of(input.begin(), input.end(), [](int id) { return id < 0; })) {
      auto p = plan(input, peer->prompt_end_, peer->high_water_, peer->restored_, peer->saved_water_,
                    peer->sparse_, peer->fast_, peer->checkpoints_);
      if (p.reuse >= CheckpointStride &&
          (!peer->decoding_ || available() >= pages_->needed(1) + (128ull << 20))) {
        copy_prefix(*peer, p.reuse, p.hit, p.window, p.checkpoint);
        p.window = p.checkpoint = false;
        active = p;
      }
    }
  }
  auto admit = [&](int prefix) {
    if (sources.reserve)
      sources.reserve(prefix);
    else
      prepare_writes(prefix);
  };
  bool swap = false;
  if ((parked || cfg_.ram_cache) && !active.hit) {
    auto& candidate = parked ? parked : spare_;
    Plan other;
    if (candidate && candidate->tokens() > active.reuse && candidate->tokens() <= cfg_.context &&
        candidate->revisions_ == net_.store.revisions() && candidate->features_ == bool(features_.get()))
      other = plan(candidate->ids_, candidate->tokens(), candidate->water_, candidate->restored_, 0,
                   candidate->sparse_, candidate->fast_, candidate->checkpoints_);
    // A parked session has a dedicated slot again. It can resume any
    // valid prefix. Swapping the optional alternate document within a
    // live slot is only useful for a sufficiently long match.
    swap = other.reuse > active.reuse && (parked || other.reuse >= CheckpointStride);
    auto current =
        cfg_.ram_cache && (swap || active.common < CheckpointStride) ? save_prompt() : nullptr;
    if (swap) {
      admit(0);
      auto previous = std::move(candidate);
      restore_prompt(*previous, other.reuse, other.checkpoint);
      active = other;
      from_ram_ = true;
      forked_ = false;
    }
    if (current) spare_ = std::move(current);
  }
  if (!swap) admit(active.reuse);
  if (active.window) {
    transfer_window(true);
    high_water_ = saved_water_;
  } else if (active.checkpoint) {
    transfer_local(checkpoints_.at(active.reuse).get(), active.reuse, true);
    restored_ = high_water_ = active.reuse;
  }
  rewind(active.reuse);
  request_end_ = int(ids.size());
  sparse_ = sparse_blocks;
  fast_ = fast_blocks;
  if (active.hit) replay_scores(shortlist);
  return position_;
}

void Runtime::replay_scores(int shortlist) {
  packed_scores_.reset();
  if (!shortlist) {
    if (host_logits_.size() < Vocab) host_logits_.resize(Vocab);
    prompt_logits_.download(host_logits_.data(), Vocab, s_);
    s_.sync();
  } else {
    if (shortlist > prompt_k_) {
      top_choices(s_, prompt_logits_.get(), choices_.get(), intermediate_.get(), 1, shortlist);
      choices_.download(prompt_scores_.data(), shortlist, s_);
      s_.sync();
      prompt_k_ = shortlist;
    }
    std::copy_n(prompt_scores_.begin(), shortlist, host_choices_.begin());
  }
  shortlist_ = shortlist;
  kept_ = 1;
  num_separate_ = 0;
}

void Runtime::remember_prompt() {
  check(kept_ > 0 && !num_separate_, "Missing unmodified prompt scores");
  staged_kv_.reset();
  // Keep one raw GPU row even for greedy decoding. A later request may
  // increase top-k or disable it, without replaying the last prompt token.
  if (batcher_)
    prompt_logits_.swap(pending_logits_);
  else
    GPU(cudaMemcpyAsync(prompt_logits_.get(), buffers_->workspace.get() + (kept_ - 1) * Vocab,
                        prompt_logits_.bytes(), cudaMemcpyDeviceToDevice, s_));
  if (prompt_end_ != position_) clear_window();
  prompt_end_ = position_;
  prompt_k_ = shortlist_;
  if (shortlist_) std::copy_n(choices().begin(), shortlist_, prompt_scores_.begin());
}
void Runtime::clear_window() {
  saved_water_ = 0;
  saved_window_.resize(0);
  host_window_.reset();
}
void Runtime::transfer_window(bool restore) {
  auto* base = host_window_ ? host_window_.get() : saved_window_.get();
  auto* next = base;
  auto transfer = [&](void* ptr, size_t bytes) {
    if (restore)
      GPU(cudaMemcpyAsync(ptr, next, bytes,
                          host_window_ ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice, s_));
    else
      GPU(cudaMemcpyAsync(next, ptr, bytes,
                          host_window_ ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice, s_));
    next += bytes;
  };
  for (int i = 0; i < Layers; ++i)
    if (i % 4 != 3) transfer(kv_.layers[i].data, size_t(Ring) * 1024);
  if (features_.get()) transfer(features_.get(), features_.bytes());
  check(size_t(next - base) == window_bytes(), "Invalid saved cache size");
  if (host_window_) s_.sync();
}
void Runtime::protect_prompt(bool prefer_host) {
  if (saved_water_ || !prompt_end_ || prompt_end_ < earliest_rewind()) return;
  size_t bytes = window_bytes();
  // Keep headroom for the vision encoder. Near capacity, one transfer to
  // system RAM is cheaper than replaying a long document on the next turn.
  if (prefer_host || available() < bytes + (2600ull << 20) || !saved_window_.try_resize(bytes)) {
    if (!cfg_.checkpoints || !host_headroom(bytes)) return;
    host_window_.reset(new (std::nothrow) unsigned char[bytes]);
    if (!host_window_) return;
  }
  transfer_window(false);
  saved_water_ = high_water_;
}
void Runtime::step(std::span<const int> tokens, int keep, const BF* media, int media_count,
                   int shortlist, std::span<const Branch> branches, std::span<const int> separate) {
  int n = tokens.size();
  check(n > 0 && n <= cfg_.batch, "Batch outside configured range");
  check(keep >= 0 && keep <= n && keep <= (branches.empty() ? MaxLookup : MaxVerify),
        "Invalid number of logits rows");
  const Branch* paths = branches.empty() ? nullptr : paths_.get();
  if (paths) check(branches.size() == tokens.size() && keep == n && !media, "Invalid verification batch");
  check(shortlist == 0 || shortlist == 1 || shortlist == Shortlist || shortlist == WideShortlist,
        "Invalid shortlist");
  if (!separate.empty())
    check(shortlist && keep && separate.size() <= MaxSeparate, "Invalid separate score count");
  check(n <= cfg_.context - position_, "Context capacity exceeded");
  // At the end of a request the ring still holds both sides of the
  // most recent checkpoint. Copy it only when a write could displace
  // the first required row, or when parking this session in RAM.
  if (pending_checkpoint_ && position_ + n > pending_checkpoint_ + Ring - Window)
    checkpoint(pending_checkpoint_);
  check(!pages_ || pages_->writable(position_), "Attempt to overwrite shared KV");
  reserve_kv(position_ + n);
  host_input_[0] = position_;
  for (int i = 0; i < n; ++i) {
    int id = tokens[i];
    check(id < Vocab && (id >= 0 || (media && id >= -media_count)), "Token ID out of range");
    host_input_[1 + i] = id;
  }
  try {
    host_input_[1 + n] = position_ + n - keep;
    input_.upload(host_input_.data(), n + 2, s_);
    if (paths) {
      std::copy(branches.begin(), branches.end(), host_paths_.data());
      paths_.upload(host_paths_.data(), n, s_);
    }
    int len = position_ + n;
    bool graph = (n == 1 || (paths && n == 4) || n == BlockSize || n == 8 || n == MaxVerify) &&
                 cfg_.graphs && keep == n && !media;
    int bucket = len;
    if (graph) {
      bucket = 128;
      while (bucket < len && bucket < MaxContext) bucket = std::min(MaxContext, bucket * 4);
    }
    Step step{*this, n, keep, bucket, media, paths, shortlist, separate, decoding_, graph};
    if (batcher_) {
      // A chunk without an output row can share the projections of a
      // verification pass. Sparse scans maintain a separate index.
      step.chunk = !decoding_ && !keep && n <= 256 && !sparse_[position_ / PromptUnit] &&
                   batcher_->interactive() > 0;
      // Give short, reference-precision tool results a turn while a peer
      // reads a long document. Only the main workspace can stage keys.
      step.short_read = !decoding_ && !media && keep <= 1 && position_ + n <= request_end_ &&
                        request_end_ <= 32768 && request_end_ - position_ <= 8192 &&
                        !sparse_[position_ / PromptUnit] && !fast_[position_ / PromptUnit];
      batcher_->run(step);
    } else
      execute(step);
    last_batch_ = step.members;
    std::copy(tokens.begin(), tokens.end(), history_.begin() + position_);
    position_ += n;
    high_water_ = std::max(position_, high_water_);
    if (cfg_.checkpoints && !paths && keep < n) {
      int end = position_ / CheckpointStride * CheckpointStride;
      if (end > position_ - n) {
        if (keep)
          pending_checkpoint_ = end;
        else
          checkpoint(end);
      }
    }
  } catch (...) {
    reset();
    throw;
  }
}
void Runtime::commit(const Branch& selected) {
  int start = position_ - kept_;
  check(kept_ > 0 && start >= 0 && selected.depth >= 0 && selected.depth < BlockSize &&
            selected.path[0] == 0,
        "Invalid verification result");
  for (int i = 1; i <= selected.depth; ++i)
    check(selected.path[i] > selected.path[i - 1] && selected.path[i] < kept_, "Invalid verified path");
  if (selected.path[selected.depth] != selected.depth) {
    gather_path(s_, kv_, features_.get(), start, selected);
    for (int i = 1; i <= selected.depth; ++i) history_[start + i] = history_[start + selected.path[i]];
  }
  position_ = start + selected.depth + 1;
  kept_ = 0;
}
std::span<const float> Runtime::logits(int row) const {
  if (row < 0) row = kept_ - 1;
  check(!shortlist_ && row >= 0 && row < kept_, "No logits for this position");
  const size_t offset = size_t(row) * Vocab;
  auto values = std::span(host_logits_).subspan(offset, Vocab);
  // A rejected subtree never needs to be expanded. Keep the previous
  // rows valid until the next step just as in a direct float download.
  if (packed_scores_[row]) {
    const uint16_t* src = score_bits_.get() + offset;
    for (int i = 0; i < Vocab; ++i) values[i] = std::bit_cast<float>(uint32_t(src[i]) << 16);
    packed_scores_.reset(row);
  }
  return values;
}
void Runtime::collect(const Step& step, cudaStream_t stream, float* scores, BF* scratch) {
  int keep = step.keep, shortlist = step.shortlist;
  // Remember the last prompt row before the next pass can overwrite
  // the shared workspace. Publish it only once the whole step succeeds.
  if (batcher_ && !step.decode && keep)
    GPU(cudaMemcpyAsync(pending_logits_.get(), scores + (keep - 1) * Vocab, pending_logits_.bytes(),
                        cudaMemcpyDeviceToDevice, stream));
  num_separate_ = step.separate.size();
  packed_scores_.reset();
  if (keep && shortlist) {
    if (num_separate_) {
      std::copy(step.separate.begin(), step.separate.end(), host_separate_ids_.data());
      separate_ids_.upload(host_separate_ids_.data(), num_separate_, stream);
      separate_choices(stream, scores, separate_ids_.get(), num_separate_, keep, separate_.get());
    }
    top_choices(stream, scores, choices_.get(), intermediate_.get(), keep, shortlist);
    choices_.download(host_choices_.data(), shortlist * keep, stream);
    if (num_separate_) separate_.download(host_separate_.data(), num_separate_ * keep, stream);
  } else if (keep) {
    if (host_logits_.size() < size_t(Vocab * keep)) host_logits_.resize(Vocab * keep);
    // finish() already rounded each score to BF16. Send those bits once
    // per candidate, using the now idle projection buffer as scratch.
    if (!tried_pinned_ && keep > 1 && keep <= MaxVerify) {
      void* raw = nullptr;
      auto rc = cudaMallocHost(&raw, sizeof(BF) * Vocab * MaxVerify);
      if (rc == cudaErrorMemoryAllocation)
        cudaGetLastError();
      else {
        GPU(rc);
        score_bits_.reset(static_cast<uint16_t*>(raw));
      }
      tried_pinned_ = true;
    }
    if (score_bits_ && keep > 1 && keep <= MaxVerify) {
      pack_scores(stream, scores, scratch, keep);
      GPU(cudaMemcpyAsync(score_bits_.get(), scratch, sizeof(BF) * Vocab * keep, cudaMemcpyDeviceToHost,
                          stream));
      packed_scores_.set();
    } else
      GPU(cudaMemcpyAsync(host_logits_.data(), scores, sizeof(float) * Vocab * keep,
                          cudaMemcpyDeviceToHost, stream));
  }
  shortlist_ = shortlist;
  kept_ = keep;
}
void Runtime::execute(Step& step, ForwardBuffers* quick) {
  Step* single = &step;
  auto& buffers = quick ? *quick : *buffers_;
  // Upload and compaction use the slot stream. Large prompts use the
  // background stream so that another client's kernels can run between
  // their launches. Both streams are quiescent before returning the slot.
  bool bulk = batcher_ && !quick && step.bulk();
  const Stream& stream = bulk ? buffers.background : s_;
  if (bulk) s_.sync();
  auto run = [&] { forward(step.rows, {&single, 1}, stream, buffers); };
  try {
    if (step.graph && !quick) {
      auto& graph = graphs_[step.bucket * 128 + (step.paths ? 64 : 0) + step.rows];
      if (!graph.exec) graph.capture(s_, run);
      GPU(cudaGraphLaunch(graph.exec, s_));
    } else {
      run();
    }
    collect(step, stream, buffers.workspace.get(), buffers.activations.get());
    stream.sync();
  } catch (...) {
    if (bulk) cudaStreamSynchronize(stream);
    throw;
  }
}
void Runtime::forward(int n, std::span<Step*> work, const Stream& stream, ForwardBuffers& buffers) {
  auto& first = *work.front();
  bool packed = work.size() > 1;
  int keep = 0, bucket = first.bucket;
  // At most one interior prompt chunk joins a target pass. Only that
  // sequence can use the staged mixed-precision attention workspace.
  Step* prompt = packed ? nullptr : &first;
  for (auto* step : work) {
    keep += step->keep;
    if (step->chunk) prompt = step;
  }
  SparseRange range;
  const int block = position_ / PromptUnit;
  bool sparse = !keep && !first.paths && sparse_[block];
  bool fast = prompt && !prompt->keep && prompt->runtime.fast_[prompt->runtime.position_ / PromptUnit];
  if (sparse) {
    sparse_index_.resize(Layers / 4);
    range.end = position_ / MaxBatch * MaxBatch - SparseRecent;
    range.ready = std::min(sparse_ready_, range.end);
  }
  // Size the reusable workspace for the layers that keep all global keys.
  std::span<BF> staging;
  if (fast) {
    // Small chunks can use both heads concurrently to fill the GPU. A
    // single head is sufficient when there is little spare VRAM.
    auto& buffer = prompt->runtime.staging_buffer();
    size_t base = fast_staging_elements(cfg_.context);
    size_t need = fast_staging_elements(prompt->bucket);
    bool both = prompt->rows <= 256;
    if (buffer.size() < need) {
      buffer.resize(0);
      if (!both || available() < 2 * base * sizeof(BF) + (768ull << 20) || !buffer.try_resize(2 * base))
        buffer.resize(base);
    } else if (both && buffer.size() < 2 * need &&
               available() >= 2 * base * sizeof(BF) + (768ull << 20)) {
      buffer.try_resize(2 * base);
    }
    staging = {buffer.get(), buffer.size()};
  } else if (!packed && &buffers == buffers_.get()) {
    staging = prefill_staging(sparse ? std::max(n, 256) : n, bucket);
  }
  if (sparse && staging.empty()) {
    // Sparse batches require the compact head, even for a partial hit.
    int length = bucket - range.omitted();
    auto& buffer = staging_buffer();
    buffer.resize(staging_elements(length) + (length >= WidePrefill ? 64 * StagedPartial : 0));
    staging = {buffer.get(), buffer.size()};
  }
  Activations a{buffers.quant.get(), buffers.scales.get(), buffers.sums.get()};
  static_assert(FF >= 3 * Q + 2 * KV && FF >= Hidden && FF % 2 == 0);
  auto x = buffers.residual.get(), tmp = buffers.activations.get();
  auto q = tmp, k = q + n * Q, v = k + n * KV, gate = v + n * KV, att = gate + n * Q;
  auto swish = reinterpret_cast<BF*>(buffers.workspace.get());
  int base = 0;
  for (Step* step : work) {
    const int* pos = step->runtime.input_.get();
    embeddings(stream, net_.embed, pos + 1, x + base * Hidden, step->rows, step->media);
    rotary(stream, pos, buffers.trig.get() + base * Dim, step->rows, step->paths);
    base += step->rows;
  }
  norm(stream, x, tmp, net_.layer[0].pre_attn, n, false, true);
  quantize(stream, tmp, a, n, Hidden);
  // Bound the amount of background work already submitted when an
  // interactive request arrives. Stream priority cannot preempt a kernel.
  const auto until =
      first.interruptible ? Clock::now() + std::chrono::milliseconds(1500) : Clock::time_point{};
  for (int i = 0; i < Layers; ++i) {
    if (first.interruptible && i && i % 4 == 0 && Clock::now() < until) {
      stream.sync();
      batcher_->yield_to_peer(until);
    }
    auto& l = net_.layer[i];
    bool global = i % 4 == 3;
    // The final global layer has no downstream cache or draft feature
    // consumers. Every token contributes K/V, but only the requested
    // logit rows need attention and the feed-forward network.
    static_assert(Layers % 4 == 0 && Layers - 1 > 1 + 12 * (FeatureCount - 1));
    if (i + 1 == Layers && !keep) {
      project_cache(stream, l, a, k, v, n);
      prepare_cache(stream, k, v, input_.get(), kv_.layers[i], n);
      break;
    }
    project_heads(stream, l, a, q, k, v, gate, n);
    // Dense projections operate on the packed rows. Only the KV reads,
    // causal masks, rotary positions and feature rings are per sequence.
    bool select = global && sparse && i / 4 != 6 && i / 4 != 7;
    range.index = select ? sparse_index_.get() + i / 4 : nullptr;
    base = 0;
    for (Step* step : work) {
      auto& seq = step->runtime;
      const int* pos = seq.input_.get();
      auto cache = seq.kv_.layers[i];
      int count = step->rows;
      if (i + 1 == Layers && !step->keep) {
        // An interior chunk always ends a packed pass. Its KV is needed
        // next time, but no later layer consumes its residual or logits.
        check(step == work.back() && base > 0, "Invalid packed prompt order");
        prepare_cache(stream, k + base * KV, v + base * KV, pos, cache, count);
        n = base;
        break;
      }
      prepare(stream, q + base * Q, k + base * KV, v + base * KV, buffers.trig.get() + base * Dim, pos,
              cache, global, count);
      if (i + 1 == Layers && !packed && keep < n) {
        // Only an ordinary prompt can have 0 < keep < n. Use the absolute
        // start of its suffix so split boundaries match the full pass.
        pos += n + 1;
        q += (n - keep) * Q;
        gate += (n - keep) * Q;
        x += (n - keep) * Hidden;
        count = n = keep;
      }
      auto scratch = step == prompt ? staging : std::span<BF>{};
      attention(stream, q + base * Q, att + base * Q, pos, cache, global, count, step->bucket,
                buffers.workspace.get(), step->paths, scratch, range,
                step->keep == count && count <= MaxVerify, global && fast && step == prompt,
                step->graph && step->paths && &buffers == buffers_.get() ? &verification_ : nullptr);
      base += count;
    }
    gate_quantize(stream, att, gate, a, n, false);
    linear(stream, l.output, a, tmp, n);
    residual_quantize(stream, tmp, x, l.post_attn, l.pre_ff, a, n);
    project_mlp(stream, l, a, tmp, swish, n);
    gate_quantize(stream, tmp, swish, a, n, true);
    linear(stream, l.down, a, tmp, n);
    if (i + 1 < Layers)
      residual_quantize(stream, tmp, x, l.post_ff, net_.layer[i + 1].pre_attn, a, n);
    else
      norm(stream, tmp, x, l.post_ff, n, true, true);
    if (i % 12 == 1) {
      base = 0;
      for (Step* step : work) {
        auto& seq = step->runtime;
        if (seq.features_.get())
          save_features(stream, x + base * Hidden, seq.features_.get(), i / 12, step->rows,
                        seq.input_.get());
        base += step->rows;
      }
    }
  }
  if (sparse) sparse_ready_ = range.end;
  if (keep) {
    // A final prompt chunk needs only its last score, whereas a
    // verification tree needs all its rows. Compact them before the head.
    if (packed && keep < n) {
      int src = 0, dst = 0;
      for (const auto* step : work) {
        src += step->rows;
        if (!step->keep) continue;
        norm(stream, x + (src - step->keep) * Hidden, tmp + dst * Hidden, net_.norm, step->keep, false,
             false);
        dst += step->keep;
      }
    } else {
      norm(stream, x + (n - keep) * Hidden, tmp, net_.norm, keep, false, false);
    }
    quantize(stream, tmp, a, keep, Hidden);
    linear(stream, net_.head, a, tmp, keep);
    finish(stream, tmp, buffers.workspace.get(), keep);
  }
}
}  // namespace glimmer
