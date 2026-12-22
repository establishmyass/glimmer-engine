#pragma once
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <mutex>

#include "kernels.h"

namespace glimmer {
class Runtime;
// Slots share the large workspace. An optional small workspace lets a
// short request make progress during an already launched document chunk.
struct ForwardBuffers {
  explicit ForwardBuffers(size_t batch, size_t logits = MaxLookup);
  Buffer<int> sums;
  Buffer<int2> quant;
  Buffer<float> scales, workspace;
  Buffer<BF> residual, activations, trig;
  // Retain the optional staging area until the last prefill finishes.
  // Only the active pass can resize or use it.
  std::weak_ptr<Buffer<BF>> staging;
  Stream background;
  std::unique_ptr<ForwardBuffers> quick;
};
namespace draft {
class Drafter;
}
inline constexpr int MaxParallel = 4;

// Client threads own these descriptors until run() returns. The thread that
// wins the queue executes one GPU pass for the ready rows, then wakes the
// others to sample, verify and stream independently.
struct Step {
  Runtime& runtime;
  int rows, keep, bucket;
  const BF* media;
  const Branch* paths;
  int shortlist;
  std::span<const int> separate;
  bool decode, graph;
  draft::Drafter* proposal = nullptr;
  bool chunk = false;
  bool short_read = false, interruptible = false;
  uint64_t waiting_since = 0;
  int members = 1;
  bool done = false;
  std::exception_ptr error;
  bool packable() const {
    return !media && (decode ? keep == rows && rows <= MaxVerify : chunk || (keep == 1 && rows <= 64));
  }
  bool bulk() const { return !decode && !proposal && !media && rows >= 512; }
  bool interactive() const {
    return !media && (decode ? keep == rows && rows <= MaxVerify : keep == 1 && rows <= 256);
  }
};

class Batcher {
 public:
  void run(Step& step);
  void set_decoding(bool active);
  void set_clients(int count) { clients_ = count; }
  int decoders() const { return decoding_.load(); }
  int interactive() const { return decoders() + finishing_.load(); }
  uint64_t priority_steps() const { return priority_steps_.load(); }
  size_t ready_steps() {
    std::lock_guard guard(lock_);
    return pending_.size();
  }
  uint64_t batches() const { return batches_.load(); }
  uint64_t sequences() const { return sequences_.load(); }
  uint64_t draft_batches() const { return draft_batches_.load(); }
  uint64_t draft_sequences() const { return draft_sequences_.load(); }
  int peak() const { return peak_.load(); }
  void clear_graphs();
  size_t reserved() const { return reserved_.load(); }
  size_t shared_kv() const { return shared_kv_.load(); }

 private:
  friend class Runtime;
  std::shared_ptr<ForwardBuffers> buffers(size_t batch);
  std::weak_ptr<ForwardBuffers> buffers_;
  struct Shape {
    uint64_t revision = 0;
    int rows = 0, bucket = 0;
    bool tree = false;
    auto operator<=>(const Shape&) const = default;
  };
  using Key = std::array<Shape, MaxParallel>;
  struct Entry {
    Graph graph;
    uint64_t used = 0;
  };
  std::map<Key, Entry> graphs_;
  std::atomic<int> decoding_{0}, finishing_{0}, peak_{0}, clients_{0};
  // GPU bytes promised to active requests but not yet backed by KV pages.
  std::atomic<size_t> reserved_{0};
  std::atomic<size_t> shared_kv_{0};
  std::atomic<uint64_t> batches_{0}, sequences_{0};
  std::atomic<uint64_t> draft_batches_{0}, draft_sequences_{0};
  std::atomic<uint64_t> priority_steps_{0};
  std::mutex lock_;
  std::condition_variable changed_;
  std::deque<Step*> pending_;
  uint64_t rounds_ = 0;
  bool busy_ = false, last_prompt_ = false;
  bool bulk_ = false, large_ = false, priority_ = false;
  Clock::time_point proposals_ready_{};
  Step* next() const;
  void yield_to_peer(Clock::time_point until);
  void execute(std::span<Step*> work);
};
}  // namespace glimmer
