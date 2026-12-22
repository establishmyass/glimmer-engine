#include "batch.h"

#include <algorithm>

#include "draft.h"
#include "runtime.h"

namespace glimmer {
using namespace std::chrono_literals;

ForwardBuffers::ForwardBuffers(size_t batch, size_t logits)
    : sums(batch * FF / 256),
      quant(((batch + 7) / 8) * FF),
      scales(batch),
      residual(batch * Hidden),
      trig(batch * Dim) {
  // The attention partials, MLP and LM head do not overlap.
  size_t scores = std::min(batch, logits) * Vocab;
  activations.resize(std::max(batch * FF, scores));
  workspace.resize(std::max({size_t(MaxWarps * 16 * PartialSize), batch * FF / 2, scores}));
}

std::shared_ptr<ForwardBuffers> Batcher::buffers(size_t batch) {
  std::lock_guard guard(lock_);
  auto shared = buffers_.lock();
  if (!shared) {
    shared = std::make_shared<ForwardBuffers>(batch);
    buffers_ = shared;
  } else if (batch >= 512 && !shared->quick) {
    // The secondary workspace is optional. Prefer a resident session if
    // the remaining memory is already needed for KV page reservations.
    size_t free, total;
    GPU(cudaMemGetInfo(&free, &total));
    if (free > reserved() + (2048ull << 20)) {
      size_t rows = free > reserved() + (3072ull << 20) ? batch : 256;
      shared->quick = std::make_unique<ForwardBuffers>(rows, MaxVerify);
    }
  }
  check(shared->scales.size() == batch, "Batched runtimes must have the same batch size");
  return shared;
}

void Batcher::set_decoding(bool active) {
  decoding_.fetch_add(active ? 1 : -1);
  changed_.notify_all();
}

Step* Batcher::next() const {
  if (priority_ || pending_.empty()) return nullptr;
  if (busy_) {
    if (bulk_) {
      for (Step* s : pending_)
        if (s->interactive() && s->runtime.buffers_->quick) return s;
      if (large_ && !decoders())
        for (Step* s : pending_) {
          auto& spare = s->runtime.buffers_->quick;
          if (s->short_read && spare && size_t(s->rows) <= spare->scales.size()) return s;
        }
    }
    return nullptr;
  }
  // Give ready decodes a turn between two prompt chunks. When the front
  // request is a prompt, the next round will go back to FIFO order.
  auto* first = pending_.front();
  if (last_prompt_ || first->decode || first->chunk) {
    // A proposal is always followed by a target step. Service proposals
    // first to let those steps join the same pass as the other targets.
    for (Step* s : pending_)
      if (s->proposal) return s;
    if (last_prompt_ || first->decode)
      for (Step* s : pending_)
        if (s->decode) return s;
  }
  // With several cold prompts, let the one closest to its first reply
  // finish sooner. Return to FIFO after eight main passes so a series
  // of short prompts cannot indefinitely defer the oldest reader.
  if (pending_.size() >= 2 && first->bulk() && !decoders() && rounds_ - first->waiting_since < 8) {
    int left = first->runtime.request_end_ - first->runtime.position_;
    for (Step* other : pending_) {
      int remaining = other->runtime.request_end_ - other->runtime.position_;
      if (!other->decode && remaining > 0 && remaining < left) {
        left = remaining;
        first = other;
      }
    }
  }
  return first;
}

void Batcher::yield_to_peer(Clock::time_point until) {
  std::unique_lock guard(lock_);
  // A paused document waits only for an actual peer. Between the peer's
  // steps allow a short gap for sampling or preparing the next proposal.
  // The same deadline covers all yields in this document chunk.
  while (priority_ && Clock::now() < until) {
    if (!changed_.wait_until(guard, until, [&] { return !priority_; })) return;
    // Building the assistant's window for the very first block takes
    // longer. Stop waiting as soon as a decoder leaves the lane.
    int active = decoders();
    auto grace = active || finishing_.load() ? 32000us : 6000us;
    changed_.wait_until(guard, std::min(until, Clock::now() + grace),
                        [&] { return priority_ || decoders() < active; });
  }
}

void Batcher::run(Step& step) {
  // A final prompt pass will start streaming as soon as it returns. If a
  // long reader schedules another full chunk while that pass is waiting,
  // the second output token stalls behind it. Advertise that work early.
  struct FinalPrompt {
    std::atomic<int>& counter;
    bool active;
    ~FinalPrompt() {
      if (active) --counter;
    }
  } ending{finishing_, !step.decode && !step.proposal && step.keep > 0};
  if (ending.active) ++finishing_;
  std::unique_lock guard(lock_);
  step.waiting_since = rounds_;
  pending_.push_back(&step);
  changed_.notify_all();
  // No coalescing delay for one active decoder. When a peer is computing
  // a proposal, bound the wait even if it disconnects or stalls on output.
  // A small interior prompt chunk can use the next verification pass
  // even if the only decoder is still calculating its draft.
  const auto stop = Clock::now() + (step.proposal ? 500us : step.chunk ? 5500us : 4000us);
  const auto prompt_deadline = Clock::now() + 750us;
  for (;;) {
    if (step.done) {
      if (step.error) std::rethrow_exception(step.error);
      return;
    }
    if (next() != &step) {
      changed_.wait(guard);
      continue;
    }
    if (busy_) {
      // One high-priority step may overlap an in-flight large prompt.
      // The client owns its KV and stream. Decline another bulk pass
      // until this step is finished and batching can resume.
      priority_ = true;
      std::erase(pending_, &step);
      guard.unlock();
      std::exception_ptr error;
      try {
        if (step.proposal)
          step.proposal->single();
        else
          step.runtime.execute(step, step.runtime.buffers_->quick.get());
        ++priority_steps_;
      } catch (...) {
        error = std::current_exception();
        cudaStreamSynchronize(step.runtime.stream());
      }
      guard.lock();
      priority_ = false;
      changed_.notify_all();
      if (error) std::rethrow_exception(error);
      return;
    }
    // Short final input spans from independent tool calls can share a
    // projection. A solo request never waits for a hypothetical client.
    if (!step.decode && !step.chunk && step.packable() && Clock::now() < prompt_deadline &&
        int(pending_.size()) < std::min(clients_.load(), MaxParallel)) {
      changed_.wait_until(guard, prompt_deadline);
      continue;
    }
    auto deadline = step.proposal ? stop : std::max(stop, proposals_ready_ + 500us);
    if (Clock::now() < deadline && ((step.packable() && decoders() > (step.chunk ? 0 : 1)) ||
                                    (last_prompt_ && !step.decode && decoders()))) {
      int ready = std::count_if(pending_.begin(), pending_.end(), [](Step* s) { return s->decode; });
      if (ready < decoders()) {
        changed_.wait_until(guard, deadline);
        continue;
      }
    }
    std::array<Step*, MaxParallel> group{&step};
    size_t count = 1;
    int rows = step.rows;
    bool chunk = step.chunk;
    std::erase(pending_, &step);
    if (step.packable()) {
      int max_rows = step.proposal ? MaxParallel * BlockSize : step.runtime.config().batch;
      for (auto it = pending_.begin(); it != pending_.end() && count < group.size();) {
        auto* peer = *it;
        bool compatible = step.proposal
                              ? peer->proposal && step.proposal->weights_ == peer->proposal->weights_
                              : !peer->proposal;
        if (compatible && !(chunk && peer->chunk) && peer->packable() && rows + peer->rows <= max_rows &&
            peer->runtime.weights() == step.runtime.weights()) {
          group[count++] = peer;
          rows += peer->rows;
          chunk |= peer->chunk;
          it = pending_.erase(it);
        } else {
          ++it;
        }
      }
    }
    busy_ = true;
    ++rounds_;
    bulk_ = count == 1 && step.bulk();
    large_ = bulk_ && step.bucket >= 32768;
    step.interruptible = bulk_ && step.runtime.buffers_->quick;
    last_prompt_ = !step.decode && count == 1;
    guard.unlock();
    auto work = std::span(group).first(count);
    std::exception_ptr error;
    try {
      execute(work);
    } catch (...) {
      error = std::current_exception();
      for (auto* item : work) cudaStreamSynchronize(item->runtime.stream());
    }
    guard.lock();
    if (step.proposal) proposals_ready_ = Clock::now();
    for (auto* item : work) {
      item->error = error;
      item->done = true;
    }
    busy_ = false;
    changed_.notify_all();
  }
}

void Batcher::clear_graphs() {
  // Server control operations run exclusively after all active requests.
  graphs_.clear();
}

void Batcher::execute(std::span<Step*> work) {
  if (work.size() == 1) {
    if (work.front()->proposal) return work.front()->proposal->single();
    return work.front()->runtime.execute(*work.front());
  }
  // Keep graph keys stable across arrival orders. The one interior
  // prompt chunk goes last so the last layer can drop its unscored rows.
  std::sort(work.begin(), work.end(), [](auto* a, auto* b) {
    if (a->chunk != b->chunk) return !a->chunk;
    return a->runtime.revision_ < b->runtime.revision_;
  });
  Runtime& leader = work.front()->runtime;
  Key key{};
  int rows = 0;
  bool capture = true;
  for (size_t i = 0; i < work.size(); ++i) {
    Step& step = *work[i];
    // The preceding path compaction and input upload use each sequence's
    // own stream. They must finish before the shared forward pass.
    if (i) step.runtime.sync();
    // Buckets 0 and 1 are reserved for the two draft graph shapes.
    key[i] = {step.proposal ? step.proposal->id_ : step.runtime.revision_, step.rows, step.bucket,
              bool(step.paths)};
    rows += step.rows;
    capture &= step.graph;
  }
  auto* proposal = work.front()->proposal;
  auto forward = [&] {
    if (proposal)
      proposal->forward(work);
    else
      leader.forward(rows, work, leader.s_, *leader.buffers_);
  };
  if (capture) {
    // An allocation, feature-ring or cache pointer change gets a new
    // revision. Never replay a graph with pointers to a retired slot.
    if (graphs_.size() >= 24 && !graphs_.contains(key)) {
      auto oldest = std::min_element(graphs_.begin(), graphs_.end(), [](const auto& a, const auto& b) {
        return a.second.used < b.second.used;
      });
      graphs_.erase(oldest);
    }
    auto& entry = graphs_[key];
    entry.used = batches_.load() + draft_batches_.load();
    if (!entry.graph.exec) entry.graph.capture(leader.stream(), forward);
    GPU(cudaGraphLaunch(entry.graph.exec, leader.stream()));
  } else {
    forward();
  }
  GPU(cudaGetLastError());
  if (proposal) {
    // Score downloads resume on the individual sequence streams.
    leader.sync();
    ++draft_batches_;
    draft_sequences_ += work.size();
    return;
  }
  int first = 0;
  for (auto* item : work) {
    auto& r = item->runtime;
    float* scores = leader.buffers_->workspace.get() + first * Vocab;
    r.collect(*item, leader.stream(), scores, r.buffers_->activations.get());
    first += item->keep;
    item->members = work.size();
    if (item->decode) {
      ++r.packed_steps_;
      r.peak_batch_ = std::max(r.peak_batch_, item->members);
    }
  }
  leader.sync();
  ++batches_;
  sequences_ += work.size();
  peak_ = std::max(peak_.load(), int(work.size()));
}
}  // namespace glimmer
