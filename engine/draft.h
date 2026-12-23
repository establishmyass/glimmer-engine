#pragma once
#include "runtime.h"
namespace glimmer {
namespace draft {
constexpr int Depth = 5, Groups = Hidden / 16, Coeff = Groups * 4, KVWidth = 8 * Dim, Rank = 256;
constexpr int Mask = 201818, Top = 16;
constexpr int AttentionFloats = 16 * BlockSize * Heads * PartialSize;
void attend(cudaStream_t s, const BF* q, const BF* k, const BF* v, const BF* cache, BF* out, int pos,
            float* partial);
struct Conv {
  const BF *base, *project;
};
struct Layer {
  const BF *first, *second, *qnorm, *knorm;
  Matrix q, k, v, o, gate, up, down;
  Conv attention, mlp;
};
struct Model {
  Weights store;
  Matrix fc;
  const BF *hidden_norm, *final_norm, *selector, *prev, *next;
  std::array<Layer, Depth> layers;
  explicit Model(const fs::path&, bool inspect = false);
};
struct Candidate {
  float score;
  int id;
};
struct Proposal {
  Candidate candidates[BlockSize][Top];
  // transition[depth][predecessor rank][successor rank] includes the
  // successor unary score. At depth one the only predecessor is the anchor.
  float transition[BlockSize][Top][Top];
};
float verification_ms(int position, int width);
struct Tree {
  int ids[MaxVerify], parent[MaxVerify];
  Branch paths[MaxVerify]{};
  float first_four = 0, first_eight = 0, first_sixteen = 0;
  Tree(const Proposal& p, int anchor, int width, int max_depth, float temperature);
  int preferred_width(int position, int width, bool greedy) const;
  int child(int row, int token, int width) const;
};
// A long exact match can bypass the assistant. Its continuation still
// passes through all target layers and the normal sampling loop.
class PromptLookup {
  std::vector<int> index_, links_;
  static constexpr int Edit = 8;
  int next_ = -1, position_ = 0, width_ = 0, misses_ = 0;
  bool complete_ = false;
  int source_ = 0, target_ = 0, from_[Edit]{}, to_[Edit]{};
  int guesses_[MaxLookup]{}, cursor_[MaxLookup + 1]{};
  void learn(std::span<const int> prompt, std::span<const int> history, int start);
  static unsigned hash(std::span<const int> before, int anchor);

 public:
  static constexpr int Match = 12;
  std::span<const int> find(std::span<const int> prompt, std::span<const int> history, int anchor,
                            int limit);
  void observe(int matched) {
    if (matched < 8) ++misses_;
    complete_ = matched == width_;
    next_ = source_ ? cursor_[matched] : next_ + matched;
    position_ += matched;
  }
};
class Drafter {
  friend class glimmer::Batcher;
  inline static std::atomic<uint64_t> next_id_{1};
  const uint64_t id_ = next_id_++;
  Runtime& target_;
  std::shared_ptr<const Model> weights_;
  const Model& model_;
  Buffer<BF> cache_, encoded_, x_, work_, coef_, input_, q_, k_, v_, attention_, gate_, up_, projection_,
      logits_;
  Buffer<Candidate> candidates_;
  Buffer<Proposal> device_;
  Buffer<int2> state_{1};
  PinnedBuffer<int2> host_state_{1};
  PinnedBuffer<Proposal> host_proposal_{1};
  Graph proposals_[2];
  int first_ = 0, committed_ = 0;
  void append(int start, int n, bool bulk);
  void single();
  void forward(std::span<Step*> work);

 public:
  explicit Drafter(Runtime& target);
  Drafter(Runtime& target, std::shared_ptr<const Model> model);
  void reset() { first_ = committed_ = 0; }
  // Keep every projected row that is still in the common prefix.
  // propose() reconstructs either missing edge from the target features.
  void reuse(int common) {
    if (common <= first_)
      reset();
    else if (common < committed_)
      committed_ = common;
  }
  Proposal propose(int anchor);
};
}  // namespace draft
}  // namespace glimmer
