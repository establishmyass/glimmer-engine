#pragma once
#include <functional>
#include <future>
#include <mutex>
#include <random>

#include "chat.h"
#include "draft.h"
#include "media.h"
namespace glimmer {
struct Sampler {
  explicit Sampler(const Json& request);
  int next(std::span<const float> logits);
  int next_bf16(std::span<const float> logits);
  int next(const Runtime& engine, int row = -1);
  int shortlist() const {
    if (affected.size() + MaxVerify > MaxSeparate || top_k > WideShortlist) return 0;
    return top_k == 1 ? 1 : top_k <= Shortlist ? Shortlist : WideShortlist;
  }
  std::vector<int> separate(std::span<const int> guesses = {}) const;
  void observe(int token);
  void guide(draft::Proposal& proposal) const;
  bool shared = false;
  int top_k;
  float temperature, top_p, frequency, presence, repetition;
  std::mt19937_64 rng;
  std::vector<int> counts, affected;
  std::vector<std::pair<float, int>> best;

 private:
  int draw(double full_mass = 0);
  void rank_large(std::span<const float> logits);
  std::vector<unsigned> bins, keys, order;
  float adjusted(float value, int id) const;
};
struct Result {
  std::string text, reason = "length";
  Json calls = Json::array();
  int prompt = 0, cached = 0, generated = 0, internal = 0, sparse = 0, fast = 0;
  int visual = 0, visual_cached = 0, restored = 0, forked = 0;
  bool live_fork = false;
  double vision_seconds = 0;
  double queue_seconds = 0, load_seconds = 0, first_token_seconds = 0, first_text_seconds = -1;
  double setup_seconds = 0, memory_wait_seconds = 0;
  int blocks = 0, accepted = 0;
  int prompt_steps = 0, packed_prompts = 0, packed_tokens = 0, packed_steps = 0, peak_batch = 1;
  int slot = -1;
  int lookup_blocks = 0, lookup_tokens = 0;
  int repeat_blocks = 0, repeat_tokens = 0;
  int tool_blocks = 0, tool_tokens = 0;
  double draft_seconds = 0, verify_seconds = 0;
  double prompt_seconds = 0, decode_seconds = 0, total_seconds = 0;
  Json usage() const;
  Json timings() const;
  std::string stats() const;
};
struct Listener {
  std::function<bool()> cancel;
  std::function<PrefixSources()> sources;
  std::function<void()> share_point;
  std::function<void(int, int, int)> reserve;
  std::function<void(std::string_view)> emit;
  std::function<void(std::string_view, int, int)> progress;
};
struct Cancelled : std::runtime_error {
  Cancelled() : std::runtime_error("Generation stopped") {}
};
// Model weights are shared. Every generator owns its own RNG, projections,
// media features and cache, including when two requests use the same prompt.
struct AuxiliaryModels {
  using Draft = std::shared_future<std::shared_ptr<const draft::Model>>;
  std::mutex draft_lock, vision_lock;
  Draft pending;
  std::unique_ptr<vision::Model> vision;
  std::atomic<bool> has_vision{false}, has_draft{false};
  Draft load(const fs::path& root);
};
class Generator {
 public:
  Generator(Runtime& runtime, const Tokenizer& tokenizer,
            std::shared_ptr<AuxiliaryModels> shared = std::make_shared<AuxiliaryModels>())
      : engine(runtime), tok(tokenizer), models(std::move(shared)) {}
  Result run(const Json& request, bool chat, const Listener& listener = {});
  void clear() {
    engine.reset();
    clear_session();
  }
  // A resize may discard the active sequence while a shorter prompt
  // still fits in the optional RAM slot.
  void clear_session() {
    media = Features{};
    prompt_cache = {};
    if (drafter) drafter->reset();
  }
  Runtime& engine;
  const Tokenizer& tok;
  std::shared_ptr<AuxiliaryModels> models;
  std::unique_ptr<draft::Drafter> drafter;
  bool draft_failed = false;

 private:
  Features media;
  PromptCache prompt_cache;
  AuxiliaryModels::Draft pending_draft;
};
}  // namespace glimmer
