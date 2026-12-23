#include "generation.h"

#include "gguf.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <sstream>

#include "repetition.h"
namespace glimmer {
namespace {
template <typename T>
T option(const Json& req, std::string_view key, T fallback) {
  return req.contains(key) && !req.at(key).is_null() ? req.at(key).get<T>() : fallback;
}
// Generate one noise value per (position key, token). SplitMix64's
// permutation gives the same variate for a candidate wherever it appears
// in a proposal or a target row. Midpoints keep both logarithms finite.
double gumbel(uint64_t key, int token) {
  uint64_t x = key + 0x9e3779b97f4a7c15ULL * (uint64_t(token) + 1);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  x ^= x >> 31;
  double u = (double(x >> 12) + 0.5) * 0x1p-52;
  return -std::log(-std::log(u));
}
struct Emitter {
  std::vector<std::string> stops;
  std::string pending;
  Clock::time_point start = Clock::now();
  const Listener& sink;
  Result& result;
  Emitter(const Json& req, const Listener& listener, Result& r) : sink(listener), result(r) {
    if (req.contains("stop") && !req.at("stop").is_null()) {
      const auto& v = req.at("stop");
      stops = v.is_string() ? std::vector{v.as_string()} : v.get<std::vector<std::string>>();
      check(stops.size() <= 32, "Too many stop sequences");
      for (auto& s : stops)
        check(!s.empty() && s.size() <= 1024, "Stop sequences must contain 1 to 1024 bytes");
    }
  }
  bool add(std::string_view bytes, bool last = false) {
    pending += bytes;
    size_t cut = pending.size(), keep = 0;
    for (auto& s : stops) {
      cut = std::min(cut, pending.find(s));
      if (last) continue;
      size_t n = std::min(s.size() - 1, pending.size());
      for (; n > keep; --n) {
        if (pending.compare(pending.size() - n, n, s, 0, n) == 0) {
          keep = n;
          break;
        }
      }
    }
    bool stopped = cut != pending.size();
    if (!stopped && !last) cut = utf8_prefix(std::string_view(pending).substr(0, pending.size() - keep));
    if (cut) {
      auto part = std::string_view(pending).substr(0, cut);
      if (result.first_text_seconds < 0) result.first_text_seconds = seconds(start);
      result.text += part;
      if (sink.emit) sink.emit(part);
      pending.erase(0, cut);
    }
    if (stopped) pending.clear();
    return stopped;
  }
};
double rate(int count, double seconds) {
  return count > 0 && seconds > 0 ? count / seconds : 0.;
}
int proposal_width(int position, int room, bool greedy, int active) {
  // At long contexts each additional branch must rescan the whole
  // prefix. The benefit of sharing weights with other clients moves
  // the crossover to shorter contexts as the batch grows.
  if (active >= 2) {
    int crossover = active >= 4 ? 114688 : active == 3 ? 163840 : 196608;
    if (position >= crossover) return std::min(8, room);
  }
  // On the 4090 a short 32-row verification costs only slightly more
  // than 16 rows. As attention grows, the extra branches stop paying off.
  if (active < 3 && room >= MaxVerify && position < (greedy ? 65536 : 32768)) return MaxVerify;
  if (room >= BlockSize) return BlockSize;
  return std::min(8, room);
}
}  // namespace
Sampler::Sampler(const Json& req)
    : top_k(option(req, "top_k", 64)),
      temperature(option(req, "temperature", 1.f)),
      top_p(option(req, "top_p", .95f)),
      frequency(option(req, "frequency_penalty", 0.f)),
      presence(option(req, "presence_penalty", 0.f)),
      repetition(option(req, "repetition_penalty", 1.f)),
      rng(option(req, "seed", int64_t(Clock::now().time_since_epoch().count()))) {
  check(temperature >= 0 && temperature <= 5, "temperature must be between 0 and 5");
  check(top_k >= 0 && top_k <= Vocab, "top_k out of bounds");
  check(top_p > 0 && top_p <= 1, "top_p must be in (0,1]");
  check(std::abs(frequency) <= 2 && std::abs(presence) <= 2,
        "frequency_penalty and presence_penalty must be between -2 and 2");
  check(repetition > 0 && repetition <= 4, "repetition_penalty must be in (0,4]");
  auto method = option(req, "sampler", std::string("auto"));
  check(method == "auto" || method == "cdf" || method == "gumbel",
        "sampler must be auto, cdf or gumbel");
  // Retain the original inverse-CDF sequence for existing seeded clients.
  bool seeded = req.contains("seed") && !req.at("seed").is_null();
  shared = method == "gumbel" || (method == "auto" && !seeded);
  if (!top_k) top_k = Vocab;
  if (temperature == 0) top_k = 1;
  if (frequency || presence || repetition != 1) counts.resize(Vocab);
  best.reserve(top_k);
}
void Sampler::observe(int id) {
  if (!counts.empty() && id >= 0 && id < Bos && counts[id]++ == 0) affected.push_back(id);
}
std::vector<int> Sampler::separate(std::span<const int> guesses) const {
  if (counts.empty() || !shortlist()) return {};
  auto ids = affected;
  for (int id : guesses) {
    if (id >= 0 && id < Bos && !counts[id] &&
        std::find(ids.begin() + affected.size(), ids.end(), id) == ids.end())
      ids.push_back(id);
  }
  return ids;
}
float Sampler::adjusted(float v, int id) const {
  if (!counts.empty() && counts[id])
    return (v > 0 ? v / repetition : v * repetition) - presence - frequency * counts[id];
  return v;
}
void Sampler::guide(draft::Proposal& p) const {
  if (!shared || top_k == 1) return;
  // Preview the position keys without consuming any target RNG state. A
  // rejected suffix sees the same keys in the next verification round.
  auto preview = rng;
  for (int t = 1; t < BlockSize; ++t) {
    uint64_t key = preview();
    float noise[draft::Top];
    for (int i = 0; i < draft::Top; ++i)
      noise[i] = .75f * temperature * gumbel(key, p.candidates[t][i].id);
    for (int r = 0; r < (t == 1 ? 1 : draft::Top); ++r)
      for (int i = 0; i < draft::Top; ++i) p.transition[t][r][i] += noise[i];
  }
}
// Large top-k and unrestricted sampling need a ranking of the vocabulary.
// BF16 scores occupy the high half of each float, so one counting pass is
// sufficient. Penalties may require the low half as well. Stable passes
// preserve the original ascending token ID order for equal scores.
void Sampler::rank_large(std::span<const float> logits) {
  constexpr unsigned Radix = 1u << 16;
  keys.resize(Vocab);
  bins.assign(Radix * 2, 0);
  unsigned* high = bins.data() + Radix;
  unsigned low_bits = 0;
  for (int id = 0; id < Vocab; ++id) {
    float v = adjusted(logits[id], id);
    auto bits = std::bit_cast<unsigned>(v == 0 ? 0.f : v);
    low_bits |= bits;
    unsigned key = bits >> 31 ? bits : bits ^ 0x7fffffff;
    keys[id] = key;
    ++high[key >> 16];
  }
  bool precise = low_bits & 0xffff;
  if (precise) {
    order.resize(Vocab);
    for (auto key : keys) ++bins[key & 0xffff];
    std::exclusive_scan(bins.begin(), bins.begin() + Radix, bins.begin(), 0u);
    for (int id = 0; id < Vocab; ++id) order[bins[keys[id] & 0xffff]++] = id;
  }
  std::exclusive_scan(high, high + Radix, high, 0u);
  best.resize(top_k);
  for (int j = 0; j < Vocab; ++j) {
    int id = precise ? int(order[j]) : j;
    int pos = high[keys[id] >> 16]++;
    if (pos < top_k) best[pos] = {adjusted(logits[id], id), -id};
  }
}
int Sampler::next(std::span<const float> logits) {
  check(logits.size() == Vocab, "Expected one row of vocabulary scores");
  using Candidate = std::pair<float, int>;
  best.clear();
  if (top_k >= 1024) {
    rank_large(logits);
    return draw();
  }
  if (top_k == 1 && counts.empty()) {
    auto it = std::max_element(logits.begin(), logits.end());
    check(std::isfinite(*it), "Nonfinite model output");
    return it - logits.begin();
  }
  for (int id = 0; id < Vocab; ++id) {
    float v = adjusted(logits[id], id);
    if (int(best.size()) == top_k && v <= best.front().first) continue;
    Candidate item(v, -id);
    if (int(best.size()) == top_k) {
      std::pop_heap(best.begin(), best.end(), std::greater<Candidate>());
      best.pop_back();
    }
    best.push_back(item);
    std::push_heap(best.begin(), best.end(), std::greater<Candidate>());
  }
  std::sort_heap(best.begin(), best.end(), std::greater<Candidate>());
  return draw();
}
// All unmodified target logits are BF16, promoted to float by finish().
// Count equal scores once, merge in the sparse full-precision penalties,
// and only order token IDs down through the score containing the nucleus.
int Sampler::next_bf16(std::span<const float> logits) {
  check(logits.size() == Vocab, "Expected one row of vocabulary scores");
  if (top_k <= WideShortlist || affected.size() > 8192 || (top_p == 1 && top_k > 8192))
    return next(logits);
  constexpr int Radix = 1 << 16;
  auto bin = [](float value) {
    unsigned bits = std::bit_cast<unsigned>(value) >> 16;
    return bits >= 0x8000 ? bits : bits ^ 0x7fffu;
  };
  auto score = [](unsigned i) { return std::bit_cast<float>((i >= 0x8000 ? i : i ^ 0x7fffu) << 16); };
  bins.assign(Radix, 0);
  for (float v : logits) ++bins[bin(v)];
  std::vector<float> changed;
  changed.reserve(affected.size());
  for (int id : affected) {
    --bins[bin(logits[id])];
    changed.push_back(adjusted(logits[id], id));
  }
  std::sort(changed.begin(), changed.end(), std::greater<>());
  struct Run {
    double cumulative;
    float value;
  };
  std::vector<Run> runs;
  runs.reserve(1024);
  double mass = 0;
  float peak = 0;
  int left = top_k;
  unsigned i = 0;
  size_t j = 0;
  while (left) {
    while (i < Radix && !bins[i]) ++i;
    bool penalty = j < changed.size() && (i == Radix || changed[j] > score(i));
    float v = penalty ? changed[j++] : score(i);
    int count = penalty ? 1 : std::min(left, int(bins[i++]));
    if (left == top_k) {
      check(std::isfinite(v), "Nonfinite model output");
      peak = v;
    }
    float weight = std::exp((v - peak) / temperature);
    // Match draw() even for tiny tail weights. In the common leading
    // range, all terms are multiples of 2^-35 and the sum fits in 53 bits.
    if (weight >= 0x1p-12f)
      mass += double(weight) * count;
    else
      for (int k = 0; k < count; ++k) mass += weight;
    runs.push_back({mass, v});
    left -= count;
  }
  check(std::isfinite(mass), "Nonfinite model output");
  auto end = std::lower_bound(runs.begin(), runs.end(), mass * top_p,
                              [](const Run& run, double goal) { return run.cumulative < goal; });
  float threshold = end->value;
  best.clear();
  for (int id = 0; id < Vocab; ++id)
    if (logits[id] >= threshold && (counts.empty() || !counts[id])) best.emplace_back(logits[id], -id);
  for (int id : affected) {
    float v = adjusted(logits[id], id);
    if (v >= threshold) best.emplace_back(v, -id);
  }
  if (best.size() > 8192) return next(logits);
  std::sort(best.begin(), best.end(), std::greater<>());
  if (int(best.size()) > top_k) best.resize(top_k);
  return draw(mass);
}
int Sampler::next(const Runtime& engine, int row) {
  if (!engine.has_choices()) return next_bf16(engine.logits(row));
  auto values = engine.choices(row);
  best.clear();
  for (auto& v : values.first(top_k)) best.emplace_back(v.score, -v.id);
  auto extra = engine.separate(row);
  if (!extra.empty()) {
    for (auto& v : extra) best.emplace_back(adjusted(v.score, v.id), -v.id);
    std::partial_sort(best.begin(), best.begin() + top_k, best.end(), std::greater<>());
    best.resize(top_k);
  }
  return draw();
}
int Sampler::draw(double full_mass) {
  float peak = best.front().first;
  check(std::isfinite(peak), "Nonfinite model output");
  if (top_k == 1) return -best[0].second;
  double mass = 0;
  float previous = peak, value = 1.f;
  for (auto& [weight, id] : best) {
    if (weight != previous) {
      previous = weight;
      value = std::exp((weight - peak) / temperature);
    }
    mass += weight = value;
  }
  size_t n = 0;
  if (full_mass) mass = full_mass;
  double cutoff = 0;
  do {
    cutoff += best[n++].first;
  } while (n < best.size() && cutoff < mass * top_p);
  if (shared) {
    // Maximize log(weight) + Gumbel only over the surviving top-k/top-p
    // nucleus. The assistant never supplies any of these target weights.
    uint64_t key = rng();
    int id = -best.front().second;
    double high = -INFINITY;
    for (size_t i = 0; i < n; ++i) {
      double score = std::log(double(best[i].first)) + gumbel(key, -best[i].second);
      if (score > high) {
        high = score;
        id = -best[i].second;
      }
    }
    return id;
  }
  double point = std::generate_canonical<double, 53>(rng) * cutoff;
  for (size_t i = 0; i + 1 < n; ++i) {
    point -= best[i].first;
    if (point < 0) return -best[i].second;
  }
  return -best[n - 1].second;
}
Json Result::usage() const {
  return Json{{"prompt_tokens", prompt},
              {"completion_tokens", generated},
              {"total_tokens", prompt + generated},
              {"prompt_tokens_details", Json{{"cached_tokens", cached},
                                             {"visual_tokens", visual},
                                             {"cached_visual_tokens", visual_cached}}},
              {"completion_tokens_details", Json{{"reasoning_tokens", internal}}}};
}
Json Result::timings() const {
  double prior = queue_seconds + load_seconds + setup_seconds;
  return Json{{"queue_ms", queue_seconds * 1000},
              {"memory_wait_ms", memory_wait_seconds * 1000},
              {"setup_ms", setup_seconds * 1000},
              {"load_ms", load_seconds * 1000},
              {"first_token_ms", (prior + first_token_seconds) * 1000},
              {"first_text_ms",
               first_text_seconds < 0 ? Json(nullptr) : Json((prior + first_text_seconds) * 1000)},
              {"elapsed_ms", (prior + total_seconds) * 1000},
              {"vision_ms", vision_seconds * 1000},
              {"prompt_ms", prompt_seconds * 1000},
              {"prompt_steps", prompt_steps},
              {"batched_prompt_steps", packed_prompts},
              {"batched_prompt_tokens", packed_tokens},
              {"sparse_prefill_tokens", sparse},
              {"fast_prefill_tokens", fast},
              {"ram_cache_tokens", restored},
              {"forked_tokens", forked},
              {"live_fork", live_fork},
              {"decode_ms", decode_seconds * 1000},
              {"total_ms", total_seconds * 1000},
              {"prompt_tokens_per_second", rate(prompt - cached, prompt_seconds)},
              {"tokens_per_second", rate(generated - 1, decode_seconds)},
              {"draft_blocks", blocks},
              {"batched_steps", packed_steps},
              {"peak_batch", peak_batch},
              {"slot", slot},
              {"lookup_blocks", lookup_blocks},
              {"lookup_tokens", lookup_tokens},
              {"repeat_blocks", repeat_blocks},
              {"repeat_tokens", repeat_tokens},
              {"tool_draft_blocks", tool_blocks},
              {"tool_draft_tokens", tool_tokens},
              {"tokens_per_block", blocks ? double(accepted) / blocks : 0.0},
              {"draft_ms", draft_seconds * 1000},
              {"verify_ms", verify_seconds * 1000}};
}
std::string Result::stats() const {
  std::ostringstream s;
  s << std::fixed << std::setprecision(1) << prompt << " prompt (" << cached << " cached, "
    << rate(prompt - cached, prompt_seconds) << " tok/s), " << generated << " generated (" << internal
    << " reasoning, " << rate(generated - 1, decode_seconds) << " tok/s), " << total_seconds << " s, "
    << reason;
  if (blocks) s << ", " << double(accepted) / blocks << " tok/block";
  if (restored) s << ", " << restored << " restored from RAM";
  if (forked) s << ", " << forked << " from shared prompt";
  if (sparse) s << ", " << sparse << " sparse prompt positions (experimental)";
  if (fast) s << ", " << fast << " mixed-precision prompt positions";
  const double prior = queue_seconds + load_seconds + setup_seconds;
  s << ", first token " << 1000 * (prior + first_token_seconds) << " ms";
  if (first_text_seconds >= 0) s << ", first text " << 1000 * (prior + first_text_seconds) << " ms";
  if (!calls.empty()) s << ", tool ready " << 1000 * (prior + total_seconds) << " ms";
  return s.str();
}
AuxiliaryModels::Draft AuxiliaryModels::load(const fs::path& root) {
  std::lock_guard guard(draft_lock);
  if (!pending.valid()) {
    pending = std::async(std::launch::async, [root]() -> std::shared_ptr<const draft::Model> {
      return std::make_shared<draft::Model>(root);
    });
    has_draft = true;
  }
  return pending;
}

Result Generator::run(const Json& req, bool chat, const Listener& sink) {
  auto start = Clock::now();
  Result r;
  Sampler sampler(req);
  Emitter emitter(req, sink, r);
  emitter.start = start;
  auto cancelled = [&] {
    if (sink.cancel && sink.cancel()) throw Cancelled();
  };
  auto progress = [&](std::string_view label, int n, int total) {
    if (sink.progress) sink.progress(label, n, total);
  };
  check(option(req, "n", 1) == 1, "Use n=1 and send independent requests for multiple responses");
  int wanted = option(req, "max_completion_tokens", option(req, "max_tokens", 4096));
  check(wanted > 0 && wanted <= MaxContext, "max_tokens must be in [1,1048576]");
  bool direct = chat && option(req, "direct", false);
  Tokens ids;
  if (chat) {
    ids = chat_input(req, tok, &prompt_cache);
    if (std::find(ids.begin(), ids.end(), Patch) != ids.end() ||
        std::find(ids.begin(), ids.end(), 200091) != ids.end()) {
      auto started = Clock::now();
      {
        std::lock_guard guard(models->vision_lock);
        try {
          check(!engine.config().vision_root.empty(),
                "Vision projector not found. Download mmproj with ./download.sh gguf-vision or pass --mmproj FILE.");
          insert_media(media, models->vision, engine.config().vision_root, engine.stream(), req, tok, ids,
                       engine.config().context, sink);
        } catch (...) {
          // A cancellation can leave a usable encoder after its weights
          // have been loaded but before the image features are complete.
          models->has_vision = bool(models->vision);
          throw;
        }
        models->has_vision = bool(models->vision);
      }
      r.visual = media.count;
      r.visual_cached = media.committed ? media.count : 0;
      r.vision_seconds = seconds(started);
    } else
      media = Features{};
  } else {
    media = Features{};
    const auto& prompt = req.at("prompt");
    if (prompt.is_array()) {
      prompt_cache = {};
      ids = prompt.get<Tokens>();
    } else {
      auto& text = prompt.as_string();
      ids = prompt_cache.encode(tok, text, !text.starts_with(tok.piece(Bos)));
    }
    check(!ids.empty(), "Expected a prompt");
    for (int id : ids) check(id >= 0 && id < Vocab, "Prompt contains invalid token ID");
  }
  r.prompt = ids.size();
  if (r.prompt >= engine.config().context) {
    std::string remedy = r.prompt < MaxContext ? "Select 1M under Engine or use --context 1M."
                                               : "Shorten the input to leave room for the reply.";
    throw std::runtime_error("Prompt has " + std::to_string(r.prompt) + " tokens in a " +
                             std::to_string(engine.config().context) + "-token window. " + remedy);
  }
  wanted = std::min(wanted, engine.config().context - r.prompt);
  Turn turn(chat, request_tools(req));
  if (direct) turn.accept(Message, {});
  cancelled();
  auto& cfg = engine.config();
  bool sparse = option(req, "sparse_prefill", cfg.sparse_prefill);
  bool fast = option(req, "fast_prefill", cfg.fast_prefill);
  auto mode = option(req, "draft", cfg.draft);
  check(mode == "off" || mode == "on" || mode == "auto", "draft must be auto, on or off");
  int nodes = option(req, "draft_nodes", 0);
  check(nodes == 0 || nodes == 4 || nodes == 8 || nodes == BlockSize || nodes == MaxVerify,
        "draft_nodes must be 0, 4, 8, 16 or 32");
  if (mode == "on") {
    check(cfg.draft != "off", "This server was started with --draft off");
    check(cfg.batch >= BlockSize, "DFlash-2 requires --batch of at least 16");
  }
  bool spec =
      mode != "off" && cfg.draft != "off" && cfg.batch >= BlockSize && wanted >= (mode == "on" ? 4 : 8);
  auto draft_error = [&](const std::exception& e) {
    // The optional assistant may be missing or incompatible. All target
    // work stays on the inference thread and errors there still propagate.
    auto rc = cudaGetLastError();
    if (mode == "on" || (rc != cudaSuccess && rc != cudaErrorMemoryAllocation)) throw;
    draft_failed = true;
    spec = false;
    std::cerr << "DFlash-2 disabled for this load. " << e.what() << "\n";
  };
  // Even a one-token answer or an individual draft=off request can precede
  // a long continuation. Retain the feature ring so enabling speculation on
  // the next turn never invalidates a fully reusable prefix.
  bool retain = !engine.features() && cfg.draft != "off" && cfg.batch >= BlockSize;
  if ((spec || retain) && !drafter && !pending_draft.valid() && (mode == "on" || !draft_failed)) {
    bool present = has_draft_checkpoint(cfg.draft_root);
    if (spec && mode == "on")
      check(present, is_gguf_target(cfg.root)
                         ? "Install the DFlash-2 GGUF with ./download.sh gguf-assistant or pass --draft-model FILE"
                         : "Install the optional assistant with ./download.sh assistant");
    if (present &&
        ((spec && mode == "on") || models->has_draft || engine.memory().free > (2600ull << 20))) {
      if (spec) progress("draft", 0, 1);
      try {
        engine.enable_features();
        if (spec) {
          // Transfer assistant weights in parallel with prompt processing.
          // Only the main thread accesses decoder state and the CUDA graph.
          pending_draft = models->load(cfg.draft_root);
        }
      } catch (const std::exception& e) {
        draft_error(e);
      }
    }
  }
  auto finish_load = [&](bool wait) {
    if (!pending_draft.valid() ||
        (!wait && pending_draft.wait_for(std::chrono::seconds(0)) != std::future_status::ready))
      return;
    try {
      auto ready = std::exchange(pending_draft, {});
      drafter = std::make_unique<draft::Drafter>(engine, ready.get());
      draft_failed = false;
    } catch (const std::exception& e) {
      draft_error(e);
    }
  };
  if (spec) finish_load(mode == "on");
  spec = spec && (bool(drafter) || pending_draft.valid());
  // A verification tree can temporarily extend beyond the last output.
  auto sources = sink.sources ? sink.sources() : PrefixSources{};
  double admission = 0;
  if (sink.reserve) {
    sources.reserve = [&](int prefix) {
      auto start = Clock::now();
      sink.reserve(prefix, r.prompt, std::min(cfg.context, r.prompt + wanted + MaxVerify));
      admission = seconds(start);
    };
  }
  auto begin = Clock::now();
  const int shortlist = sampler.shortlist();
  r.cached = engine.reuse(ids, media.committed, shortlist, sparse, chat, fast, std::move(sources));
  if (engine.forked()) r.forked = r.cached;
  r.sparse = engine.sparse_prompt_tokens();
  r.fast = engine.fast_prompt_tokens();
  if (engine.restored_from_ram()) {
    r.restored = r.cached;
    // A different document has different assistant projections even at
    // the same position. Rebuild them from the restored feature ring.
    if (drafter) drafter->reset();
  }
  if (drafter) drafter->reuse(r.cached);
  media.committed = media.count > 0;
  progress("prompt", r.cached, r.prompt);
  for (int i = r.cached; i < r.prompt;) {
    cancelled();
    int n = engine.prompt_batch(r.prompt - i, r.packed_tokens, r.cached);
    // Retain enough raw scores for a repeat with different sampling options.
    engine.step(std::span(ids).subspan(i, n), i + n == r.prompt, media.data.get(), media.count,
                shortlist ? WideShortlist : 0);
    ++r.prompt_steps;
    if (engine.last_batch() > 1) {
      ++r.packed_prompts;
      r.packed_tokens += n;
    }
    r.peak_batch = std::max(r.peak_batch, engine.last_batch());
    i += n;
    progress("prompt", i, r.prompt);
  }
  if (r.cached < r.prompt) engine.remember_prompt();
  r.prompt_seconds = seconds(begin) - admission;
  auto decode = Clock::now();
  engine.decoding(true);
  struct EndDecode {
    Runtime& engine;
    ~EndDecode() { engine.decoding(false); }
  } end_decode{engine};
  progress("generate", 0, wanted);
  auto emit = [&](int id) {
    sampler.observe(id);
    ++r.generated;
    auto bytes = turn.accept(id, tok.piece(id));
    if ((!bytes.empty() && emitter.add(bytes)) || turn.done) {
      r.reason = turn.calls.empty() ? "stop" : "tool_calls";
      return true;
    }
    if (r.generated % 16 == 0) progress("generate", r.generated, wanted);
    return r.generated >= wanted;
  };
  // A proposal is just a guess. Draw exactly once per position from the
  // target distribution, including all penalties and the user's RNG. Each
  // match makes the following target row usable. On a miss discard the
  // rest of the block and reuse the sampled token as the next anchor.
  int anchor = sampler.next(engine);
  r.first_token_seconds = seconds(start);
  int recent = 0, rounds = 0, resume = 0;
  float equivalent = 0;
  bool was_answering = turn.answering();
  draft::PromptLookup lookup;
  Repetition repetition;
  bool protect = r.prompt >= 8192 && wanted > 1536;
  while (!emit(anchor)) {
    cancelled();
    if (!was_answering && turn.answering()) {
      resume = 0;
      rounds = recent = 0;
      equivalent = 0;
    }
    was_answering = turn.answering();
    // Pause only between committed steps, never inside a speculative tree.
    if (sink.share_point) sink.share_point();
    int left = wanted - r.generated;
    // Only long answers can evict the prompt. Wait for substantial output
    // so short answers do not reserve snapshot memory or pay the copy cost.
    if (protect && r.generated >= 1536) {
      engine.protect_prompt();
      protect = false;
    }
    if (spec && !drafter) finish_load(false);
    if (!spec || !drafter || left < 3 || r.generated < resume) {
      engine.step({&anchor, 1}, 1, nullptr, 0, sampler.shortlist(), {}, sampler.separate());
      anchor = sampler.next(engine);
      continue;
    }
    int pos = engine.position();
    auto begin_draft = Clock::now();
    std::optional<draft::Tree> tree;
    std::span<const Branch> paths;
    std::span<const int> candidates;
    Tokens tool_guess;
    bool repeated = false;
    if (mode == "auto" && !nodes) {
      int budget = std::min(cfg.batch, left);
      if (!sampler.shortlist() || sampler.affected.size() + MaxLookup > MaxSeparate)
        budget = std::min(budget, MaxVerify);
      if (r.generated >= draft::PromptLookup::Match)
        candidates = lookup.find(ids, engine.tokens(), anchor, budget);
      if (candidates.empty()) {
        tool_guess = turn.tool_proposal(tok, req, anchor, std::min(budget, 64));
        candidates = tool_guess;
      }
      if (candidates.empty()) {
        candidates = repetition.propose(tok, engine.tokens().subspan(r.prompt), anchor, budget, pos);
        repeated = !candidates.empty();
      }
    }
    if (candidates.empty()) {
      int room = std::min(cfg.batch, cfg.context - pos);
      int active = engine.batcher() ? engine.batcher()->decoders() : 1;
      int width = nodes ? std::min(nodes, room) : proposal_width(pos, room, sampler.top_k == 1, active);
      auto p = drafter->propose(anchor);
      sampler.guide(p);
      tree.emplace(p, anchor, width, std::min(BlockSize - 1, left), sampler.top_k == 1 ? 1.5f : 1.6f);
      if (!nodes) width = tree->preferred_width(pos, width, sampler.top_k == 1);
      paths = std::span(tree->paths).first(width);
      candidates = std::span(tree->ids).first(width);
    }
    r.draft_seconds += seconds(begin_draft);
    cancelled();
    auto before = Clock::now();
    int width = candidates.size();
    engine.step(candidates, width, nullptr, 0, sampler.shortlist(), paths, sampler.separate(candidates));
    ++r.blocks;
    int row = 0;
    bool stop = false;
    try {
      for (;;) {
        anchor = sampler.next(engine, row);
        int child = tree ? tree->child(row, anchor, width)
                         : (row + 1 < width && candidates[row + 1] == anchor ? row + 1 : -1);
        if (child < 0) break;
        row = child;
        if (emit(anchor)) {
          stop = true;
          break;
        }
      }
      if (tree)
        engine.commit(paths[row]);
      else
        engine.rewind(pos + row + 1);
    } catch (...) {
      engine.rewind(pos);
      throw;
    }
    int matched = tree ? paths[row].depth + 1 : row + 1;
    r.verify_seconds += seconds(before);
    // A final matched token can terminate generation before its row
    // supplies a bonus draw. Report only tokens sampled in this block.
    r.accepted += matched - int(stop);
    if (!tool_guess.empty()) {
      ++r.tool_blocks;
      r.tool_tokens += matched - int(stop);
    } else if (repeated) {
      ++r.repeat_blocks;
      r.repeat_tokens += matched - int(stop);
      repetition.observe(matched);
    } else if (!tree) {
      ++r.lookup_blocks;
      r.lookup_tokens += matched - int(stop);
      lookup.observe(matched);
    }
    if (stop) break;
    if (!tree || mode != "auto") continue;
    recent += matched;
    // Estimate how many single-token passes the same GPU time would buy.
    // Use a short probe pause rather than exponential blackouts so low-entropy
    // spans immediately recover speculative speed.
    float direct = 14.8f + 5.0f * pos / MaxContext;
    equivalent += draft::verification_ms(pos, width) / direct;
    if (++rounds == 12) {
      if (recent + 1.0f < equivalent) resume = r.generated + 16;
      rounds = recent = 0;
      equivalent = 0;
    }
  }
  emitter.add({}, true);
  r.decode_seconds = seconds(decode);
  r.packed_steps = engine.packed_steps();
  r.peak_batch = std::max(r.peak_batch, engine.peak_batch());
  r.total_seconds = seconds(start);
  r.internal = turn.internal_tokens;
  r.calls = std::move(turn.calls);
  return r;
}
}  // namespace glimmer
