// Measure distribution drift at identical next-token prefixes. The reference
// writes the continuation once. Every other mode scores that same sequence.
#include <algorithm>
#include <cmath>
#include <iostream>

#include "chat.h"
#include "runtime.h"

using namespace glimmer;
namespace {
constexpr int Steps = 65;
struct Task {
  std::string name;
  Tokens input, continuation;
  std::vector<float> reference;
};

void generate(Runtime& r, Task& task, int start) {
  r.step(task.input, 1, nullptr, 0, 1);
  for (int t = 0; t < Steps; ++t) {
    int next = r.choices()[0].id;
    task.continuation.push_back(next);
    if (next == Eot || next == Eos || t + 1 == Steps) break;
    r.step({&next, 1}, 1, nullptr, 0, 1);
  }
  r.rewind(start);
}

// Softmax in double precision with an independent maximum for each row.
Json score(Runtime& r, Task& task, bool reference) {
  auto ids = task.input;
  ids.insert(ids.end(), task.continuation.begin(), task.continuation.end() - 1);
  int n = task.continuation.size();
  r.step(ids, n);
  if (reference) task.reference.reserve(size_t(n) * Vocab);
  std::vector<double> p(Vocab), q(Vocab);
  int hits = 0;
  double kl = 0, worst = 0, tv = 0, nll = 0;
  for (int t = 0; t < n; ++t) {
    auto logits = r.logits(t);
    if (reference) task.reference.insert(task.reference.end(), logits.begin(), logits.end());
    auto* ref = task.reference.data() + size_t(t) * Vocab;
    int token = task.continuation[t];
    int best = std::max_element(logits.begin(), logits.end()) - logits.begin();
    hits += best == token;
    double mp = ref[token], mq = logits[best], sp = 0, sq = 0;
    for (int i = 0; i < Vocab; ++i) {
      sp += (p[i] = std::exp(ref[i] - mp));
      sq += (q[i] = std::exp(logits[i] - mq));
    }
    double shift = std::log(sq / sp) + mq - mp, divergence = 0;
    for (int i = 0; i < Vocab; ++i) {
      divergence += p[i] / sp * (double(ref[i]) - logits[i] + shift);
      tv += .5 * std::abs(p[i] / sp - q[i] / sq);
    }
    kl += divergence;
    worst = std::max(worst, divergence);
    nll += std::log(sq) + mq - logits[token];
  }
  check(std::isfinite(kl + tv + nll) && kl >= -1e-6, "Invalid probability comparison");
  check(!reference || hits == n, "Reference replay disagreed with greedy decoding");
  return Json{{"name", task.name}, {"steps", n},     {"matches", hits}, {"kl", kl / n},
              {"tv", tv / n},      {"nll", nll / n}, {"max_kl", worst}};
}
}  // namespace

int main() try {
  std::string line;
  check(bool(std::getline(std::cin, line)), "Run with tests/precision.py");
  auto fixture = Json::parse(line);
  RuntimeConfig cfg;
  cfg.context = fixture.at("capacity").get<int>();
  cfg.checkpoints = false;
  cfg.graphs = false;
  Tokenizer tok(model_path());
  auto encode = [&](const std::string& suffix) {
    auto message = Json{{"role", "user"}, {"content", fixture.at("text").as_string() + suffix}};
    return chat_input(Json{{"messages", Json::array({message})},
                           {"current_date", "2026-12-21"},
                           {"reasoning_effort", "low"},
                           {"direct", true}},
                      tok);
  };
  auto ids = encode("");
  int common = int(ids.size()) - 128;
  check(common > FastStart && common + 512 <= cfg.context, "Bad fixture size");
  std::vector<Task> tasks;
  for (const auto& t : fixture.at("tasks")) {
    auto prompt = encode(t[1].as_string());
    check(int(prompt.size()) > common &&
              int(prompt.size()) + Steps <= std::min(cfg.context, common + Window) &&
              std::equal(ids.begin(), ids.begin() + common, prompt.begin()),
          "Bad task prefix");
    tasks.push_back({t[0].as_string(), Tokens(prompt.begin() + common, prompt.end()), {}, {}});
  }
  Runtime engine(cfg);
  engine.enable_features();
  for (const auto& item : fixture.at("modes")) {
    auto mode = item.as_string();
    bool fast = mode == "fast" || mode == "joint", sparse = mode == "sparse" || mode == "joint";
    check(fast || sparse || mode == "full", "Unknown prefill mode");
    engine.reset();
    check(engine.reuse(ids, false, 0, sparse, true, fast) == 0, "Unexpected cache reuse");
    check(!fast || engine.fast_prompt_tokens() > 0, "No mixed blocks in fixture");
    check(!sparse || engine.sparse_prompt_tokens() > 0, "No sparse blocks in fixture");
    auto begin = Clock::now();
    while (engine.position() < common) {
      int n = std::min(engine.prompt_batch(), common - engine.position());
      engine.step(std::span(ids).subspan(engine.position(), n), 0);
    }
    auto elapsed = seconds(begin);
    std::cerr << "Scoring " << mode << " with " << common << " shared positions.\n";
    auto scores = Json::array();
    for (auto& task : tasks) {
      engine.rewind(common);
      if (mode == "full") generate(engine, task, common);
      check(!task.continuation.empty(), "Missing reference continuation");
      scores.push_back(score(engine, task, mode == "full"));
    }
    std::cout << Json{{"mode", mode}, {"prefix", common}, {"prefix_seconds", elapsed}, {"tasks", scores}}
                     .dump()
              << std::endl;
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
