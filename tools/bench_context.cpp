// Measure real prompts and the production decode loop, reusing the long part
// of a single prefill. Each timed branch recomputes its last 512 prompt tokens.
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>

#include "generation.h"

using namespace glimmer;
namespace {
constexpr int Tail = 512, Output = 129;  // One sampled token, then 128 decode steps.
struct Task {
  const char* name;
  const char* instruction;
  double temperature;
};
constexpr Task cases[] = {
    {"code",
     "Write Python code for an LRU cache using a dictionary and a doubly linked list. "
     "Include type hints, docstrings, get and put methods, and five unit tests. "
     "Give the complete implementation in one Python code block.",
     0.},
    {"prose",
     "Explain why the sky looks blue during the day and red at sunset. "
     "Write a detailed 400-word explanation for a curious student. "
     "Use concrete examples and describe a simple experiment.",
     1.},
};

Tokens background(const Tokenizer& tok, int limit) {
  std::string logs = "Below is an equipment log. The question follows the log.\n";
  for (int i = 1; i <= limit / 15 + 1; ++i) {
    logs += "Entry " + std::to_string(i) + ". Station " + std::to_string(i % 193) +
            " completed inspection of rack " + std::to_string((i * 37) % 331) + ". Temperature " +
            std::to_string(18 + i % 11) + " degrees. Status " +
            (i % 17 ? "normal.\n" : "maintenance scheduled.\n");
  }
  auto input =
      chat_input(Json{{"messages", Json::array({Json{{"role", "user"}, {"content", std::move(logs)}}})},
                      {"current_date", "2026-12-19"},
                      {"reasoning_effort", "low"},
                      {"direct", true}},
                 tok);
  check(input.size() > size_t(limit) + 8, "Insufficient input records");
  input.resize(limit);
  return input;
}

Json request(const Tokenizer& tok, const Tokens& corpus, int n, const Task& task) {
  // Use the native completion interface with the token IDs of a direct chat.
  // This keeps tokenization and HTTP out of both timers. Tokens that precede
  // the task are common to the continued main prefill and both branches.
  auto tail = tok.encode("\n\nEnd of equipment log.\n\nIndependent question. " +
                         std::string(task.instruction) + "<|eot|><|start|>assistant to=user<|message|>");
  check(tail.size() < Tail && n >= Tail && size_t(n) <= corpus.size(), "Invalid checkpoint");
  Json::Array input;
  input.reserve(n);
  for (size_t j = 0; j < n - tail.size(); ++j) input.emplace_back(corpus[j]);
  for (int id : tail) input.emplace_back(id);
  Json req{{"temperature", task.temperature}, {"seed", 203}, {"max_tokens", Output}};
  req["prompt"] = std::move(input);
  return req;
}

double median(std::vector<double> v) {
  check(!v.empty(), "No timing samples");
  std::sort(v.begin(), v.end());
  return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}

Json measure(Generator& gen, const Tokens& corpus, int n, int rounds, double prefix_seconds,
             bool gumbel) {
  auto& engine = gen.engine;
  std::vector<double> last, off;
  Json report{{"tokens", n},
              {"capacity", engine.config().context},
              {"batch_limit", engine.config().batch},
              {"sampler", gumbel ? "gumbel" : "cdf"},
              {"seed", 203},
              {"prefix_s", prefix_seconds}};
  Json::Array runs;
  for (const auto& task : cases) {
    auto req = request(gen.tok, corpus, n, task);
    if (gumbel) {
      // Reproduce the unseeded browser's sampler while fixing its
      // random stream, so every accelerated answer has a serial control.
      req["sampler"] = "gumbel";
      req["temperature"] = 1.;
    }
    std::vector<double> automatic, baseline;
    std::string answer;
    int generated = 0;
    for (int i = 0; i < rounds; ++i) {
      for (int j = 0; j < 2; ++j) {
        const bool spec = (i + j) % 2 == 0;
        req["draft"] = spec ? "auto" : "off";
        engine.rewind(n - Tail);
        auto r = gen.run(req, false);
        check(r.prompt == n && r.cached == n - Tail, "Unexpected prefix length");
        check(spec == (r.blocks > 0), "Unexpected DFlash mode");
        check(r.generated > 1 && !r.text.empty(), "No visible answer");
        if (!generated) {
          generated = r.generated;
          answer = r.text;
          std::cerr << "  " << task.name << " " << generated << " tokens. "
                    << Json(answer.substr(0, 72)).dump() << '\n';
        }
        check(r.text == answer && r.generated == generated, "Decoding changed the output");
        double rate = (r.generated - 1) / r.decode_seconds;
        (spec ? automatic : baseline).push_back(rate);
        if (!spec) off.push_back(rate);
        last.push_back(r.prompt_seconds);
        runs.push_back(Json{{"task", task.name},
                            {"mode", spec ? "auto" : "off"},
                            {"round", i + 1},
                            {"output_tokens", r.generated},
                            {"finish", r.reason},
                            {"tail_ms", 1000 * r.prompt_seconds},
                            {"decode_ms", 1000 * r.decode_seconds},
                            {"decode_tps", rate},
                            {"blocks", r.blocks},
                            {"verified", r.accepted},
                            {"lookup_blocks", r.lookup_blocks},
                            {"lookup_tokens", r.lookup_tokens},
                            {"draft_ms", 1000 * r.draft_seconds},
                            {"verify_ms", 1000 * r.verify_seconds}});
      }
    }
    report[task.name] = Json{{"off", median(baseline)},
                             {"auto", median(automatic)},
                             {"temperature", req.at("temperature")},
                             {"generated", generated}};
  }
  engine.rewind(n - Tail);
  // The next extension bypasses Generator and replaces the question.
  gen.drafter->reset();
  double tail_seconds = median(last);
  double elapsed = prefix_seconds + tail_seconds;
  report["tail_tps"] = Tail / tail_seconds;
  report["prefill_s"] = elapsed;
  report["prefill_tps"] = n / elapsed;
  report["off_tps"] = median(off);
  report["runs"] = std::move(runs);
  std::cerr << std::fixed << std::setprecision(1) << n << (gumbel ? "   Gumbel" : "   reference")
            << "   average prefill " << n / elapsed << "   last 512 " << Tail / tail_seconds
            << "   decode off " << median(off) << "   auto code " << report["code"]["auto"].get<double>()
            << "   auto prose " << report["prose"]["auto"].get<double>() << " tok/s\n";
  return report;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc > 1 && std::string(argv[1]) == "--help") {
    std::cout << "glimmer-context-bench [largest prompt, 512..1048064 in multiples of 512] [rounds, "
                 "default 3] [first checkpoint, default 512] [--include-gumbel]\n"
                 "The prefix always starts at zero, even if earlier decoding tests are skipped.\n"
                 "Optionally repeat both tasks at temperature 1 with the browser's default sampler.\n"
                 "Writes one JSON record per prompt length to stdout. Logs progress on stderr.\n";
    return 0;
  }
  bool gumbel = argc > 1 && std::string(argv[argc - 1]) == "--include-gumbel";
  if (gumbel) --argc;
  int limit = argc > 1 ? std::stoi(argv[1]) : DefaultContext - Tail;
  int rounds = argc > 2 ? std::stoi(argv[2]) : 3;
  int first = argc > 3 ? std::stoi(argv[3]) : Tail;
  check(limit >= Tail && limit <= MaxContext - Tail && limit % Tail == 0,
        "Use a multiple of 512 from 512 to 1048064");
  check(rounds > 0 && rounds <= 50 && argc <= 4, "Expected 1 to 50 rounds");
  check(first >= Tail && first <= limit && first % Tail == 0, "Invalid first checkpoint");
  RuntimeConfig cfg;
  cfg.context = std::max(cfg.context, limit + Tail);
  Tokenizer tok(cfg.root);
  auto corpus = background(tok, limit);
  Runtime engine(cfg);
  Generator gen(engine, tok);
  gen.drafter = std::make_unique<draft::Drafter>(engine);
  auto memory = engine.memory();
  std::cerr << memory.device << "   capacity " << cfg.context << "   free MiB " << (memory.free >> 20)
            << "   rounds " << rounds << "   prompt batch " << cfg.batch << '\n';
  for (auto mode : {"off", "auto"}) {
    auto warm = request(tok, corpus, Tail, cases[0]);
    warm["draft"] = mode;
    warm["max_tokens"] = 32;
    gen.clear();
    gen.run(warm, false);
  }
  gen.clear();
  double prefix_seconds = 0;
  std::vector<int> levels = {512,   1024,  2048,   4096,   8192,   16384,
                             32768, 65536, 131072, 262144, 524288, 786432};
  std::erase_if(levels, [limit, first](int depth) { return depth >= limit || depth < first; });
  levels.push_back(limit);
  for (int n : levels) {
    check(engine.position() <= n - Tail, "Cannot extend this prefix");
    while (engine.position() < n - Tail) {
      int pos = engine.position();
      auto begin = Clock::now();
      int count = std::min(engine.prompt_batch(), n - Tail - pos);
      engine.step(std::span(corpus).subspan(pos, count), 0);
      prefix_seconds += seconds(begin);
      if (engine.position() / 16384 > pos / 16384)
        std::cerr << "  prefix " << engine.position() << "   " << prefix_seconds << " s\n";
    }
    std::cerr << "Measuring " << n << " prompt tokens.\n";
    auto record = measure(gen, corpus, n, rounds, prefix_seconds, false);
    if (gumbel) record["gumbel"] = measure(gen, corpus, n, rounds, prefix_seconds, true);
    std::cout << record.dump() << std::endl;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "Benchmark failed. " << e.what() << '\n';
  return 1;
}
