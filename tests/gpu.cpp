#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>

#include "generation.h"
using namespace glimmer;
// The sampler combines the top unmodified GPU scores with the exact
// penalty-adjusted scores of every previous or speculative token.
void verify_sampling(Runtime& r) {
  std::vector<int> input{Bos, 954, 7963, 323, 11698, 373, 13796, 13};
  r.reset();
  r.step(input, input.size());
  std::vector<float> scores;
  for (size_t i = 0; i < input.size(); ++i)
    scores.insert(scores.end(), r.logits(i).begin(), r.logits(i).end());
  r.remember_prompt();
  int token = 300;
  r.step({&token, 1});
  check(r.reuse(input) == int(input.size()) &&
            std::equal(r.logits().begin(), r.logits().end(), scores.end() - Vocab),
        "Prompt replay lost full-vocabulary scores");
  for (int k : {1, 37, 64, 65, 256}) {
    for (auto method : {"cdf", "gumbel"}) {
      Sampler cpu(Json{{"seed", 27182},
                       {"sampler", method},
                       {"top_k", k},
                       {"frequency_penalty", -.31},
                       {"repetition_penalty", 1.05},
                       {"presence_penalty", .19}});
      for (int i : {954, 954, 323, 13796, 83}) cpu.observe(i);
      auto gpu = cpu;
      r.reset();
      r.step(input, input.size(), nullptr, 0, gpu.shortlist(), {}, gpu.separate(input));
      for (size_t i = 0; i < input.size(); ++i) {
        auto expected = cpu.next(std::span(scores).subspan(i * Vocab, Vocab));
        auto actual = gpu.next(r, i);
        check(actual == expected && cpu.best == gpu.best, "GPU penalties changed the ranked nucleus");
        if (i + 1 < input.size()) {
          cpu.observe(input[i + 1]);
          gpu.observe(input[i + 1]);
        }
      }
    }
  }
  r.reset();
  std::cout << "Separated GPU penalty scores match full vocabulary sampling.\n";
}
// Two distinct paths cross a ring wrap and include siblings at each depth.
// Check every score, then check the cache and assistant features on the next step.
void verify_branches(Runtime& r, int start) {
  r.rewind(start);
  std::array<int, MaxVerify> ids;
  std::array<Branch, MaxVerify> tree{};
  for (int i = 0; i < MaxVerify; ++i) {
    ids[i] = 201 + i * 47;
    if (!i) continue;
    tree[i] = tree[i <= 2 || i == 31 ? 0 : i - 2];
    tree[i].path[++tree[i].depth] = i;
  }
  for (int last : {29, 30, 31}) {
    r.rewind(start);
    r.step(ids, MaxVerify, nullptr, 0, 0, tree);
    auto& leaf = tree[last];
    int count = leaf.depth + 1;
    std::vector<float> logits;
    std::vector<int> chain;
    for (int d = 0; d < count; ++d) {
      int i = leaf.path[d];
      auto row = r.logits(i);
      logits.insert(logits.end(), row.begin(), row.end());
      chain.push_back(ids[i]);
    }
    r.commit(leaf);
    check(r.position() == start + count &&
              std::equal(chain.begin(), chain.end(), r.tokens().begin() + start),
          "Invalid committed history");
    auto features = [&] {
      std::vector<BF> data(count * FeatureCount * Hidden);
      for (int i = 0; i < count; ++i)
        GPU(cudaMemcpyAsync(data.data() + i * FeatureCount * Hidden,
                            r.features() + ((start + i) % Ring) * FeatureCount * Hidden,
                            FeatureCount * Hidden * sizeof(BF), cudaMemcpyDeviceToHost, r.stream()));
      r.sync();
      return data;
    };
    auto expected = features();
    int token = 954;
    r.step({&token, 1});
    auto follow = std::vector<float>(r.logits().begin(), r.logits().end());
    r.rewind(start);
    r.step(chain, count);
    for (int d = 0; d < count; ++d)
      check(std::equal(r.logits(d).begin(), r.logits(d).end(), logits.begin() + d * Vocab),
            "Branch attention changed a logit");
    auto actual = features();
    check(std::equal(expected.begin(), expected.end(), actual.begin(),
                     [](BF a, BF b) { return float(a) == float(b); }),
          "Reordered assistant features mismatch");
    r.step({&token, 1});
    check(std::equal(r.logits().begin(), r.logits().end(), follow.begin()), "Committed KV mismatch");
  }
  std::cout << "Tree verification and cache compaction match sequential inference at " << start << ".\n";
}
int top(Runtime& r) {
  std::vector<int> ids(Vocab);
  std::iota(ids.begin(), ids.end(), 0);
  auto logits = r.logits();
  for (float v : logits) check(std::isfinite(v), "Nonfinite logits");
  std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(), [&](int a, int b) {
    return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
  });
  for (int j = 0; j < 5; ++j) std::cout << ids[j] << " (" << logits[ids[j]] << ") ";
  std::cout << std::endl;
  return ids[0];
}
// Final-layer prefill may omit all outputs or retain only the requested
// suffix. Compare against a full pass, then check the next token too.
void verify_suffix(Runtime& r) {
  for (int n : {1, 7, 16, 29, 32, 36, 43, 48, 51, 64, 96, MaxLookup}) {
    std::vector<int> input(n);
    for (int i = 0; i < n; ++i) input[i] = 771 + i * 857;
    int next = 335;
    r.reset();
    r.step(input, n);
    std::vector<float> all;
    for (int i = 0; i < n; ++i) all.insert(all.end(), r.logits(i).begin(), r.logits(i).end());
    r.step({&next, 1});
    std::vector<float> follow(r.logits().begin(), r.logits().end());
    for (int keep : {0, 1, std::min(5, n)}) {
      r.reset();
      r.step(input, keep);
      for (int i = 0; i < keep; ++i) {
        auto expected = all.begin() + (n - keep + i) * Vocab;
        check(std::equal(r.logits(i).begin(), r.logits(i).end(), expected),
              "Final prompt layer changed a suffix row");
      }
      r.step({&next, 1});
      check(std::equal(r.logits().begin(), r.logits().end(), follow.begin()),
            "Final prompt layer changed the next token");
    }
  }
  r.reset();
  std::cout << "All retained suffix logits and following tokens matched full evaluation.\n";
}
int main(int argc, char** argv) try {
  auto start = Clock::now();
  RuntimeConfig cfg;
  if (argc > 1) cfg.context = std::stoi(argv[1]);
  Runtime r(cfg);
  auto m = r.memory();
  std::cout << m.device << " loaded in " << seconds(start) << "s, " << m.free / 1048576
            << " MiB free.\n";
  verify_sampling(r);
  verify_suffix(r);
  int ids[] = {Bos, 954, 7963, 323, 11698, 373};
  start = Clock::now();
  r.step(ids);
  std::cout << seconds(start) << "s raw prefill. ";
  int a = top(r);
  float score = r.logits()[13796];
  r.reset();
  for (int id : ids) r.step({&id, 1});
  std::cout << "Single-token path. ";
  int b = top(r);
  check(a == 13796 && b == a && fabsf(score - 17.625f) <= 0.75f, "Raw prediction mismatch");
  start = Clock::now();
  for (int i = 0; i < 64; ++i) {
    int token = std::max_element(r.logits().begin(), r.logits().end()) - r.logits().begin();
    r.step({&token, 1});
  }
  std::cout << 64 / seconds(start) << " tok/s over 64 greedy steps.\n";
  std::vector<int> many(512);
  for (int i = 0; i < 512; ++i) many[i] = ids[i % 6];
  r.reset();
  start = Clock::now();
  r.step(many);
  std::cout << 512 / seconds(start) << " tok/s, prompt. ";
  top(r);
  std::vector<float> logits(r.logits().begin(), r.logits().end());
  for (int rollback : {1, 2, 7, 8, 9, 16, 31, 32, 64, 113, 255}) {
    r.rewind(512 - rollback);
    r.step(std::span(many).last(rollback));
    int diff = 0;
    for (int i = 0; i < Vocab; ++i) diff += r.logits()[i] != logits[i];
    std::cout << "Replay " << rollback << " prompt tokens. " << diff << " unequal logits.\n";
    check(diff == 0, "Inconsistent chunked inference");
  }
  // Long contiguous verification uses regular prefill arithmetic. Check
  // each individual choice against serial decoding, including the last row.
  r.rewind(512 - MaxLookup);
  r.step(std::span(many).last(MaxLookup), MaxLookup, nullptr, 0, WideShortlist);
  std::vector<Choice> first;
  for (int row = 0; row < MaxLookup; ++row) first.push_back(r.choices(row).front());
  r.rewind(512 - MaxLookup);
  for (int row = 0; row < MaxLookup; ++row) {
    r.step(std::span(many).subspan(r.position(), 1), 1, nullptr, 0, 1);
    auto expected = r.choices().front();
    check(expected.id == first[row].id && expected.score == first[row].score,
          "Long copy verification changed the target");
  }
  std::cout << "All 128 contiguous target choices agree with serial decode.\n";
  if (cfg.context >= 2 * Ring + 64) {
    r.enable_features();
    std::vector<int> input(2 * Ring + 31);
    for (size_t i = 0; i < input.size(); ++i) input[i] = int(500 + i * 97 % 11000);
    auto feed = [&](int end) {
      while (r.position() < end) {
        int count = std::min(cfg.batch, end - r.position());
        r.step(std::span(input).subspan(r.position(), count), r.position() + count == end);
      }
    };
    r.reset();
    feed(input.size());
    logits.assign(r.logits().begin(), r.logits().end());
    r.resize_context(MaxContext);
    r.rewind(input.size() - MaxBatch);
    feed(input.size());
    check(std::equal(r.logits().begin(), r.logits().end(), logits.begin()),
          "Growing the live cache changed logits");
    r.resize_context(cfg.context);
    r.rewind(input.size() - 1);
    feed(input.size());
    check(std::equal(r.logits().begin(), r.logits().end(), logits.begin()),
          "Shrinking the live cache changed logits");
    std::cout << "Live 1M context resize preserved every target logit.\n";
    // Verify a speculative rollback that crossed a ring wrap and a
    // captured graph boundary, then rewind all the way to retained KV.
    for (int len : {int(input.size()) - 1, 2 * Ring - 5, r.earliest_rewind()}) {
      r.rewind(len);
      feed(input.size());
      check(std::equal(r.logits().begin(), r.logits().end(), logits.begin()),
            "Sliding rewind changed logits");
    }
    if (cfg.context >= int(input.size()) + 6 * MaxBatch)
      for (bool host : {false, true}) {
        int end = input.size();
        r.rewind(end - 1);
        r.step(std::span(input).last(1), 1, nullptr, 0, Shortlist);
        r.remember_prompt();
        auto best = r.choices()[0];
        r.step(many, 0);
        r.protect_prompt(host);
        if (host) check(r.host_window_bytes() > 0, "Missing host window");
        for (int i = 0; i < 5; ++i) r.step(many, 0);
        check(r.earliest_rewind() > end, "Snapshot test did not wrap the cache");
        auto parked = host ? r.park() : nullptr;
        if (host) check(parked && parked->tokens() == end, "Could not park a protected window");
        check(r.reuse(input, false, 1) == end && r.choices()[0].id == best.id &&
                  r.choices()[0].score == best.score,
              "Final prompt scores were lost");
        check(r.reuse(input) == end && std::equal(r.logits().begin(), r.logits().end(), logits.begin()),
              "A full-vocabulary replay lost raw scores after a shortlist hit");
        check(r.reuse(input, false, WideShortlist) == end && r.choices().size() == WideShortlist &&
                  r.choices()[0].id == best.id && r.choices()[0].score == best.score,
              "Widening the shortlist changed the best prompt score");
        r.rewind(end - 256);
        feed(end);
        check(std::equal(r.logits().begin(), r.logits().end(), logits.begin()),
              "Restored sliding window changed the target");
        check(!r.host_window_bytes(), "Leaked a stale host window");
        if (parked) {
          r.reset();
          r.resume(*parked);
          check(r.reuse(input) == end, "Could not resume a protected window");
          r.rewind(end - 256);
          feed(end);
          check(std::equal(r.logits().begin(), r.logits().end(), logits.begin()),
                "Parked sliding window changed the target");
        }
        std::cout << "Reused final prompt scores and recovered an evicted window after 3,072 tokens.\n";
      }
    int too_old = r.earliest_rewind() - 1;
    bool rejected = false;
    try {
      r.rewind(too_old);
    } catch (const std::exception&) {
      rejected = true;
    }
    check(rejected, "Out-of-window rewind was accepted");
    input[too_old]++;
    check(r.reuse(input) == 0, "Prefix hit past the retained sliding window");
    std::cout << "Two cache wraps, graph replay and prefix invalidation passed.\n";
    feed(251);
    verify_branches(r, 251);
    feed(2 * Ring - 9);
    verify_branches(r, 2 * Ring - 9);
    if (cfg.context >= 26624) {
      // Irregular batches cross each boundary before the capture. Compare
      // both an edited prefix and a second edit during a partial replay.
      input.resize(26624);
      for (size_t j = 8200; j < input.size(); ++j) input[j] = int(100 + j * 239 % 17000);
      r.reset();
      r.step(std::span(input).first(713), 0);
      feed(input.size());
      check(r.checkpoint_bytes() == 3ull * 78 * 1024 * 1024, "Expected three local checkpoints");
      input[19000]++;
      check(r.reuse(input) == 16384, "Did not restore the nearest matching checkpoint");
      check(r.checkpoint_bytes() == 2ull * 78 * 1024 * 1024, "Retained a checkpoint past the edit");
      feed(input.size());
      logits.assign(r.logits().begin(), r.logits().end());
      r.reset();
      check(!r.checkpoint_bytes(), "Reset retained checkpoint storage");
      feed(input.size());
      check(std::equal(r.logits().begin(), r.logits().end(), logits.begin()),
            "An edited checkpoint replay changed the output");
      input[19000]--;
      check(r.reuse(input) == 16384, "Could not replay the second edit");
      feed(17100);
      check(r.reuse(std::span(input).first(16800)) == 8192,
            "A shortened prompt lost the assistant feature window");
      input[19000]++;
      feed(input.size());
      check(std::equal(r.logits().begin(), r.logits().end(), logits.begin()),
            "A second checkpoint rewind changed the output");
      r.reset();
      feed(8180);
      feed(8200);
      check(!r.checkpoint_bytes(), "Eager checkpoint on a short follow-up");
      r.rewind(8180);
      feed(8210);
      feed(10240);
      check(!r.checkpoint_bytes(), "Checkpoint copied before the window was at risk");
      feed(10241);
      check(r.checkpoint_bytes() == 78ull * 1024 * 1024, "Lost the pending checkpoint");
      feed(11000);
      input[8500]++;
      check(r.reuse(std::span(input).first(11000)) == 8192, "Cannot resume a delayed checkpoint");
      feed(11000);
      logits.assign(r.logits().begin(), r.logits().end());
      r.reset();
      feed(11000);
      check(std::equal(r.logits().begin(), r.logits().end(), logits.begin()),
            "Delayed checkpoint changed the output");
      std::cout << "Local checkpoint replay reproduces all logits after edits and interruption.\n";
    }
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
