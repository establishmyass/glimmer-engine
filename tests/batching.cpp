#include <algorithm>
#include <barrier>
#include <cstring>
#include <future>
#include <iostream>
#include <thread>
#include <vector>

#include "draft.h"

using namespace glimmer;
namespace {
struct Sequence {
  Runtime runtime;
  std::array<int, MaxVerify> ids{};
  std::array<Branch, MaxVerify> paths{};
  int start = 0;
  std::vector<float> expected;
  Sequence(RuntimeConfig cfg, std::shared_ptr<const Decoder> weights, int index, int length,
           Batcher& batcher)
      : runtime(cfg, std::move(weights), &batcher), start(length) {
    if (index % 2 == 0) runtime.enable_features();
    std::vector<int> input(MaxBatch);
    for (int pos = 0; pos < start;) {
      int n = std::min(MaxBatch, start - pos);
      for (int j = 0; j < n; ++j) input[j] = (index * 1009 + pos + j) % Bos;
      runtime.step(std::span(input).first(n), 0);
      pos += n;
    }
    for (int i = 0; i < MaxVerify; ++i) {
      ids[i] = 500 * index + 3 * i + 100;
      if (i) {
        paths[i] = paths[(i - 1) / 2];
        paths[i].path[++paths[i].depth] = i;
      }
    }
  }

  int run(int width, bool compare) {
    auto& r = runtime;
    r.rewind(start);
    auto tree = std::span(paths).first(width == 1 ? 0 : width);
    r.step(std::span(ids).first(width), width, nullptr, 0, 0, tree);
    int members = r.last_batch();
    if (!compare) expected.resize(size_t(width + 1) * Vocab);
    auto verify = [&](int row, int slot) {
      float* data = expected.data() + size_t(slot) * Vocab;
      auto scores = r.logits(row);
      if (compare)
        check(!std::memcmp(data, scores.data(), scores.size_bytes()), "Packed logits changed");
      else
        std::copy(scores.begin(), scores.end(), data);
    };
    for (int i = 0; i < width; ++i) verify(i, i);
    if (width > 1) r.commit(paths[width - 1]);
    int token = ids[0] + 55;
    r.step({&token, 1});
    verify(0, width);
    return members;
  }
};
}  // namespace

int main() try {
  RuntimeConfig cfg;
  cfg.paged_kv = true;
  cfg.context = MaxContext;
  cfg.checkpoints = false;
  Batcher batcher;
  std::array<std::unique_ptr<Sequence>, MaxParallel> sequences;
  // Different graph buckets, a sliding ring wrap and a global page boundary.
  constexpr int starts[] = {78, 510, 4093, 26212};
  for (int i = 0; i < MaxParallel; ++i) {
    sequences[i] = std::make_unique<Sequence>(cfg, i ? sequences[0]->runtime.weights() : nullptr, i,
                                              starts[i], batcher);
  }
  auto trial = [&](std::array<int, MaxParallel> widths) {
    for (int i = 0; i < MaxParallel; ++i) sequences[i]->run(widths[i], false);
    for (auto& seq : sequences) seq->runtime.decoding(true);
    for (int round = 0; round < 2; ++round) {
      std::barrier start(MaxParallel);
      std::array<std::future<void>, MaxParallel> jobs;
      for (int i = 0; i < MaxParallel; ++i)
        jobs[i] = std::async(std::launch::async, [&, i] {
          start.arrive_and_wait();
          sequences[i]->run(widths[i], true);
        });
      for (auto& job : jobs) job.get();
    }
    for (auto& seq : sequences) {
      seq->runtime.decoding(false);
      seq->runtime.rewind(seq->start);
      seq->runtime.trim_kv();
    }
  };
  trial({1, 4, 8, 16});
  trial({4, 8, 16, 32});
  trial({32, 32, 32, 32});
  for (auto& seq : sequences) seq->runtime.resize_context(DefaultContext);
  trial({1, 4, 8, 16});
  check(batcher.peak() == 4 && batcher.batches() >= 8, "Expected coalesced verification");
  check(!batcher.decoders(), "Decoder still active");
  std::cout << "Full-vocabulary logits and committed paths matched on four slots, "
            << batcher.sequences() << " steps in " << batcher.batches() << " GPU passes.\n";
  batcher.set_clients(MaxParallel);
  {
    auto& reader = sequences[3]->runtime;
    auto tokens = reader.tokens();
    std::vector<int> update(tokens.begin(), tokens.end());
    update.resize(update.size() + 8192, 171);
    int cached = reader.reuse(update);
    check(cached == sequences[3]->start, "Expected a cached document");
    check(reader.prompt_batch(8192, 0, cached) == MaxBatch, "Single reader was throttled");
    sequences[0]->runtime.decoding(true);
    check(reader.prompt_batch(8192, 0, cached) == 112 && reader.prompt_batch(8192) == 32,
          "Expected a larger first chunk only for cached updates");
    sequences[1]->runtime.decoding(true);
    check(reader.prompt_batch(8192, 0, cached) == 208 && reader.prompt_batch(11, 0, cached) == 11,
          "Unexpected cached update size under load");
    update.push_back(171);
    check(reader.reuse(update) == cached && reader.prompt_batch(8193, 0, cached) == 48,
          "A longer document should start with a short chunk");
    sequences[1]->runtime.decoding(false);
    sequences[0]->runtime.decoding(false);
  }
  for (int decoders : {0, 2, 3}) {
    auto run = [&](int i, bool packed) {
      auto& seq = *sequences[i];
      auto& r = seq.runtime;
      r.rewind(seq.start);
      const bool tree = i < decoders;
      int keep = tree ? BlockSize : 1;
      auto paths = std::span(seq.paths).first(tree ? BlockSize : 0);
      std::vector<int> data(tree ? BlockSize : 64 - 7 * i, 568 + i);
      r.step(data, keep, nullptr, 0, !tree && packed ? Shortlist : 0, paths);
      if (!packed) seq.expected.resize(size_t(keep) * Vocab);
      if (!tree && packed) {
        r.remember_prompt();
        int length = r.position();
        check(r.reuse(r.tokens(), false, 0) == length, "Packed prompt lost its cache");
      }
      for (int j = 0; j < keep; ++j) {
        auto scores = r.logits(j);
        auto dst = seq.expected.data() + j * Vocab;
        if (packed)
          check(!std::memcmp(dst, scores.data(), scores.size_bytes()), "Mixed prompt scores changed");
        else
          std::copy(scores.begin(), scores.end(), dst);
      }
    };
    for (int i = 0; i < MaxParallel; ++i) run(i, false);
    for (int i = 0; i < decoders; ++i) sequences[i]->runtime.decoding(true);
    std::barrier start(MaxParallel);
    std::vector<std::future<void>> jobs;
    for (int i = 0; i < MaxParallel; ++i) {
      jobs.push_back(std::async(std::launch::async, [&, i] {
        start.arrive_and_wait();
        run(i, true);
      }));
    }
    for (auto& job : jobs) job.get();
    int group = 0;
    for (int i = 0; i < MaxParallel; ++i) {
      auto& r = sequences[i]->runtime;
      if (i < decoders)
        r.decoding(false);
      else
        group = std::max(group, r.last_batch());
      r.rewind(sequences[i]->start);
    }
    check(group > 1, "Expected a batched prompt");
  }
  batcher.set_clients(0);
  std::cout << "Mixed prompts and trees matched solo scores after switching to full logits.\n";
  auto model = std::make_shared<draft::Model>(sequences[0]->runtime.config().draft_root);
  std::array<std::unique_ptr<draft::Drafter>, MaxParallel> assistants;
  for (int i = 0; i < MaxParallel; ++i) {
    auto& r = sequences[i]->runtime;
    assistants[i] = std::make_unique<draft::Drafter>(r, model);
    if (!r.position()) {
      std::vector<int> prompt(389 * i, i + 33);
      r.step(prompt, 0);
    }
  }
  auto compare = [](const draft::Proposal& p, const draft::Proposal& ref) {
    for (int j = 1; j < BlockSize; ++j) {
      check(!std::memcmp(p.candidates[j], ref.candidates[j], sizeof(p.candidates[j])),
            "Packed proposal changed");
      auto bytes = j == 1 ? sizeof(p.transition[j][0]) : sizeof(p.transition[j]);
      check(!std::memcmp(p.transition[j], ref.transition[j], bytes), "Packed draft transition changed");
    }
  };
  // Compare every live unary score and transition, including replays
  // that change the anchor in a captured graph.
  for (int count = 2; count <= MaxParallel; ++count) {
    for (int round = 0; round < 3; ++round) {
      std::array<draft::Proposal, MaxParallel> refs;
      auto token = [&](int i) { return 197 * (i + 1) + round; };
      for (int i = 0; i < count; ++i) refs[i] = assistants[i]->propose(token(i));
      for (int i = 0; i < count; ++i) sequences[i]->runtime.decoding(true);
      std::barrier start(count);
      std::vector<std::future<void>> jobs;
      for (int i = 0; i < count; ++i) {
        jobs.push_back(std::async(std::launch::async, [&, i] {
          start.arrive_and_wait();
          auto p = assistants[i]->propose(token(i));
          const auto& ref = refs[i];
          compare(p, ref);
        }));
      }
      for (auto& job : jobs) job.get();
      for (int i = 0; i < count; ++i) sequences[i]->runtime.decoding(false);
    }
  }
  // A draft window that moves left across the feature ring needs
  // additional projected rows, including wraparound and partial reuse.
  // The short prefix in slot 3 also ends with a 15-row slice.
  auto verify_edit = [&](int i) {
    auto& d = *assistants[i];
    auto& r = sequences[i]->runtime;
    int common = r.position() - 640;
    r.rewind(common);
    d.reuse(common);
    auto warm = d.propose(8888);
    d.reset();
    compare(warm, d.propose(8888));
  };
  verify_edit(2);
  verify_edit(3);
  auto& last = sequences[3]->runtime;
  std::vector<int> rows(MaxBatch, 73);
  constexpr int wrapped = Ring + Window - 80;
  while (last.position() < wrapped)
    last.step(std::span(rows).first(std::min(MaxBatch, wrapped - last.position())), 0);
  assistants[3]->propose(113);
  verify_edit(3);
  check(batcher.draft_batches() >= 3 && batcher.draft_sequences() >= 12,
        "Expected coalesced draft proposals");
  std::cout << "Matched all candidate IDs, scores and transitions, " << batcher.draft_sequences()
            << " proposals in " << batcher.draft_batches() << " GPU passes.\n";

  // A chunk with no requested scores still writes KV for every layer.
  // Test both sides of the mixed-precision boundary and both slot orders.
  auto overlap = [&](int input_slot, int tree_slot) {
    Runtime& input = sequences[input_slot]->runtime;
    auto& tree = *sequences[tree_slot];
    auto& output = tree.runtime;
    tree.start = output.position();
    input.reset();
    std::vector<int> ids(FastStart + 12288);
    for (int j = 0; j < int(ids.size()); ++j) ids[j] = 100 + (37 * j) % 3199;
    input.reuse(ids, false, 0, false, false, true);
    check(input.fast_prompt_tokens() > 0, "Missing mixed-precision input");
    for (auto [start, count] : {std::pair{FastStart - 128, 96},
                                {FastStart + 17, 32},
                                {FastStart + 175, 208},
                                {FastStart + 511, 256}}) {
      while (input.position() < start) {
        int n = input.prompt_batch(start - input.position());
        input.step(std::span(ids).subspan(input.position(), n), 0);
      }
      auto chunk = std::span(ids).subspan(start, count);
      auto probe = std::span(ids).subspan(start + chunk.size(), 1);
      input.step(chunk, 0);
      input.step(probe, 1);
      std::vector<float> ref(input.logits().begin(), input.logits().end());
      tree.run(BlockSize, false);
      output.decoding(true);
      // A single decoder can start immediately, even if its peer is
      // still waking up. Give the chunk a head start and retry a missed
      // rendezvous. Require the *tree* pass to include it, not merely
      // the subsequent one-token probe. Every attempt checks all scores.
      bool shared = false;
      for (int attempt = 0; attempt < 4 && !shared; ++attempt) {
        input.rewind(start);
        auto job = std::async(std::launch::async, [&] { input.step(chunk, 0); });
        // No other slot is active yet. The queued step must be the chunk.
        while (!batcher.ready_steps() &&
               job.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
          std::this_thread::yield();
        int participants = tree.run(BlockSize, true);
        job.get();
        shared = participants == 2 && input.last_batch() == 2;
        input.step(probe, 1);
        check(!std::memcmp(ref.data(), input.logits().data(), input.logits().size_bytes()),
              "Interleaved prefill changed next-token scores");
      }
      output.decoding(false);
      check(shared, "The prompt chunk did not share a verification pass");
    }
  };
  overlap(3, 0);
  overlap(1, 2);
  // A large prompt already in flight owns the main workspace. Compare
  // the separate short pass and the continuation of the background
  // prompt to their serialized references, including tree compaction.
  auto& reader = sequences[3]->runtime;
  auto& probe = *sequences[0];
  std::vector<int> document(MaxBatch, 2019);
  int end = 17;
  reader.reset();
  reader.step(document, 0);
  reader.step({&end, 1});
  std::vector<float> control(reader.logits().begin(), reader.logits().end());
  probe.start = probe.runtime.position();
  probe.run(MaxVerify, false);
  auto previous = batcher.priority_steps();
  for (int trial = 0; trial < 3 && batcher.priority_steps() == previous; ++trial) {
    reader.reset();
    auto job = std::async(std::launch::async, [&] { reader.step(document, 0); });
    job.wait_for(std::chrono::milliseconds(12));
    probe.runtime.decoding(true);
    probe.run(MaxVerify, true);
    probe.runtime.decoding(false);
    job.get();
    reader.step({&end, 1});
    check(!std::memcmp(reader.logits().data(), control.data(), reader.logits().size_bytes()),
          "Background request lost its scores");
  }
  check(batcher.priority_steps() > previous, "No short step overlapped a long read");
  std::cout << "Concurrent high-priority verification and document scores matched.\n";
  // A tool result with several chunks may also arrive mid-prefill. An
  // interior step must not overwrite the other stream's staged KV.
  reader.reset();
  std::vector<int> record(43213, 843);
  reader.reuse(record, false, 0, false, false, true);
  constexpr int start = 32768;
  while (reader.position() < start) {
    int n = reader.prompt_batch(start - reader.position());
    reader.step(std::span(record).subspan(reader.position(), n), 0);
  }
  auto read = [&] { reader.step(std::span(record).subspan(start, 1024), 0); };
  read();
  reader.step({&end, 1});
  control.assign(reader.logits().begin(), reader.logits().end());
  auto& tool = probe.runtime;
  std::vector<int> input(5314, 1871);
  auto tool_chunk = [&](bool concurrent) {
    tool.reset();
    tool.reuse(input);
    std::future<void> job;
    if (concurrent) {
      reader.rewind(start);
      job = std::async(std::launch::async, read);
      job.wait_for(std::chrono::milliseconds(12));
    }
    tool.step(std::span(input).first(MaxBatch), 0);
    if (concurrent) {
      job.get();
      reader.step({&end, 1});
      check(!std::memcmp(reader.logits().data(), control.data(), reader.logits().size_bytes()),
            "Tool input changed the background document");
    }
    tool.step({&end, 1});
  };
  tool_chunk(false);
  std::vector<float> expected(tool.logits().begin(), tool.logits().end());
  previous = batcher.priority_steps();
  for (int trial = 0; trial < 3 && batcher.priority_steps() == previous; ++trial) {
    tool_chunk(true);
    check(!std::memcmp(tool.logits().data(), expected.data(), tool.logits().size_bytes()),
          "Document changed tool-result scores");
  }
  check(batcher.priority_steps() > previous, "No tool chunk overlapped the document");
  std::cout << "Concurrent full prompt chunks matched the two solo passes.\n";
  std::cout
      << "Reference and mixed-precision chunks shared verification passes and matched solo logits.\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
