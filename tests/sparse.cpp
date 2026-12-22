// Check replay semantics for opt-in sparse text prefill on the real model.
#include <algorithm>
#include <iostream>

#include "runtime.h"

using namespace glimmer;

int main() try {
  RuntimeConfig cfg;
  cfg.sparse_prefill = true;
  cfg.idle_cache = true;
  cfg.ram_cache = true;
  cfg.context = 75000;
  Runtime r(cfg);
  r.enable_features();
  std::vector<int> input(70007);
  for (int i = 0; i < int(input.size()); ++i) input[i] = 49 + (239 * i) % 31001;
  auto prompt = [&](int size, int cached, int sparse, bool fragment = false,
                    std::optional<bool> mode = {}) {
    auto ids = std::span(input).first(size);
    int hit = r.reuse(ids, false, 0, mode);
    check(hit == cached, "Incompatible sparse or full attention prefix");
    check(r.sparse_prompt_tokens() == sparse, "Unexpected sparse prompt range");
    while (r.position() < size) {
      int n = std::min(r.prompt_batch(), size - r.position());
      if (fragment && r.position() == SparseStart) n -= 5;
      r.step(ids.subspan(r.position(), n), r.position() + n == size);
    }
    if (hit < size) r.remember_prompt();
    return std::vector<float>(r.logits().begin(), r.logits().end());
  };
  constexpr int full = 70007, shorter = 55257;
  auto scores = prompt(full, 0, 32768);
  check(prompt(full, full, 32768) == scores, "Sparse prefix hit changed scores");
  // Simulate a reply long enough to evict the prompt's local window.
  // Verify the next forward pass too, since a cache hit reads saved logits.
  auto next = [&] {
    r.step(std::span(input).first(1), 1);
    return std::vector<float>(r.logits().begin(), r.logits().end());
  };
  auto first = next();
  r.protect_prompt();
  r.step(std::span(input).first(MaxBatch), 0);
  r.step(std::span(input).first(32), 0);
  check(r.earliest_rewind() > full, "Prompt window still resident");
  auto idle = r.save_idle();
  check(idle && idle->tokens() == full, "Lost the protected prompt on unload");
  r.reset();
  r.resize_context(MaxContext);
  r.resume_idle(*idle);
  idle.reset();
  check(prompt(full, full, 32768) == scores, "Resuming changed prompt scores");
  check(next() == first, "Resuming changed the following forward pass");
  // The previous document is stored in RAM only when a new request
  // would drop its first checkpoint. Confirm the live KV and features by
  // evaluating the next position as well as the saved prompt scores.
  auto prefix_features = [&] {
    // The short interruption below overwrites these exact ring entries.
    std::vector<unsigned short> data(3 * FeatureCount * Hidden);
    GPU(cudaMemcpyAsync(data.data(), r.features(), data.size() * sizeof(BF), cudaMemcpyDeviceToHost,
                        r.stream()));
    r.sync();
    return data;
  };
  auto expected_features = prefix_features();
  std::array<int, 3> interruption{Bos, 19, 20};
  auto pause = [&] {
    check(!r.reuse(interruption) && !r.restored_from_ram(), "Unexpected prefix hit");
    r.step(interruption);
    r.remember_prompt();
    check(r.ram_tokens() == full && r.ram_bytes() > 4160ull * full, "Missing inactive text prompt");
  };
  pause();
  check(prefix_features() != expected_features, "Interruption did not replace the feature ring");
  check(prompt(full, full, 32768) == scores && r.restored_from_ram(), "RAM replay changed logits");
  check(prefix_features() == expected_features, "RAM replay changed assistant features");
  check(!r.ram_tokens() && next() == first, "RAM replay changed the next position");
  pause();
  auto sub = prompt(shorter, 49152, 16384);
  check(r.restored_from_ram() && !r.ram_bytes(), "An edited prefix failed to resume from RAM");
  check(prompt(full, 49152, 32768) == scores, "Length change reused an incompatible prefix");
  r.resize_context(cfg.context);
  input[SparseStart + 317]++;
  auto edited = prompt(full, SparseStart, 32768, true);
  check(edited != scores, "Test edit did not affect any scores");
  r.reset();
  check(prompt(full, 0, 32768) == edited, "Sparse edit differs from a fresh run");
  input[SparseStart + 317]--;
  check(prompt(shorter, SparseStart, 16384) == sub, "Restoring a sparse checkpoint changed scores");
  auto dense = prompt(shorter, SparseStart, 0, false, false);
  check(dense != sub, "Changing prefill mode left all scores unchanged");
  r.reset();
  check(prompt(shorter, 0, 0, false, false) == dense, "Full prefill reused approximate states");
  check(prompt(shorter, SparseStart, 16384, false, true) == sub, "Sparse override changed scores");
  input[shorter - 9] = -1;
  check(r.reuse(std::span(input).first(shorter)) == SparseStart && r.sparse_prompt_tokens() == 0,
        "A media prompt reused an approximate prefix");
  std::cout << "Sparse edits, mixed batch sizes, live resizing and prompt boundaries passed.\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
