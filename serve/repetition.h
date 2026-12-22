#pragma once

#include "tokenizer.h"

namespace glimmer {
// Infer a continuation only from the current answer. A repeated row can
// include counters, indices or line numbers. The target verifies every
// token using the regular sampler, exactly as for a prompt lookup.
class Repetition {
 public:
  std::span<const int> propose(const Tokenizer& tok, std::span<const int> generated, int anchor,
                               int limit, int position);
  void observe(int accepted);

 private:
  int width_ = 0, position_ = 0, retry_ = 0;
  std::array<int, MaxLookup> guesses_{};
};
}  // namespace glimmer
