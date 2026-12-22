#include "draft.h"

#include <algorithm>
#include <iostream>
#include <numeric>

#include "tokenizer.h"
using namespace glimmer;
int main(int argc, char** argv) try {
  Runtime engine({});
  Tokenizer tok(model_path());
  draft::Drafter draft(engine);
  auto best = [&](int row = -1) {
    auto values = engine.logits(row);
    return int(std::max_element(values.begin(), values.end()) - values.begin());
  };
  for (auto text :
       {"def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n    if n",
        "The planets of the Solar System are", "0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,"}) {
    auto prompt = tok.encode(text, false, true);
    engine.reset();
    draft.reset();
    engine.step(prompt);
    int anchor = best();
    Tokens output;
    auto begin = Clock::now();
    double draft_time = 0, target_time = 0;
    int blocks = 0, max_count = argc > 1 ? std::stoi(argv[1]) : 128;
    while (int(output.size()) < max_count) {
      int pos = engine.position();
      auto start = Clock::now();
      auto p = draft.propose(anchor);
      draft_time += seconds(start);
      start = Clock::now();
      draft::Tree tree(p, anchor, BlockSize, BlockSize - 1, 1.0f);
      engine.step(std::span(tree.ids).first(BlockSize), BlockSize, nullptr, 0, 0,
                  std::span(tree.paths).first(BlockSize));
      target_time += seconds(start);
      int row = 0;
      for (;;) {
        output.push_back(anchor);
        anchor = best(row);
        int child = tree.child(row, anchor, BlockSize);
        if (child < 0) break;
        row = child;
      }
      engine.commit(tree.paths[row]);
      check(engine.position() > pos, "No anchor");
      ++blocks;
    }
    double elapsed = seconds(begin);
    std::cout << "Prompt " << text << "\n\t" << blocks << " blocks. " << double(output.size()) / blocks
              << " tokens per block. Drafter " << draft_time * 1e3 / blocks << " ms, target "
              << target_time * 1e3 / blocks << " ms. " << output.size() / elapsed << " tok/s.\n"
              << std::flush;
    engine.reset();
    engine.step(prompt);
    for (size_t j = 0; j < output.size(); ++j) {
      check(output[j] == best(), "Draft mismatch at token " + std::to_string(j));
      engine.step(std::span(output).subspan(j, 1));
    }
    std::cout << output.size() << " target predictions identical.\n" << std::flush;
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
