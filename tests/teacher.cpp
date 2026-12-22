#include <algorithm>
#include <iostream>
#include <numeric>

#include "runtime.h"
using namespace glimmer;
int main(int argc, char** argv) try {
  Runtime r({});
  if (argc > 1) {
    r.enable_features();
    for (int count : {1, 2, 4, 8, 12, 16, 32, 64, 128, 256, 512}) {
      std::vector<int> ids(count, 432);
      r.reset();
      for (int i = 0; i < 3; ++i) r.step(ids, std::min(count, 16));
      auto t = Clock::now();
      for (int i = 0; i < 6; ++i) r.step(ids, std::min(count, 16));
      std::cout << count << " tokens with " << std::min(count, 16) << " logits. "
                << seconds(t) * 1000 / 6 << " ms\n";
    }
    return 0;
  }
  std::vector<int> ids;
  int id;
  while (std::cin >> id) ids.push_back(id);
  for (size_t start = 0; start < ids.size(); start += BlockSize) {
    auto n = std::min(size_t(BlockSize), ids.size() - start);
    r.step(std::span(ids).subspan(start, n), n);
    for (size_t i = 0; i < n; ++i)
      std::cout.write(reinterpret_cast<const char*>(r.logits(i).data()), Vocab * sizeof(float));
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
