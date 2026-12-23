// One layer of synthetic attention, including the unpack and merge kernels.
// Identical K/V and queries are used for both of the 512-row paths.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "kernels.h"
#include "timer.h"
using namespace glimmer;

int main() try {
  Stream s;
  constexpr int Batch = 512;
  Buffer<BF> q(Batch * Q), out(q.size());
  Buffer<unsigned> kv(size_t(MaxContext) * 4 * 20);
  Buffer<float> partial(MaxWarps * 16 * PartialSize);
  Buffer<BF> staging(staging_elements(MaxContext) + 256 * StagedPartial);
  Buffer<int> pos(1);
  Buffer<Branch> branches(MaxVerify);
  std::mt19937 rng(727832);
  std::normal_distribution<float> sample;
  std::vector<BF> query(q.size()), expected(q.size()), actual(q.size()), local(Ring * KV * 2);
  for (auto& v : query) v = sample(rng) * 3.f;
  for (auto& v : local) v = sample(rng);
  q.upload(query.data(), query.size(), s);
  // Use a deterministic binary tree with distinct ancestors in each row.
  Branch tree[MaxVerify]{};
  for (int i = 1; i < MaxVerify; ++i) {
    tree[i] = tree[(i - 1) / 2];
    tree[i].path[++tree[i].depth] = i;
  }
  branches.upload(tree, MaxVerify, s);
  Timer timer;
  std::puts("Microseconds per layer. Tree columns measure target verification.");
  std::puts(
      "     type   length    decode     tree8    tree16    tree32   plain512  staged512    fast512");
  for (bool global : {false, true}) {
    if (global) {
      // Each global head stores 16 code words and four FP16 scale/offset pairs.
      std::vector<unsigned> packed(65536 * 20);
      for (size_t i = 0; i < packed.size(); ++i) packed[i] = i % 20 < 16 ? rng() : 0xc7803000u;
      for (size_t i = 0; i < kv.size(); i += packed.size())
        GPU(cudaMemcpyAsync(kv.get() + i, packed.data(), packed.size() * sizeof(unsigned),
                            cudaMemcpyHostToDevice, s));
      s.sync();
    } else {
      GPU(cudaMemcpyAsync(kv.get(), local.data(), local.size() * sizeof(BF), cudaMemcpyHostToDevice, s));
    }
    for (int len : {512, 2048, 4096, 8192, 32768, 65536, 131072, DefaultContext, 524288, MaxContext}) {
      if (!global && len > Ring) continue;
      std::printf("%9s %8d", global ? "global" : "sliding", len);
      Cache cache{kv.get(), global ? len : Ring};
      for (int n : {1, 8, 16, MaxVerify, Batch}) {
        int start = len - n;
        pos.upload(&start, 1, s);
        auto* paths = n > 1 && n <= MaxVerify ? branches.get() : nullptr;
        auto run = [&](std::span<BF> scratch, bool fast = false) {
          auto call = [&] {
            attention(s, q.get(), out.get(), pos.get(), cache, global, n, len, partial.get(), paths,
                      scratch, {}, false, fast);
          };
          call();
          double warm = timer.measure(s, call, 3);
          return timer.measure(s, call, std::clamp(int(50000 / warm), 3, 10000));
        };
        std::printf(n == Batch ? " %10.2f" : " %9.2f", run({}));
        if (n == Batch && global && len >= 8192) {
          out.download(expected.data(), q.size(), s);
          std::printf(" %10.2f", run({staging.get(), staging.size()}));
          out.download(actual.data(), q.size(), s);
          s.sync();
          check(std::memcmp(expected.data(), actual.data(), out.bytes()) == 0,
                "Staged and direct attention disagree");
          if (len >= FastStart)
            std::printf(" %10.2f", run({staging.get(), staging.size()}, true));
          else
            std::printf("          -");
        }
        std::fflush(stdout);
      }
      if (!global || len < 8192) std::printf("          -          -");
      std::puts("");
    }
  }
  GPU(cudaGetLastError());
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
