// Time the same projection bundles used in the decoder, rotating through
// enough synthetic packed weights to avoid keeping a single matrix hot.
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

#include "kernels.h"
#include "timer.h"
using namespace glimmer;
int main() try {
  Stream s;
  Buffer<int2> q(MaxBatch * FF / 8);
  Buffer<float> scale(MaxBatch);
  Buffer<int> sums(MaxBatch * FF / 256);
  Buffer<BF> input(MaxBatch * FF), out(MaxBatch * 2 * FF);
  static_assert(MaxVerify * Vocab <= MaxBatch * 2 * FF);
  Buffer<unsigned> w(1536ull * 1024 * 1024 / 4);
  Buffer<F16> param(w.size() / 16);
  std::mt19937 rng(43718);
  std::vector<unsigned> codes(1u << 20);
  for (auto& x : codes) x = rng();
  for (size_t i = 0; i < w.size(); i += codes.size())
    GPU(cudaMemcpyAsync(w.get() + i, codes.data(), codes.size() * sizeof(unsigned),
                        cudaMemcpyHostToDevice, s));
  GPU(cudaMemsetAsync(param.get(), 0x34, param.bytes(), s));
  std::vector<BF> x(FF * 64);
  std::normal_distribution<float> sample;
  for (auto& v : x) v = sample(rng);
  for (size_t i = 0; i < input.size(); i += x.size())
    GPU(cudaMemcpyAsync(input.get() + i, x.data(), x.size() * sizeof(BF), cudaMemcpyHostToDevice, s));
  Activations a{q.get(), scale.get(), sums.get()};
  Timer timer;
  std::puts(
      "Microseconds per projection group, milliseconds for 52 layers plus one vocabulary projection.");
  std::puts(
      "Activation quantization, attention and sampling are excluded. Large batches score one token.");
  std::puts("batch     heads    output   up+gate      down      vocab   total_ms      tok/s");
  for (int n : {1, 8, 16, 32, 64, 128, 256, 512, 1024, MaxBatch}) {
    double total = 0;
    std::printf("%5d", n);
    for (auto [m, k] : {std::pair{2 * (Q + KV), Hidden},
                        {Hidden, Q},
                        {2 * FF, Hidden},
                        {Hidden, FF},
                        {Vocab, Hidden}}) {
      const int rows = m == Vocab && n > MaxVerify ? 1 : n;
      quantize(s, input.get(), a, rows, k);
      const size_t size = size_t(m) * k / 8, count = w.size() / size;
      size_t index = 0;
      auto call = [&] {
        size_t off = size * (index++ % count);
        auto matrix = [&](int row, int extent) {
          size_t first = off + size_t(row) * k / 8;
          return Matrix{w.get() + first, param.get() + first / 16,
                        param.get() + first / 16 + size_t(extent) * k / 256, extent, k};
        };
        auto* y = out.get();
        DecoderLayer layer{};
        if (m == 2 * (Q + KV)) {
          layer.query = matrix(0, Q);
          layer.gate = matrix(Q, Q);
          layer.key = matrix(2 * Q, KV);
          layer.value = matrix(2 * Q + KV, KV);
          project_heads(s, layer, a, y, y + rows * (2 * Q), y + rows * (2 * Q + KV), y + rows * Q, rows);
        } else if (m == 2 * FF) {
          layer.up = matrix(0, FF);
          layer.swish = matrix(FF, FF);
          project_mlp(s, layer, a, y, y + rows * FF, rows);
        } else {
          linear(s, matrix(0, m), a, y, rows);
        }
      };
      call();
      double warm = timer.measure(s, call, 10);
      double us = timer.measure(s, call, std::clamp(int(60000 / warm), 10, 10000));
      total += us * (m == Vocab ? 1 : Layers);
      std::printf(" %9.2f", us);
      std::fflush(stdout);
    }
    std::printf(" %10.2f %10.2f\n", total / 1000, n * 1e6 / total);
  }
  GPU(cudaGetLastError());
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
