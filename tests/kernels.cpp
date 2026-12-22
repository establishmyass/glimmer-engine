// Isolated GPU checks. Uses manufactured activation rows, never loads model weights.
#include "kernels.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include "draft.h"
using namespace glimmer;
namespace {
float bf(float v) {
  return float(BF(v));
}
float half_round(float v) {
  return float(F16(v));
}
std::mt19937 rng(5832);
template <class T>
Buffer<T> upload(Stream& s, const std::vector<T>& v) {
  Buffer<T> buf(v.size());
  buf.upload(v.data(), v.size(), s);
  return buf;
}
template <class T>
std::vector<T> read(Stream& s, const Buffer<T>& buf) {
  std::vector<T> v(buf.size());
  buf.download(v.data(), v.size(), s);
  s.sync();
  return v;
}
void choice_test(Stream& s) {
  constexpr int n = BlockSize;
  std::vector<float> scores(n * Vocab);
  std::vector<int> order(Vocab);
  std::mt19937 random(221);
  for (int t = 1; t < n; ++t)
    for (int i = 0; i < Vocab; ++i)
      scores[t * Vocab + i] = t == 1 ? -0.f : bf(float(int(random() % 40001) - 20000) * .001f);
  // Ties crossing tiles, repeated all-negative values, partial last tile and signed zero.
  scores[2 * Vocab - 1] = 0.f;
  std::fill_n(scores.begin() + 2 * Vocab, Vocab, -4.f);
  scores[3 * Vocab - 1] = -1.f;
  auto src = upload(s, scores);
  Buffer<Choice> result(n * WideShortlist), partial(n * ChoiceScratch);
  for (int k : {1, Shortlist, WideShortlist}) {
    top_choices(s, src.get(), result.get(), partial.get(), n, k);
    auto found = read(s, result);
    for (int t = 0; t < n; ++t) {
      auto row = scores.data() + t * Vocab;
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + k, order.end(),
                        [&](int i, int j) { return row[i] == row[j] ? i < j : row[i] > row[j]; });
      for (int i = 0; i < k; ++i) {
        auto v = found[t * k + i];
        check(v.id == order[i] && v.score == row[order[i]], "GPU shortlist mismatch");
      }
    }
  }
  std::cout << "GPU top-1, top-64 and top-256 scores and tie order match CPU sorting.\n";
}
void fusion_test(Stream& s) {
  // Compare each fused layer boundary against the original CUDA operations.
  // Include a partial tile and both launch geometries.
  for (int n : {1, 16, 41, 137})
    for (int width : {Hidden, Q, FF}) {
      auto random = [&](int count) {
        std::vector<BF> data(count);
        std::normal_distribution<float> distribution;
        for (auto& v : data) v = distribution(rng);
        return data;
      };
      auto x = random(n * width), y = random(n * width);
      std::fill_n(x.begin(), width, 0.f);
      auto dx = upload(s, x), dy = upload(s, y), before = upload(s, random(width)),
           after = upload(s, random(width));
      Buffer<BF> temp(n * width);
      Buffer<int2> codes((n + 7) / 8 * width);
      Buffer<float> scales(n);
      Buffer<int> sums(n * width / 256);
      Activations a{codes.get(), scales.get(), sums.get()};
      GPU(cudaMemsetAsync(codes.get(), 0x5a, codes.bytes(), s));
      if (width == Hidden) {
        norm(s, dx.get(), dy.get(), after.get(), n, true, true);
        norm(s, dy.get(), temp.get(), before.get(), n, false, true);
        quantize(s, temp.get(), a, n, width);
      } else {
        gate(s, dx.get(), dy.get(), n, width, width == FF);
        quantize(s, dx.get(), a, n, width);
      }
      auto expected = read(s, codes);
      auto reference = read(s, dy);
      auto scale = read(s, scales);
      auto sum = read(s, sums);
      dx.upload(x.data(), x.size(), s);
      dy.upload(y.data(), y.size(), s);
      GPU(cudaMemsetAsync(codes.get(), 0x5a, codes.bytes(), s));
      if (width == Hidden)
        residual_quantize(s, dx.get(), dy.get(), after.get(), before.get(), a, n);
      else
        gate_quantize(s, dx.get(), dy.get(), a, n, width == FF);
      auto actual = read(s, codes);
      check(std::equal(expected.begin(), expected.end(), actual.begin(),
                       [](int2 a, int2 b) { return a.x == b.x && a.y == b.y; }) &&
                scale == read(s, scales) && sum == read(s, sums),
            "Fused quantization mismatch");
      auto result = read(s, dy);
      check(std::equal(reference.begin(), reference.end(), result.begin(),
                       [](BF a, BF b) { return float(a) == float(b); }),
            "Fused residual mismatch");
    }
  std::cout << "Fused residual, normalization, gates and activation codes match staged operations.\n";
}
void draft_attention_test(Stream& s) {
  using draft::KVWidth;
  constexpr int stride = 2 * KVWidth;
  std::vector<BF> q(BlockSize * Q), k(BlockSize * KVWidth), v(k.size()), cache(Ring * stride);
  std::mt19937 random(9008);
  std::normal_distribution<float> norm;
  for (auto buf : {&q, &k, &v, &cache})
    for (auto& x : *buf) x = norm(random);
  auto dq = upload(s, q), dk = upload(s, k), dv = upload(s, v), dc = upload(s, cache);
  Buffer<float> partial(draft::AttentionFloats);
  Buffer<BF> out(q.size());
  double error = 0;
  for (int pos : {0, 173, 768, 2040, Ring + 89}) {
    draft::attend(s, dq.get(), dk.get(), dv.get(), dc.get(), out.get(), pos, partial.get());
    auto results = read(s, out);
    for (int t : {0, 3, 13, 15})
      for (int h : {0, 9, 20, 31}) {
        int g = h / 4 * Dim;
        double mass = 0, acc[Dim] = {};
        for (int j = std::max(0, pos + t - Window + 1); j < pos + BlockSize; ++j) {
          auto kp = j < pos ? cache.data() + j % Ring * stride : k.data() + (j - pos) * KVWidth;
          auto vp = j < pos ? kp + KVWidth : v.data() + (j - pos) * KVWidth;
          double dot = 0;
          for (int d = 0; d < Dim; ++d) dot += float(q[t * Q + h * Dim + d]) * float(kp[g + d]);
          double w = std::exp(dot / std::sqrt(double(Dim)));
          mass += w;
          for (int d = 0; d < Dim; ++d) acc[d] += w * float(vp[g + d]);
        }
        for (int d = 0; d < Dim; ++d) {
          double delta = std::abs(float(results[t * Q + h * Dim + d]) - acc[d] / mass);
          check(std::isfinite(delta), "Nonfinite assistant attention");
          error = std::max(error, delta);
        }
      }
  }
  check(error < .012, "Noncausal DFlash-2 attention disagrees with CPU");
  std::cout << "Maximum assistant attention error " << error << "\n";
}

void dense_test(Stream& s) {
  constexpr int M = 128, K = 768, G = K / 256, N = 256;
  std::vector<unsigned> packed(M * K / 8);
  std::vector<F16> off(M * G), scale(M * G);
  std::vector<BF> x(N * K);
  for (auto& v : packed) v = rng();
  for (auto& v : off) v = -(6 + float(rng() % 1000) * .004f);
  for (auto& v : scale) v = (1 + rng() % 200) * .00013f;
  for (int i = K; i < N * K; ++i) x[i] = std::normal_distribution<float>()(rng);
  auto dc = upload(s, packed);
  auto ds = upload(s, scale), db = upload(s, off);
  auto dx = upload(s, x);
  Matrix w{dc.get(), ds.get(), db.get(), M, K};
  tile_matrix(s, w);
  Buffer<int2> codes(N * K / 8);
  Buffer<float> scales(N);
  Buffer<int> sums(N * G);
  Buffer<BF> out(N * M);
  Activations a{codes.get(), scales.get(), sums.get()};
  std::vector<float> oracle(N * M);
  for (int t = 0; t < N; ++t) {
    float peak = 0;
    for (int d = 0; d < K; ++d) peak = std::max(peak, std::abs(float(x[t * K + d])));
    float act = half_round(std::max(peak / 127.f, 0x1p-24f));
    for (int i = 0; i < M; ++i) {
      float result = 0;
      for (int g = 0; g < G; ++g) {
        int dot = 0, total = 0;
        for (int j = g * 256; j < (g + 1) * 256; ++j) {
          int q = std::clamp(int(std::nearbyint(float(x[t * K + j]) / act)), -127, 127);
          int v = (packed[i * (K / 8) + j / 8] >> (4 * (j % 8))) & 15;
          dot += q * v;
          total += q;
        }
        result = std::fma(std::fma(float(off[i * G + g]), float(total), float(dot)),
                          float(scale[i * G + g]), result);
      }
      oracle[t * M + i] = bf(result * act);
    }
  }
  for (int n : {1,   2,   7,   8,   13,  16,  17,  31,  32,  41,  63,  64,  65,  95,  96, 97,
                128, 129, 144, 145, 168, 169, 185, 191, 192, 193, 220, 224, 225, 255, 256}) {
    quantize(s, dx.get(), a, n, K);
    linear(s, w, a, out.get(), n);
    auto values = read(s, out);
    for (int i = 0; i < n * M; ++i) check(float(values[i]) == oracle[i], "Packed matrix mismatch");
  }
  std::cout << "Packed projections match independent INT8 and fractional-Q4 arithmetic.\n";
}

// Exercise both long-prompt projection grids. Compare every output to a
// separate 256-token projection, including partial bands of weight rows.
void large_dense_test(Stream& s, bool heads) {
  const int k = heads ? 768 : FF;
  const int m = heads ? 2 * (Q + KV) : 1088;
  const int n = heads ? MaxBatch : 512;
  std::mt19937 gen(103);
  std::vector<unsigned> packed(m * k / 8);
  std::vector<F16> off(m * k / 256), scale(off.size());
  std::vector<BF> x(n * k);
  for (auto& v : packed) v = gen();
  std::fill_n(packed.begin(), k / 8, ~0u);
  for (auto& v : off) v = -(4 + float(gen() % 2000) * .004f);
  for (auto& v : scale) v = (1 + gen() % 200) * .00013f;
  for (auto& v : x) v = float(int(gen() % 513) - 256) * .0625f;
  std::fill_n(x.begin(), k, 1.f);
  std::fill_n(x.begin() + k, k, -1.f);
  auto dc = upload(s, packed);
  auto ds = upload(s, scale), db = upload(s, off);
  auto dx = upload(s, x);
  auto matrix = [&](int first, int rows) {
    int g = first * k / 256;
    Matrix w{dc.get() + first * k / 8, ds.get() + g, db.get() + g, rows, k};
    tile_matrix(s, w);
    return w;
  };
  Buffer<int2> codes(n * k / 8);
  Buffer<float> scales(n);
  Buffer<int> sums(n * k / 256);
  Buffer<BF> out(n * m), ref(n * m);
  Activations a{codes.get(), scales.get(), sums.get()};
  DecoderLayer l{};
  quantize(s, dx.get(), a, n, k);
  if (heads) {
    l.query = matrix(0, Q);
    l.gate = matrix(Q, Q);
    l.key = matrix(2 * Q, KV);
    l.value = matrix(2 * Q + KV, KV);
    auto p = out.get();
    project_heads(s, l, a, p, p + n * 2 * Q, p + n * (2 * Q + KV), p + n * Q, n);
  } else {
    l.down = matrix(0, m);
    linear(s, l.down, a, out.get(), n);
  }
  for (int t = 0; t < n; t += 256) {
    quantize(s, dx.get() + t * k, a, 256, k);
    int first = 0;
    auto compare = [&](Matrix w) {
      linear(s, w, a, ref.get() + n * first + t * w.rows, 256);
      first += w.rows;
    };
    if (heads) {
      compare(l.query);
      compare(l.gate);
      compare(l.key);
      compare(l.value);
    } else
      compare(l.down);
  }
  auto actual = read(s, out), expected = read(s, ref);
  for (int i = 0; i < n * m; ++i)
    check(float(actual[i]) == float(expected[i]), "Large projection mismatch");
  std::cout << "Verified " << n * m << " outputs in large packed projection.\n";
}

void local_test(Stream& s, int start, int n) {
  std::vector<BF> q(n * Q), cache(4 * Dim * Ring);
  for (auto& v : q) v = std::normal_distribution<float>()(rng) * 2;
  for (auto& v : cache) v = std::normal_distribution<float>()(rng);
  auto quant = upload(s, q), kv = upload(s, cache);
  Buffer<int> pos(1);
  pos.upload(&start, 1, s);
  Buffer<BF> out(q.size());
  Buffer<float> tmp(MaxWarps * 16 * PartialSize);
  attention(s, quant.get(), out.get(), pos.get(), Cache{kv.get(), Ring}, false, n, start + n, tmp.get());
  auto values = read(s, out);
  float error = 0;
  for (int t = 0; t < n; ++t)
    for (int h = 0; h < Heads; h += 5) {
      int end = start + t + 1, begin = std::max(0, end - Window);
      std::vector<float> scores;
      float peak = -INFINITY;
      for (int j = begin; j < end; ++j) {
        float z = 0;
        for (int i = 0; i < Dim; ++i)
          z += float(q[t * Q + h * Dim + i]) * float(cache[((h / 16) * Ring + j % Ring) * Dim + i]);
        scores.push_back(bf(bf(z) * .08838834764831845f));
        peak = std::max(peak, scores.back());
      }
      double denom = 0;
      for (auto& z : scores) denom += (z = std::exp(z - peak));
      for (int i = 0; i < Dim; ++i) {
        double acc = 0;
        for (int j = begin; j < end; ++j)
          acc += scores[j - begin] * float(cache[((2 + h / 16) * Ring + j % Ring) * Dim + i]);
        float diff = std::abs(float(values[t * Q + h * Dim + i]) - float(acc / denom));
        check(std::isfinite(diff), "Nonfinite local attention");
        error = std::max(error, diff);
      }
    }
  std::cout << "Sliding attention at " << start << " + " << n << " positions. Maximum absolute error "
            << error << "\n";
  check(error < .025f, "Sliding window mismatch");
}
struct PackedHead {
  unsigned words[Dim / 8];
  F16 metadata[Dim / 32][2];
};
static_assert(sizeof(PackedHead) == 80);

// Check the actual packed bytes for nonconstant global K and V rows. The
// reference reconstructs the quantizer on the CPU and computes a full
// floating-point causal softmax directly from the expanded values.
void global_random_test(Stream& stream) {
  constexpr int n = 283, groups = Dim / 32;
  std::vector<BF> q(n * Q), k(n * KV), v(n * KV);
  for (auto& z : q) z = (int(rng() % 27) - 13) * .125f;
  for (auto& z : k) z = (int(rng() % 17) - 8) * .125f;
  for (auto& z : v) z = (int(rng() % 97) - 45) / 11.f;
  auto query = upload(stream, q), key = upload(stream, k), value = upload(stream, v);
  int start = 0;
  Buffer<int> pos(1);
  pos.upload(&start, 1, stream);
  Buffer<PackedHead> packed(4 * n);
  Cache c{packed.get(), n};
  prepare(stream, query.get(), key.get(), value.get(), nullptr, pos.get(), c, true, n);
  auto file = read(stream, packed);
  auto normalize = [](BF* row, float multiplier) {
    float sq = 0;
    for (int d = 0; d < Dim; ++d) sq += float(row[d]) * float(row[d]);
    float inv = 1.f / std::sqrt(sq / Dim + 1e-5f);
    for (int d = 0; d < Dim; ++d) row[d] = bf(bf(float(row[d]) * inv) * multiplier);
  };
  int fractional = 0;
  for (int t = 0; t < n; ++t) {
    for (int h = 0; h < Heads; ++h) normalize(&q[t * Q + h * Dim], 3.87f);
    for (int h = 0; h < 4; ++h) {
      BF* row = (h < 2 ? k : v).data() + t * KV + h % 2 * Dim;
      if (h < 2) normalize(row, 1);
      auto& stored = file[h * n + t];
      for (int g = 0; g < groups; ++g) {
        auto p = row + g * 32;
        auto [lo, hi] = std::minmax_element(p, p + 32, [](BF x, BF y) { return float(x) < float(y); });
        float span = float(*hi) - float(*lo);
        check(span > 0, "Unexpected constant fixture");
        float scale = half_round(span / 15);
        float zero = half_round(float(*lo) / scale);
        fractional += zero != std::round(zero);
        check(scale == float(stored.metadata[g][0]) && zero == float(stored.metadata[g][1]),
              "Global KV half metadata mismatch");
        for (int i = 0; i < 32; ++i) {
          int code = std::clamp(int(std::nearbyint(float(p[i]) / scale - zero)), 0, 15);
          int actual = (stored.words[g * 4 + i / 8] >> (4 * (i % 8))) & 15;
          check(actual == code, "Fractional KV nibble mismatch");
          p[i] = bf((code + zero) * scale);
        }
      }
    }
  }
  check(fractional > n * 4, "Fixture should exercise non-integral offsets");
  auto actual_q = read(stream, query);
  for (size_t i = 0; i < q.size(); ++i)
    check(float(q[i]) == float(actual_q[i]), "Q normalization mismatch");
  Buffer<BF> out(n * Q);
  Buffer<float> tmp(MaxWarps * 16 * PartialSize);
  attention(stream, query.get(), out.get(), pos.get(), c, true, n, n, tmp.get());
  auto values = read(stream, out);
  float error = 0;
  for (int t : {0, 1, 15, 16, 61, 64, 65, 128, 256, n - 1})
    for (int h = 0; h < Heads; h += 3) {
      std::vector<double> scores(t + 1);
      for (int j = 0; j <= t; ++j) {
        float dot = 0;
        for (int d = 0; d < Dim; ++d)
          dot += float(q[t * Q + h * Dim + d]) * float(k[j * KV + (h / 16) * Dim + d]);
        scores[j] = bf(bf(dot) * .08838834764831845f);
      }
      double peak = *std::max_element(scores.begin(), scores.end()), sum = 0;
      for (auto& z : scores) sum += (z = std::exp(z - peak));
      for (int d = 0; d < Dim; ++d) {
        double y = 0;
        for (int j = 0; j <= t; ++j) y += scores[j] * float(v[j * KV + (h / 16) * Dim + d]);
        float diff = std::abs(float(values[t * Q + h * Dim + d]) - float(y / sum));
        check(std::isfinite(diff), "Nonfinite global attention");
        error = std::max(error, diff);
      }
    }
  std::cout << fractional << " fractional offsets verified. Maximum global attention error " << error
            << "\n";
  check(error < .04f, "Global attention does not agree with CPU reference");
}

// A nonconstant prefix reveals a missing or duplicated tile even when
// the global cache is much longer than the verification tree.
void fill_prefix(Stream& s, Buffer<unsigned char>& cache) {
  std::mt19937 random(317);
  std::vector<unsigned> words(8191 * 20);
  for (size_t i = 0; i < words.size(); ++i) {
    // The last four words store two half values, scale 0.125 and offset -7.5.
    words[i] = i % 20 < 16 ? random() : 0xc7803000u;
  }
  size_t bytes = words.size() * sizeof(unsigned);
  for (size_t i = 0; i < cache.bytes(); i += bytes)
    GPU(cudaMemcpyAsync(cache.get() + i, words.data(), std::min(bytes, cache.bytes() - i),
                        cudaMemcpyHostToDevice, s));
  s.sync();
}
void staged_test(Stream& s, int length, int n, int rows = 0) {
  int start = length - n;
  std::vector<BF> q(n * Q);
  for (auto& x : q) x = (int(rng() % 127) - 63) * .1f;
  auto queries = upload(s, q);
  Buffer<BF> out(q.size()), staged(staging_elements(length) + rows * StagedPartial);
  Buffer<unsigned char> cache(size_t(length) * 320);
  fill_prefix(s, cache);
  Cache c{cache.get(), length};
  Buffer<int> pos(1);
  pos.upload(&start, 1, s);
  Buffer<float> tmp(MaxWarps * 16 * PartialSize);
  attention(s, queries.get(), out.get(), pos.get(), c, true, n, length, tmp.get());
  auto expected = read(s, out);
  GPU(cudaMemsetAsync(out.get(), 0xff, out.bytes(), s));
  attention(s, queries.get(), out.get(), pos.get(), c, true, n, length, tmp.get(), nullptr,
            {staged.get(), staged.size()});
  auto actual = read(s, out);
  for (size_t j = 0; j < actual.size(); ++j)
    check(float(expected[j]) == float(actual[j]), "Unpacking a global head changed attention");
  std::cout << "Staged and direct attention agree on " << n << " rows through " << length << ".\n";
  if (start < FastStart) return;
  if (staged.size() < 2 * fast_staging_elements(length))
    staged.resize(2 * fast_staging_elements(length));
  auto run = [&](int offset, int count, int heads = 1) {
    int end = start + offset + count;
    int position = end - count;
    pos.upload(&position, 1, s);
    GPU(cudaMemsetAsync(out.get(), 0xff, out.bytes(), s));
    attention(s, queries.get() + offset * Q, out.get(), pos.get(), c, true, count, end, tmp.get(),
              nullptr, {staged.get(), heads * fast_staging_elements(end)}, {}, false, true);
    return read(s, out);
  };
  auto mixed = run(0, n);
  for (int count : {1, 32, 48, 71, 128, 208, 256}) {
    if (count > n) continue;
    auto paired = run(n - count, count, 2);
    for (int j = 0; j < count * Q; ++j)
      check(float(paired[j]) == float(mixed[(n - count) * Q + j]),
            "Concurrent KV heads changed attention");
  }
  double error = 0., energy = 0.;
  for (size_t i = 0; i < expected.size(); ++i) {
    double a = float(expected[i]), b = float(mixed[i]);
    error += (a - b) * (a - b);
    energy += a * a;
  }
  double relative = std::sqrt(error / energy);
  check(relative < .075, "Mixed attention disagrees with BF16 reference");
  // The first row of a batch must not see any other rows. Include the
  // two sides of a tile boundary, a mid-batch prefix hit and the last row.
  for (int t : {0, 1, 31 - start % 32, 32 - start % 32, n / 2, n - 1}) {
    if (t >= n) continue;
    auto single = run(t, 1);
    for (int j = 0; j < Q; ++j)
      check(float(single[j]) == float(mixed[t * Q + j]), "Mixed attention depends on later rows");
  }
  std::cout << "Mixed causal mask passed. Relative L2 error " << relative << ".\n";
}

// Rank synthetic keys on the CPU. Gather the chosen keys and their matching
// values into a real contiguous cache to check the compact causal mask, the
// dense header and tail, both KV heads and index reuse across two launches.
void sparse_test(Stream& s) {
  constexpr int length = SparseStart + 257, boundary = SparseStart - SparseRecent;
  std::mt19937 random(411);
  std::vector<PackedHead> full(4 * length);
  for (auto& row : full) {
    for (auto& code : row.words) code = random();
    for (auto& pair : row.metadata) {
      pair[0] = .125f;
      pair[1] = -7.5f;
    }
  }
  // A segment of identical keys must select its earliest positions.
  std::fill_n(full.begin() + SparseHeader, SparseSegment, full[0]);
  auto cache = upload(s, full);
  Buffer<SparseIndex> index(1);
  GPU(cudaMemsetAsync(index.get(), 0xff, index.bytes(), s));
  Buffer<float> tmp(MaxWarps * 16 * PartialSize);
  Buffer<int> pos(1);
  SparseRange range{index.get()};
  for (int n : {5, 257}) {
    range.end = n == 5 ? boundary - MaxBatch : boundary;
    int size = length - range.omitted(), start = size - n;
    std::vector<PackedHead> compact(4 * size);
    std::vector<int> chosen[2];
    for (int h = 0; h < 2; ++h) {
      auto put = [&](int to, int from) {
        for (int plane : {h, h + 2}) compact[plane * size + to] = full[plane * length + from];
      };
      for (int t = 0; t < SparseHeader; ++t) put(t, t);
      for (int base = SparseHeader; base < range.end; base += SparseSegment) {
        float means[Dim]{}, scores[SparseSegment]{};
        auto channel = [&](int j, int d) {
          unsigned word = full[h * length + base + j].words[d / 8];
          return (float((word >> (d % 8 * 4)) & 15) - 7.5f) * .125f;
        };
        for (int j = 0; j < SparseSegment; ++j)
          for (int d = 0; d < Dim; ++d) means[d] += channel(j, d) / SparseSegment;
        for (int j = 0; j < SparseSegment; ++j)
          for (int d = 0; d < Dim; ++d) {
            float x = channel(j, d) - means[d];
            scores[j] = std::fma(x, x, scores[j]);
          }
        int order[SparseSegment];
        std::iota(order, order + SparseSegment, 0);
        std::stable_sort(order, order + SparseSegment,
                         [&](int a, int b) { return scores[a] > scores[b]; });
        for (int j = 0; j < SparseSelected; ++j) {
          put(SparseHeader + chosen[h].size(), base + order[j]);
          chosen[h].push_back(base + order[j]);
        }
      }
      for (int t = range.end; t < length; ++t) put(t - range.omitted(), t);
    }
    std::vector<BF> q(n * Q);
    for (auto& x : q) x = (int(random() % 127) - 63) * .1f;
    auto queries = upload(s, q);
    auto dense = upload(s, compact);
    Buffer<BF> out(q.size()), staged(staging_elements(size));
    pos.upload(&start, 1, s);
    attention(s, queries.get(), out.get(), pos.get(), {dense.get(), size}, true, n, size, tmp.get());
    auto expected = read(s, out);
    int absolute = length - n;
    pos.upload(&absolute, 1, s);
    GPU(cudaMemsetAsync(out.get(), 0xff, out.bytes(), s));
    attention(s, queries.get(), out.get(), pos.get(), {cache.get(), length}, true, n, length, tmp.get(),
              nullptr, {staged.get(), staged.size()}, range);
    auto actual = read(s, out);
    auto result = read(s, index);
    check(result[0].start == start && read(s, pos)[0] == absolute, "Incorrect sparse position");
    for (int h = 0; h < 2; ++h)
      check(std::equal(chosen[h].begin(), chosen[h].end(), result[0].keys[h]),
            "Sparse KV selection disagrees with CPU ranking");
    for (size_t j = 0; j < expected.size(); ++j)
      check(float(expected[j]) == float(actual[j]), "Sparse attention disagrees with CPU gather");
    range.ready = range.end;
    attention(s, queries.get(), out.get(), pos.get(), {dense.get(), size}, true, n, size, tmp.get(),
              nullptr, {staged.get(), staged.size()}, {}, false, true);
    auto mixed = read(s, out);
    GPU(cudaMemsetAsync(out.get(), 0xff, out.bytes(), s));
    attention(s, queries.get(), out.get(), pos.get(), {cache.get(), length}, true, n, length, tmp.get(),
              nullptr, {staged.get(), staged.size()}, range, false, true);
    actual = read(s, out);
    for (size_t j = 0; j < mixed.size(); ++j)
      check(float(mixed[j]) == float(actual[j]), "Mixed attention disagrees with CPU gather");
  }
  std::cout << "Incremental sparse selection and compact attention agree with CPU gather.\n";
}
// Exercise both tile groups, an unaligned start and the final address of
// the full context. Read each path independently using single-query attention.
void global_tree_test(Stream& s, int capacity, int n) {
  int start = capacity - n;
  std::vector<BF> q(n * Q), k(n * KV), v(n * KV);
  std::mt19937 random(1999);
  std::normal_distribution<float> normal;
  for (auto* input : {&q, &k, &v})
    for (auto& x : *input) x = normal(random);
  std::vector<Branch> tree(n);
  for (int i = 1; i < n; ++i) {
    tree[i] = tree[i == 1 || i == 31 ? 0 : i - 2];
    tree[i].path[++tree[i].depth] = i;
  }
  auto paths = upload(s, tree);
  auto dq = upload(s, q), dk = upload(s, k), dv = upload(s, v);
  Buffer<BF> out(n * Q);
  Buffer<int> pos(1);
  pos.upload(&start, 1, s);
  Buffer<unsigned char> cache(size_t(capacity) * 320);
  fill_prefix(s, cache);
  Buffer<float> tmp(MaxWarps * 16 * PartialSize);
  Cache c{cache.get(), capacity};
  prepare(s, dq.get(), dk.get(), dv.get(), nullptr, pos.get(), c, true, n);
  // A short suffix can start unaligned, including across a change in the
  // number of reductions. Compare each output against a one-row launch.
  attention(s, dq.get(), out.get(), pos.get(), c, true, n, capacity, tmp.get());
  auto straight = read(s, out);
  GPU(cudaMemsetAsync(out.get(), 0xff, out.bytes(), s));
  for (int i = 0; i < n; ++i) {
    int index = start + i;
    pos.upload(&index, 1, s);
    attention(s, dq.get() + i * Q, out.get() + i * Q, pos.get(), c, true, 1, capacity, tmp.get());
  }
  auto single = read(s, out);
  for (int i = 0; i < n * Q; ++i)
    check(float(single[i]) == float(straight[i]), "Batching a follow-up changed global attention");
  pos.upload(&start, 1, s);
  attention(s, dq.get(), out.get(), pos.get(), c, true, n, capacity, tmp.get(), paths.get());
  auto verified = read(s, out);
  StreamBranch branch;
  Graph verification;
  verification.capture(s, [&] {
    attention(s, dq.get(), out.get(), pos.get(), c, true, n, capacity, tmp.get(), paths.get(), {}, {},
              true, false, &branch);
  });
  for (int rep = 0; rep < 2; ++rep) {
    GPU(cudaMemsetAsync(out.get(), 0xff, out.bytes(), s));
    GPU(cudaMemsetAsync(tmp.get(), 0xff, tmp.bytes(), s));
    GPU(cudaGraphLaunch(verification.exec, s));
    auto concurrent = read(s, out);
    for (int i = 0; i < n * Q; ++i)
      check(float(concurrent[i]) == float(verified[i]), "Parallel verification changed attention");
  }

  for (int leaf = 1; leaf < n; ++leaf) {
    auto b = tree[leaf];
    // Copy the physical K/V rows into their sequential positions. An
    // earlier path can overwrite a sibling, so rebuild the original first.
    pos.upload(&start, 1, s);
    dq.upload(q.data(), q.size(), s);
    prepare(s, dq.get(), dk.get(), dv.get(), nullptr, pos.get(), c, true, n);
    for (int h = 0; h < 4; ++h) {
      auto base = cache.get() + (size_t(h) * capacity + start) * 80;
      for (int i = 1; i <= b.depth; ++i)
        if (i != b.path[i])
          GPU(cudaMemcpyAsync(base + 80 * i, base + 80 * b.path[i], 80, cudaMemcpyDeviceToDevice, s));
    }
    int index = start + b.depth;
    pos.upload(&index, 1, s);
    attention(s, dq.get() + leaf * Q, out.get() + leaf * Q, pos.get(), c, true, 1, capacity, tmp.get());
  }
  auto ordinary = read(s, out);
  for (int i = Q; i < n * Q; ++i)
    check(float(ordinary[i]) == float(verified[i]), "Tree changed global attention");
  std::cout << "Verified " << n << " tree rows through position " << capacity - 1 << ".\n";
}

void global_test(Stream& s, int capacity) {
  constexpr int n = 3;
  // Prefix dequantizes to zero. Near the end, positive, constant-value
  // groups exercise the nonzero fallback used when high == low.
  int start = capacity - n;
  std::vector<BF> q(n * Q, BF(1.f)), k(n * KV, BF(1.f)), v(n * KV);
  for (int t = 0; t < n; ++t)
    for (int i = 0; i < KV; ++i) v[t * KV + i] = float((t + 1) * (i / 128 ? 2 : -1));
  auto dq = upload(s, q), dk = upload(s, k), dv = upload(s, v);
  Buffer<BF> out(q.size());
  Buffer<int> pos(1);
  pos.upload(&start, 1, s);
  Buffer<unsigned char> cache(size_t(capacity) * 320);
  GPU(cudaMemsetAsync(cache.get(), 0, cache.bytes(), s));
  Buffer<float> tmp(MaxWarps * 16 * PartialSize);
  Cache c{cache.get(), capacity};
  prepare(s, dq.get(), dk.get(), dv.get(), nullptr, pos.get(), c, true, n);
  attention(s, dq.get(), out.get(), pos.get(), c, true, n, capacity, tmp.get());
  auto values = read(s, out);
  for (int t = 0; t < n; ++t)
    for (int i = 0; i < Q; ++i) {
      float expected = (1 + .5f * t) * (i >= Q / 2 ? 2.f : -1.f);
      check(std::abs(float(values[t * Q + i]) - expected) < .02f, "Global quantized KV mismatch");
    }
  std::cout << "Causal global attention through position " << capacity - 1 << " passed.\n";
}
}  // namespace
int main(int argc, char** argv) try {
  Stream stream;
  choice_test(stream);
  dense_test(stream);
  large_dense_test(stream, false);
  large_dense_test(stream, true);
  fusion_test(stream);
  draft_attention_test(stream);
  local_test(stream, 0, 33);
  local_test(stream, Window - 2, 8);
  local_test(stream, Ring - 3, 12);
  local_test(stream, Ring - 19, 45);
  local_test(stream, MaxContext - 8, 8);
  global_random_test(stream);
  global_test(stream, 257);
  global_tree_test(stream, 32774, 29);
  global_tree_test(stream, 131074, 7);
  staged_test(stream, 4111, 38);
  staged_test(stream, FastStart + 77, 71);
  sparse_test(stream);
  if (argc == 1) {
    staged_test(stream, 32768 + 199, 513);
    staged_test(stream, 131072 + 1591, 2048);
    staged_test(stream, WidePrefill, 257, 64);
    staged_test(stream, 262137, 2048, 512);
    staged_test(stream, MaxContext - 7, 511, 256);
    // Sibling queries straddle both a 16-key tile and a split-count change.
    global_tree_test(stream, 32768 - 7 + 32, 32);
    global_tree_test(stream, 512 * 495 - 4 + 16, 16);
    global_test(stream, MaxContext);
    global_tree_test(stream, MaxContext - 1, 4);
    global_tree_test(stream, MaxContext, 8);
    global_tree_test(stream, MaxContext, 16);
    global_tree_test(stream, MaxContext - 7, 32);
  }
  GPU(cudaGetLastError());
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
