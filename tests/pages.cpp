#include "pages.h"

#include <algorithm>
#include <iostream>
#include <numeric>

using namespace glimmer;
namespace {
constexpr size_t Bytes = 80, Stride = size_t(MaxContext) * Bytes;
using Data = std::vector<unsigned char>;

void write(GlobalPages& cache, const Stream& stream, int start, int count, int value) {
  check(cache.writable(start), "Writing into a shared prefix");
  for (size_t i = 0; i < GlobalPages::Columns; ++i)
    GPU(cudaMemsetAsync(static_cast<unsigned char*>(cache.layer(0)) + i * Stride + size_t(start) * Bytes,
                        value, size_t(count) * Bytes, stream));
  stream.sync();
}

void verify(const GlobalPages& cache, const Stream& stream, const Data& expected, int rows, int end,
            int value) {
  size_t n = size_t(end) * Bytes, prefix = size_t(rows) * Bytes;
  Data actual(n * GlobalPages::Columns);
  for (size_t i = 0; i < GlobalPages::Columns; ++i)
    GPU(cudaMemcpyAsync(actual.data() + i * n, static_cast<unsigned char*>(cache.layer(0)) + i * Stride,
                        n, cudaMemcpyDeviceToHost, stream));
  stream.sync();
  for (size_t c = 0; c < GlobalPages::Columns; ++c) {
    auto* p = actual.data() + c * n;
    check(std::equal(p, p + prefix, expected.data() + c * (expected.size() / GlobalPages::Columns)),
          "Shared KV prefix changed");
    check(std::all_of(p + prefix, p + n, [=](int b) { return b == value; }), "Shared KV tail changed");
  }
}
}  // namespace

int main() try {
  Stream stream;
  std::atomic<size_t> savings{0};
  GlobalPages a(&savings), b(&savings), c(&savings);
  size_t stripe = a.needed(1);
  size_t page = stripe / GlobalPages::Columns;
  // On a 4090 a stripe ends partway through a packed token.
  int base = int(page / Bytes), first = base + 1, second = base * 2 + 9, end = base * 2 + 54;
  check(base > 100 && end < MaxContext, "Unexpected mapping granularity");
  Data golden(size_t(end) * Bytes * GlobalPages::Columns);
  for (size_t i = 0; i < golden.size(); ++i)
    golden[i] = static_cast<unsigned char>((i / (end * Bytes)) * 37 + i * 13 + i / 193);
  a.ensure(end);
  auto n = size_t(end) * Bytes;
  for (size_t i = 0; i < GlobalPages::Columns; ++i)
    GPU(cudaMemcpyAsync(static_cast<unsigned char*>(a.layer(0)) + i * Stride, golden.data() + i * n, n,
                        cudaMemcpyHostToDevice, stream));
  stream.sync();
  // A paused decoder must be able to append immediately after sharing,
  // even if the last input token ends in the middle of a page.
  b.share(a, first, &stream);
  check(savings == stripe && b.writable(first) && a.writable(first),
        "Live reader aliased a writable tail");
  b.ensure(end);
  write(a, stream, first, end - first, 199);
  write(b, stream, first, end - first, 29);
  verify(a, stream, golden, first, end, 199);
  verify(b, stream, golden, first, end, 29);
  b.trim(0);
  a.separate(0, stream);
  for (size_t i = 0; i < GlobalPages::Columns; ++i)
    GPU(cudaMemcpyAsync(static_cast<unsigned char*>(a.layer(0)) + i * Stride, golden.data() + i * n, n,
                        cudaMemcpyHostToDevice, stream));
  stream.sync();
  b.share(a, second);
  c.share(b, second);
  check(savings == 6 * stripe && !a.writable(second) && !c.writable(second), "Missing aliases");
  check(b.write_budget(second, end) == stripe && c.write_budget(first, end) == 2 * stripe,
        "Incorrect copy-on-write admission");
  b.separate(second, stream);
  b.ensure(end);
  write(b, stream, second, end - second, 81);
  c.separate(first, stream);
  c.ensure(end);
  write(c, stream, first, end - first, 151);
  check(savings == 3 * stripe, "Incorrect shared page count");
  verify(a, stream, golden, end, end, 0);
  verify(b, stream, golden, second, end, 81);
  verify(c, stream, golden, first, end, 151);
  // The original conversation can also edit a page shared by its children.
  a.separate(base - 5, stream);
  a.ensure(end);
  write(a, stream, base - 5, end - (base - 5), 199);
  verify(a, stream, golden, base - 5, end, 199);
  check(savings == stripe, "Source edit did not detach the right pages");
  a.trim(0);
  verify(b, stream, golden, second, end, 81);
  b.trim(0);
  check(!savings && !c.write_budget(0, end), "Alias survived the original mapping");
  c.separate(0, stream);
  verify(c, stream, golden, first, end, 151);
  check(c.writable(0), "Sole owner cannot write");
  a.share(c, end);
  c.trim(0);
  a.separate(end, stream);
  verify(a, stream, golden, first, end, 151);
  check(!savings, "Retired pages still counted");
  std::cout << "Independent alias writes, partial tokens, edits and source release passed.\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
