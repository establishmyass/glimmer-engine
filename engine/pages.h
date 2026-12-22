#pragma once
#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

#include "kernels.h"

namespace glimmer {
// Use CUDA's virtual address space as the page table. Kernel pointers and
// global head strides stay fixed when pages are added or returned.
class GlobalPages {
 public:
  static constexpr int Columns = Layers / 4 * 4;  // 13 layers, K0, K1, V0, V1
  explicit GlobalPages(std::atomic<size_t>* savings = nullptr);
  GlobalPages(const GlobalPages&) = delete;
  ~GlobalPages();
  void* layer(int index) const;
  size_t bytes() const { return pages_.size() * page_ * Columns; }
  size_t needed(int rows) const;
  void ensure(int rows);
  void trim(int rows);
  // Both slots must be quiescent during sharing. If the source will
  // resume writing, give the reader a private copy of its partial page.
  void share(GlobalPages& source, int rows, const Stream* copy_tail = nullptr);
  size_t write_budget(int prefix, int rows) const;
  bool writable(int position) const { return size_t(position) * 80 >= shared_limit_; }
  void separate(int prefix, const Stream& stream);

 private:
  struct Stripe;
  std::vector<std::shared_ptr<Stripe>> pages_;
  std::atomic<size_t>* savings_;
  void append(const std::shared_ptr<Stripe>& stripe);
  void drop(size_t count) noexcept;
  void map(const Stripe& stripe, unsigned long long address, size_t stride);
  void unmap(unsigned long long address, size_t stride, int columns) noexcept;
  int device_ = 0;
  unsigned long long base_ = 0;
  size_t page_ = 0, shared_limit_ = 0;
  static constexpr size_t Stride = size_t(MaxContext) * 80;
};
}  // namespace glimmer
