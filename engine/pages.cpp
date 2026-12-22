#include "pages.h"

#include <cuda.h>

namespace glimmer {
namespace {
void driver(CUresult code, const char* operation) {
  if (code == CUDA_SUCCESS) return;
  const char* message = nullptr;
  cuGetErrorString(code, &message);
  throw std::runtime_error(std::string("cuda ") + operation + " failed. " +
                           (message ? message : "Driver error"));
}
CUmemAllocationProp properties(int device) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  return prop;
}
}  // namespace

// A stripe owns the allocation handles for one page in each KV column.
// Mapping counts exclude the temporary alias used during copy-on-write.
struct GlobalPages::Stripe {
  CUmemGenericAllocationHandle handles[Columns]{};
  std::atomic<unsigned> mappings{0};
  int allocated = 0;
  ~Stripe() {
    for (int i = 0; i < allocated; ++i) cuMemRelease(handles[i]);
  }
};

GlobalPages::GlobalPages(std::atomic<size_t>* savings) : savings_(savings) {
  GPU(cudaGetDevice(&device_));
  auto prop = properties(device_);
  driver(cuMemGetAllocationGranularity(&page_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
         "KV page granularity");
  check(page_ && Stride % page_ == 0, "Unsupported device page size. Use --no-paged-kv");
  pages_.reserve(Stride / page_);
  CUdeviceptr address = 0;
  driver(cuMemAddressReserve(&address, (Stride + page_) * Columns, 0, 0, 0), "KV address reservation");
  base_ = address;
}

void* GlobalPages::layer(int index) const {
  return reinterpret_cast<void*>(base_ + index * 4 * Stride);
}

size_t GlobalPages::needed(int rows) const {
  check(rows >= 0 && rows <= MaxContext, "Invalid KV extent");
  return (size_t(rows) * 80 + page_ - 1) / page_ * page_ * Columns;
}

void GlobalPages::unmap(CUdeviceptr address, size_t stride, int columns) noexcept {
  for (int i = 0; i < columns; ++i) cuMemUnmap(address + i * stride, page_);
}

void GlobalPages::map(const Stripe& stripe, CUdeviceptr address, size_t stride) {
  CUmemAccessDesc access{};
  access.location = properties(device_).location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  int column = 0;
  try {
    while (column < Columns) {
      CUdeviceptr ptr = address + column * stride;
      driver(cuMemMap(ptr, page_, 0, stripe.handles[column], 0), "KV page mapping");
      ++column;
      driver(cuMemSetAccess(ptr, page_, &access, 1), "KV page access");
    }
  } catch (...) {
    unmap(address, stride, column);
    throw;
  }
}

void GlobalPages::append(const std::shared_ptr<Stripe>& stripe) {
  map(*stripe, base_ + pages_.size() * page_, Stride);
  pages_.push_back(stripe);  // capacity reserved with the virtual address range
  if (stripe->mappings.fetch_add(1) && savings_) *savings_ += page_ * Columns;
}

void GlobalPages::drop(size_t count) noexcept {
  while (pages_.size() > count) {
    unmap(base_ + (pages_.size() - 1) * page_, Stride, Columns);
    if (pages_.back()->mappings.fetch_sub(1) > 1 && savings_) *savings_ -= page_ * Columns;
    pages_.pop_back();
  }
  shared_limit_ = std::min(shared_limit_, pages_.size() * page_);
}

void GlobalPages::trim(int rows) {
  drop(needed(rows) / (page_ * Columns));
}

void GlobalPages::ensure(int rows) {
  size_t count = needed(rows) / (page_ * Columns);
  if (pages_.size() >= count) return;
  int current;
  GPU(cudaGetDevice(&current));
  check(current == device_, "KV cache device changed");
  auto prop = properties(device_);
  size_t previous = pages_.size();
  try {
    while (pages_.size() < count) {
      auto stripe = std::make_shared<Stripe>();
      for (int i = 0; i < Columns; ++i) {
        driver(cuMemCreate(&stripe->handles[i], page_, &prop, 0), "KV page allocation");
        ++stripe->allocated;
      }
      append(stripe);
    }
  } catch (...) {
    drop(previous);
    throw;
  }
}

void GlobalPages::share(GlobalPages& source, int rows, const Stream* copy_tail) {
  size_t limit = needed(rows) / Columns;
  check(pages_.empty() && this != &source && source.page_ == page_ && source.device_ == device_ &&
            source.savings_ == savings_ && limit <= source.pages_.size() * page_,
        "Incompatible KV prefix");
  size_t tail = copy_tail ? size_t(rows) * 80 % page_ : 0;
  if (tail) limit -= page_;
  try {
    for (size_t i = 0; i < limit / page_; ++i) append(source.pages_[i]);
    if (tail) {
      // Only completed pages are immutable as a live source advances.
      // Copy the exact byte extent, including any split packed token.
      ensure(rows);
      for (int col = 0; col < Columns; ++col) {
        size_t offset = col * Stride + limit;
        GPU(cudaMemcpyAsync(reinterpret_cast<void*>(base_ + offset),
                            reinterpret_cast<void*>(source.base_ + offset), tail,
                            cudaMemcpyDeviceToDevice, *copy_tail));
      }
      copy_tail->sync();
    }
  } catch (...) {
    if (tail) cudaStreamSynchronize(*copy_tail);
    drop(0);
    throw;
  }
  source.shared_limit_ = std::max(limit, source.shared_limit_);
  shared_limit_ = limit;
}

size_t GlobalPages::write_budget(int prefix, int rows) const {
  check(0 <= prefix && prefix <= rows, "Invalid KV write range");
  size_t count = needed(rows) / (page_ * Columns);
  size_t extra = count > pages_.size() ? count - pages_.size() : 0;
  for (size_t i = size_t(prefix) * 80 / page_; i < std::min(count, shared_limit_ / page_); ++i)
    extra += pages_[i]->mappings.load() > 1;
  return extra * page_ * Columns;
}

void GlobalPages::separate(int prefix, const Stream& stream) {
  if (writable(prefix)) return;
  size_t used = size_t(prefix) * 80;
  size_t start = used / page_, i = start;
  while (i < shared_limit_ / page_ && pages_[i]->mappings.load() == 1) ++i;
  if (i < shared_limit_ / page_) {
    // Discard stale pages beyond the new prefix. A token may straddle
    // the boundary of a page, so preserve the exact byte count per column.
    size_t tail = i == start ? used % page_ : 0;
    auto old = pages_[i];
    drop(i);
    if (tail) {
      ensure(prefix);
      CUdeviceptr alias = base_ + Stride * Columns;
      map(*old, alias, page_);
      try {
        // Each column is a separate mapping. A pitched CUDA copy would
        // span unbacked virtual addresses between those mappings.
        for (int col = 0; col < Columns; ++col)
          GPU(cudaMemcpyAsync(reinterpret_cast<void*>(base_ + col * Stride + i * page_),
                              reinterpret_cast<void*>(alias + col * page_), tail,
                              cudaMemcpyDeviceToDevice, stream));
        stream.sync();
      } catch (...) {
        unmap(alias, page_, Columns);
        throw;
      }
      unmap(alias, page_, Columns);
    }
  }
  shared_limit_ = start * page_;
}

GlobalPages::~GlobalPages() {
  drop(0);
  cuMemAddressFree(base_, (Stride + page_) * Columns);
}
}  // namespace glimmer
