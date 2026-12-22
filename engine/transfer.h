#pragma once

#include <array>
#include <future>
#include <memory>

#include "device.h"

namespace glimmer::transfer {
// A small, fixed amount of pinned memory is enough to overlap host reads
// and writes with DMA, even for a multi-GiB shard or prompt snapshot.
inline constexpr size_t Chunk = 2u << 20, Workers = 3;

template <class F>
void parallel(F work) {
  void* staging = nullptr;
  std::unique_ptr<unsigned char[]> pageable;
  auto result = cudaMallocHost(&staging, Chunk * Workers);
  if (result == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    pageable = std::make_unique_for_overwrite<unsigned char[]>(Chunk * Workers);
    staging = nullptr;
  } else
    GPU(result);
  std::unique_ptr<void, decltype(&cudaFreeHost)> pinned(staging, cudaFreeHost);
  auto* buffers = pageable ? pageable.get() : static_cast<unsigned char*>(staging);
  int device = 0;
  GPU(cudaGetDevice(&device));
  auto run = [&](size_t worker) {
    GPU(cudaSetDevice(device));
    Stream stream;
    work(worker, buffers + worker * Chunk, stream);
  };
  std::array<std::future<void>, Workers - 1> workers;
  for (size_t i = 0; i < workers.size(); ++i) workers[i] = std::async(std::launch::async, run, i + 1);
  run(0);
  for (auto& task : workers) task.get();
}
}  // namespace glimmer::transfer
