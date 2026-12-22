#pragma once
#include "device.h"
namespace glimmer {
struct Timer {
  cudaEvent_t a, b;
  Timer() {
    GPU(cudaEventCreate(&a));
    GPU(cudaEventCreate(&b));
  }
  ~Timer() {
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
  template <class F>
  double measure(Stream& s, F call, int repeats) {
    GPU(cudaEventRecord(a, s));
    for (int i = 0; i < repeats; ++i) call();
    GPU(cudaEventRecord(b, s));
    GPU(cudaEventSynchronize(b));
    float ms;
    GPU(cudaEventElapsedTime(&ms, a, b));
    return 1000. * ms / repeats;
  }
};
}  // namespace glimmer
