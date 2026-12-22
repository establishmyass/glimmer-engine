#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <utility>

#include "base.h"
namespace glimmer {
using BF = __nv_bfloat16;
using F16 = __half;

inline void cuda_check(cudaError_t result, const char* what, const char* file, int line) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(file) + "(" + std::to_string(line) + ") " + what + " failed. " +
                             cudaGetErrorString(result));
  }
}
#define GPU(call) ::glimmer::cuda_check((call), #call, __FILE__, __LINE__)

template <class T>
class Buffer {
  T* ptr_ = nullptr;
  size_t n_ = 0;

 public:
  Buffer() = default;
  explicit Buffer(size_t n) { resize(n); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept { swap(other); }
  Buffer& operator=(Buffer&& other) noexcept {
    swap(other);
    return *this;
  }
  ~Buffer() {
    if (ptr_) cudaFree(ptr_);
  }
  void swap(Buffer& other) noexcept {
    std::swap(ptr_, other.ptr_);
    std::swap(n_, other.n_);
  }
  // Optional workspaces can fall back to a smaller algorithm on OOM.
  // Keep the original allocation intact and propagate other CUDA errors.
  bool try_resize(size_t n) {
    if (n == n_) return true;
    check(n <= SIZE_MAX / sizeof(T), "Device allocation size overflow");
    Buffer tmp;
    if (n) {
      auto rc = cudaMalloc(&tmp.ptr_, n * sizeof(T));
      if (rc == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return false;
      }
      GPU(rc);
    }
    tmp.n_ = n;
    swap(tmp);
    return true;
  }
  void resize(size_t n) {
    if (!try_resize(n)) GPU(cudaErrorMemoryAllocation);
  }
  void upload(const T* host, size_t n, cudaStream_t stream) {
    check(n <= n_, "GPU upload exceeds buffer");
    GPU(cudaMemcpyAsync(ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice, stream));
  }
  void download(T* host, size_t n, cudaStream_t stream) const {
    check(n <= n_, "GPU download exceeds buffer");
    GPU(cudaMemcpyAsync(host, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost, stream));
  }
  T* get() const { return ptr_; }
  size_t size() const { return n_; }
  size_t bytes() const { return sizeof(T) * n_; }
};
struct Stream {
  cudaStream_t handle;
  explicit Stream(int priority = 0) {
    GPU(cudaStreamCreateWithPriority(&handle, cudaStreamNonBlocking, priority));
  }
  Stream(const Stream&) = delete;
  ~Stream() { cudaStreamDestroy(handle); }
  operator cudaStream_t() const { return handle; }
  void sync() const { GPU(cudaStreamSynchronize(handle)); }
};
// Capturing the two dependencies makes an independent branch in the
// replay graph. Reuse the events across layers on the inference thread.
class StreamBranch {
  struct Signal {
    cudaEvent_t event;
    Signal() { GPU(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    Signal(const Signal&) = delete;
    ~Signal() { cudaEventDestroy(event); }
    void connect(cudaStream_t before, cudaStream_t after) {
      GPU(cudaEventRecord(event, before));
      GPU(cudaStreamWaitEvent(after, event));
    }
  };
  Stream side_;
  Signal ready_, done_;

 public:
  cudaStream_t begin(cudaStream_t main) {
    ready_.connect(main, side_);
    return side_;
  }
  void join(cudaStream_t main) { done_.connect(side_, main); }
};
struct Graph {
  cudaGraphExec_t exec = nullptr;
  Graph() = default;
  Graph(const Graph&) = delete;
  ~Graph() {
    if (exec) cudaGraphExecDestroy(exec);
  }
  template <class F>
  void capture(cudaStream_t stream, F&& f) {
    GPU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    cudaGraph_t graph = nullptr;
    try {
      f();
    } catch (...) {
      cudaStreamEndCapture(stream, &graph);
      if (graph) cudaGraphDestroy(graph);
      throw;
    }
    GPU(cudaStreamEndCapture(stream, &graph));
    auto result = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    GPU(result);
  }
};
}  // namespace glimmer
