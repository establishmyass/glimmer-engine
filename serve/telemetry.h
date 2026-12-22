#pragma once
#include <nvml.h>

#include <mutex>

#include "json.h"
namespace glimmer {
// NVML can monitor the card even when the CUDA runtime has released the model.
class Telemetry {
  nvmlDevice_t gpu_ = nullptr;
  bool initialized_ = false;
  std::mutex lock_;

 public:
  Telemetry();
  ~Telemetry();
  Json read();
};
}  // namespace glimmer
