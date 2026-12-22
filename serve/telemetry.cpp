#include "telemetry.h"

#include "device.h"
namespace glimmer {
Telemetry::Telemetry() {
  initialized_ = nvmlInit_v2() == NVML_SUCCESS;
  if (!initialized_) return;
  char bus[32]{};
  if (cudaDeviceGetPCIBusId(bus, sizeof(bus), 0) == cudaSuccess)
    nvmlDeviceGetHandleByPciBusId_v2(bus, &gpu_);
  else
    cudaGetLastError();
}
Telemetry::~Telemetry() {
  if (initialized_) nvmlShutdown();
}
Json Telemetry::read() {
  std::lock_guard guard(lock_);
  Json result = Json::object();
  if (!gpu_) return result;
  char name[NVML_DEVICE_NAME_BUFFER_SIZE]{};
  nvmlMemory_t memory{};
  nvmlUtilization_t usage{};
  unsigned power = 0;
  nvmlTemperature_t temp{nvmlTemperature_v1, NVML_TEMPERATURE_GPU, 0};
  if (nvmlDeviceGetName(gpu_, name, sizeof(name)) == NVML_SUCCESS) result["device"] = name;
  if (nvmlDeviceGetMemoryInfo(gpu_, &memory) == NVML_SUCCESS) {
    result["vram_free"] = memory.free;
    result["vram_total"] = memory.total;
  }
  if (nvmlDeviceGetTemperatureV(gpu_, &temp) == NVML_SUCCESS) result["temperature_c"] = temp.temperature;
  if (nvmlDeviceGetPowerUsage(gpu_, &power) == NVML_SUCCESS) result["watts"] = power / 1000.;
  if (nvmlDeviceGetUtilizationRates(gpu_, &usage) == NVML_SUCCESS) result["gpu_percent"] = usage.gpu;
  return result;
}
}  // namespace glimmer
