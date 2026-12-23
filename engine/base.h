#pragma once
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace glimmer {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
inline double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
inline void check(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}
inline constexpr char ModelId[] = "Muse-Glimmer-1.5-30B-INT4";
inline constexpr char GgufRepo[] = "nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF";
inline constexpr char GgufMainFile[] = "Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf";
inline constexpr char GgufVisionFile[] = "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";
inline constexpr char GgufDraftFile[] = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
inline fs::path gguf_model_path() {
  if (const char* root = std::getenv("MODEL_ROOT"); root && *root)
    return fs::path(root) / "GGUF" / GgufRepo;
  const char* home = std::getenv("HOME");
  check(home && *home, "Set HOME, MODEL_ROOT, or GLIMMER_MODEL to locate the checkpoint");
  return fs::path(home) / "Models/GGUF" / GgufRepo;
}
inline fs::path model_path() {
  if (const char* dir = std::getenv("GLIMMER_MODEL"); dir && *dir) return dir;
  const char* home = std::getenv("HOME");
  check(home && *home, "Set HOME or GLIMMER_MODEL to locate the checkpoint");
  auto sf = fs::path(home) / "Models/meta-models/Muse-Glimmer-1.5-30B-INT4";
  if (fs::exists(sf)) return sf;
  auto gg = gguf_model_path();
  if (fs::exists(gg)) return gg;
  return sf;
}
inline std::string read_file(const fs::path& path, size_t limit = 64u << 20) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  check(bool(in), "Cannot open " + path.string());
  auto size = in.tellg();
  check(size >= 0 && size_t(size) <= limit, "Invalid file size for " + path.string());
  std::string bytes(size_t(size), '\0');
  check(bool(in.seekg(0).read(bytes.data(), size)), "Cannot read " + path.string());
  return bytes;
}
inline constexpr int Vocab = 202048, Bos = 200000, Eos = 200001, Eom = 200007, Eot = 200008;
inline constexpr int Start = 200022, Message = 200023, Patch = 200092;
inline constexpr int ToolRole = 21188;  // BPE token for "tool" immediately after Start
inline constexpr int Hidden = 6656, Heads = 32, Dim = 128, KV = 256, Q = 4096, FF = 19968;
inline constexpr int Layers = 52, Window = 2048, Ring = 4096;
inline constexpr int DefaultContext = 262144, MaxContext = 1048576;
inline constexpr size_t MaxTextBytes = 32u << 20;
inline constexpr int MaxBatch = 2048, BlockSize = 16, FeatureCount = 5;
inline constexpr int MaxVerify = 32;
// A verified verbatim span has no tree or branch storage.
inline constexpr int MaxLookup = 128;
}  // namespace glimmer
