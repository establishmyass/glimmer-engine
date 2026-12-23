#include "vision.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include "gguf.h"
using namespace glimmer;
int main(int argc, char** argv) try {
  fs::path root = model_path();
  int argi = 1;
  if (const char* env = std::getenv("GLIMMER_VISION_MODEL"); env && *env) root = env;
  if (argi < argc && std::string_view(argv[argi]) == "--gguf") {
    root = resolve_gguf_path(gguf_model_path(), WeightSet::Vision, true);
    ++argi;
  } else if (argi + 1 < argc && std::string_view(argv[argi]) == "--model") {
    root = argv[argi + 1];
    argi += 2;
  }
  vision::Model model(root);
  Stream stream;
  bool binary = argi < argc;
  for (bool video : {false, true}) {
    constexpr int width = 504, height = 112;
    std::vector<unsigned char> first(width * height * 3), second(first.size());
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
        for (int c = 0; c < 3; ++c) {
          int i = (y * width + x) * 3 + c;
          first[i] = ((x + 3) * (c + 2) + y * (c + 1)) % 256;
          second[i] = video ? ((y + 7) * (c + 1) + x / 2) % 256 : first[i];
        }
    vision::Frames frames{width, height, first, second, video};
    Buffer<BF> features(frames.count() * Hidden);
    auto start = Clock::now();
    vision::Trace trace;
    if (argi + 1 < argc)
      trace = [&](int id, const BF* ptr, size_t n) {
        std::vector<BF> data(n);
        GPU(cudaMemcpyAsync(data.data(), ptr, n * sizeof(BF), cudaMemcpyDeviceToHost, stream));
        stream.sync();
        std::ofstream f(std::string(argv[argi + 1]) + (video ? "/video" : "/image") + std::to_string(id),
                        std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(BF));
      };
    vision::encode(stream, model, frames, features.get(), {}, trace);
    std::vector<BF> values(features.size());
    features.download(values.data(), features.size(), stream);
    stream.sync();
    for (int t = 0; t < frames.count(); ++t) {
      double sq = 0;
      for (int i = 0; i < Hidden; ++i) {
        float v = values[t * Hidden + i];
        sq += v * v;
      }
      check(std::abs(sq / Hidden - 1.) < .01, "Unexpected feature norm");
    }
    if (binary) std::cout.write(reinterpret_cast<const char*>(values.data()), features.bytes());
    std::cerr << (video ? "Frame pair" : "Still image") << " encoded in " << seconds(start) << "s. "
              << frames.count() << " image tokens.\n";
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
