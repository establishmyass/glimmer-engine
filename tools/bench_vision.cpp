// Measure the complete encoder and projector on RGB data already in RAM.
// With --dump, emit the BF16 features in CSV row order for byte comparisons.
#include <algorithm>
#include <array>
#include <cstdio>
#include <iostream>
#include <string_view>
#include <vector>

#include "vision.h"

using namespace glimmer;
int main(int argc, char** argv) try {
  bool dump = argc == 2 && std::string_view(argv[1]) == "--dump";
  if (argc > 1 && !dump) {
    std::cerr << "Usage: glimmer-vision-bench [--dump > features.bf16]\n";
    return 1;
  }
  vision::Model model(model_path());
  Stream stream;
  constexpr int sizes[][2] = {{28, 28},   {56, 56},   {56, 280},  {168, 224},  {196, 196},  {224, 224},
                              {504, 112}, {364, 252}, {392, 364}, {420, 420},  {448, 448},  {476, 476},
                              {504, 560}, {672, 504}, {896, 896}, {1120, 448}, {1792, 1792}};
  if (!dump) std::puts("width,height,input,tokens,median_ms");
  for (auto [width, height] : sizes) {
    for (bool video : {false, true}) {
      if (video && (width % 56 || height % 56)) continue;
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
      vision::encode(stream, model, frames, features.get());
      if (dump) {
        std::vector<BF> values(features.size());
        features.download(values.data(), features.size(), stream);
        stream.sync();
        std::cout.write(reinterpret_cast<const char*>(values.data()), features.bytes());
        check(std::cout.good(), "Cannot write vision features");
      } else {
        // encode synchronizes the stream before returning.
        std::array<double, 5> times{};
        for (double& ms : times) {
          auto start = Clock::now();
          vision::encode(stream, model, frames, features.get());
          ms = seconds(start) * 1000;
        }
        std::sort(times.begin(), times.end());
        std::printf("%d,%d,%s,%d,%.3f\n", width, height, video ? "video" : "image", frames.count(),
                    times[times.size() / 2]);
      }
    }
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
