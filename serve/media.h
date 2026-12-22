#pragma once
#include <array>

#include "chat.h"
#include "vision.h"
namespace glimmer {
struct Listener;
struct Media {
  bool video;
  int width = 0, height = 0;
  std::vector<std::vector<unsigned char>> frames;
  std::vector<double> times;
  int per_group() const {
    int d = video ? 56 : 28;
    return (width / d) * (height / d);
  }
  int groups() const { return int(frames.size() + 1) / 2; }
};
struct MediaKey {
  std::array<unsigned char, 32> digest;
  bool video;
  int cap, max_frames;
  bool operator==(const MediaKey&) const = default;
};
struct Features {
  // Keep only a digest of each source and the projected visual tokens.
  // Private negative IDs can be reused only across identical layouts.
  std::vector<MediaKey> keys;
  std::vector<Tokens> layout;
  bool committed = false;
  Buffer<BF> data;
  int count = 0;
};
Json local_attachment(const fs::path& file, bool video);
Media decode_media(const std::string& uri, bool video, int cap, int max_frames,
                   const std::function<bool()>& cancel);
void expand_media_tokens(const Json& request, const Tokenizer& tok, Tokens& ids, int capacity,
                         const std::function<bool()>& cancel);
void insert_media(Features& cache, std::unique_ptr<vision::Model>& model, const fs::path& root,
                  cudaStream_t stream, const Json& request, const Tokenizer& tok, Tokens& ids,
                  int capacity, const Listener& sink);
}  // namespace glimmer
