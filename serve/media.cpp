#include "media.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>

#include "generation.h"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/base64.h>
#include <libavutil/display.h>
#include <libavutil/sha.h>
#include <libswscale/swscale.h>
}
namespace glimmer {
namespace {
using Bytes = std::vector<unsigned char>;
constexpr size_t MediaLimit = 256ull << 20;
constexpr int64_t MaxPixels = 48'000'000;
void avcheck(int code, std::string_view what) {
  if (code >= 0) return;
  char msg[AV_ERROR_MAX_STRING_SIZE];
  av_strerror(code, msg, sizeof(msg));
  throw std::runtime_error(std::string(what) + ". " + msg);
}
struct FrameDecoder {
  AVCodecContext* ctx = nullptr;
  AVPacket* packet = av_packet_alloc();
  AVFrame* frame = av_frame_alloc();
  SwsContext* scaler = nullptr;
  FrameDecoder() = default;
  FrameDecoder(const FrameDecoder&) = delete;
  ~FrameDecoder() {
    sws_freeContext(scaler);
    av_frame_free(&frame);
    av_packet_free(&packet);
    avcodec_free_context(&ctx);
  }
  void open(AVCodecID id, const AVCodecParameters* par = nullptr) {
    const AVCodec* decoder = avcodec_find_decoder(id);
    check(decoder, "No decoder for this media format");
    ctx = avcodec_alloc_context3(decoder);
    check(ctx && packet && frame, "Cannot allocate media decoder");
    if (par) avcheck(avcodec_parameters_to_context(ctx, par), "Invalid video stream");
    ctx->max_pixels = MaxPixels;
    ctx->thread_count = 4;
    ctx->err_recognition = AV_EF_CAREFUL;
    avcheck(avcodec_open2(ctx, decoder, nullptr), "Cannot initialize media decoder");
  }
  Bytes resize_rgb(int w, int h, int rotate) {
    check(frame->width > 0 && frame->height > 0 && int64_t(frame->width) * frame->height <= MaxPixels,
          "Decoded image exceeds the pixel limit");
    int a = rotate % 2 ? h : w, b = rotate % 2 ? w : h;
    scaler = sws_getCachedContext(scaler, frame->width, frame->height, AVPixelFormat(frame->format), a,
                                  b, AV_PIX_FMT_RGB24, SWS_LANCZOS | SWS_ACCURATE_RND, nullptr, nullptr,
                                  nullptr);
    check(scaler, "Could not convert this pixel format to RGB");
    Bytes tmp(size_t(a) * b * 3 + 64);
    unsigned char* output[] = {tmp.data(), nullptr, nullptr, nullptr};
    int stride[] = {a * 3, 0, 0, 0};
    check(sws_scale(scaler, frame->data, frame->linesize, 0, frame->height, output, stride) == b,
          "Incomplete RGB frame");
    tmp.resize(size_t(w) * h * 3);
    if (!rotate) return tmp;
    Bytes result(tmp.size());
    for (int y = 0; y < b; ++y)
      for (int x = 0; x < a; ++x) {
        int xx = rotate == 1 ? b - 1 - y : rotate == 2 ? a - 1 - x : y;
        int yy = rotate == 1 ? x : rotate == 2 ? b - 1 - y : a - 1 - x;
        std::memcpy(result.data() + 3 * (yy * w + xx), tmp.data() + 3 * (y * a + x), 3);
      }
    return result;
  }
};
struct Input {
  std::span<const unsigned char> bytes;
  size_t pos = 0;
  AVIOContext* io = nullptr;
  AVFormatContext* format = nullptr;
  explicit Input(std::span<const unsigned char> source) : bytes(source) {}
  Input(const Input&) = delete;
  ~Input() {
    if (format) avformat_close_input(&format);
    if (io) av_freep(&io->buffer);
    avio_context_free(&io);
  }
  static int read(void* opaque, uint8_t* dst, int n) {
    auto& f = *static_cast<Input*>(opaque);
    size_t len = std::min(f.bytes.size() - f.pos, size_t(n));
    if (!len) return AVERROR_EOF;
    std::memcpy(dst, f.bytes.data() + f.pos, len);
    f.pos += len;
    return int(len);
  }
  static int64_t seek(void* opaque, int64_t offset, int whence) {
    auto& f = *static_cast<Input*>(opaque);
    whence &= ~AVSEEK_FORCE;
    if (whence == AVSEEK_SIZE) return f.bytes.size();
    int64_t base = whence == SEEK_CUR ? f.pos : whence == SEEK_END ? f.bytes.size() : 0;
    if ((whence != SEEK_CUR && whence != SEEK_SET && whence != SEEK_END) || offset < -base ||
        offset > int64_t(f.bytes.size()) - base)
      return AVERROR(EINVAL);
    f.pos = base + offset;
    return f.pos;
  }
  void open() {
    // Accept only self-contained containers. Never give a model request a
    // protocol, filename, external resource loader or playlist interpreter.
    std::string_view data(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    const char* name = nullptr;
    if (bytes.size() >= 12 && data.substr(4, 4) == "ftyp")
      name = "mov";
    else if (data.starts_with("\x1a\x45\xdf\xa3"))
      name = "matroska";
    else if (data.starts_with("RIFF") && data.substr(8, 4) == "AVI ")
      name = "avi";
    else if (data.starts_with("GIF8"))
      name = "gif";
    check(name, "Use an MP4, MOV, WebM, MKV, AVI or GIF video");
    auto* fmt = av_find_input_format(name);
    check(fmt, "Missing FFmpeg demuxer");
    auto* buf = static_cast<unsigned char*>(av_malloc(32768));
    check(buf, "Cannot allocate video I/O buffer");
    io = avio_alloc_context(buf, 32768, 0, this, read, nullptr, seek);
    if (!io) {
      av_free(buf);
      throw std::runtime_error("Cannot allocate video I/O context");
    }
    format = avformat_alloc_context();
    check(format, "Cannot allocate video context");
    format->pb = io;
    format->flags |= AVFMT_FLAG_CUSTOM_IO;
    format->io_open = [](AVFormatContext*, AVIOContext**, const char*, int, AVDictionary**) {
      return AVERROR(EPERM);
    };
    format->max_streams = 32;
    format->max_analyze_duration = 5 * AV_TIME_BASE;
    format->probesize = 5u << 20;
    avcheck(avformat_open_input(&format, nullptr, fmt, nullptr), "Cannot open video");
    avcheck(avformat_find_stream_info(format, nullptr), "Cannot read video metadata");
  }
};
std::pair<int, int> grid(int w, int h, int step, int cap) {
  check(w > 0 && h > 0 && w <= 32768 && h <= 32768 && int64_t(w) * h <= MaxPixels,
        "Invalid media dimensions");
  double tw = double(w) / step, th = double(h) / step;
  if (tw * th > cap) {
    th = std::sqrt(double(cap) * h / w);
    tw = th * w / h;
  }
  int width = 0, height = 0;
  double best = 1e100;
  for (int r : {int(std::floor(th)), int(std::ceil(th))})
    for (int c : {int(std::floor(tw)), int(std::ceil(tw))}) {
      if (r <= 0 || c <= 0 || r * c > cap) continue;
      double delta = std::abs(double(r) / c - double(h) / w);
      if (delta < best) {
        best = delta;
        width = c;
        height = r;
      }
    }
  if (width == 0) {
    width = std::clamp(int(std::round(tw)), 1, cap);
    height = std::clamp(int(std::round(th)), 1, cap / width);
  }
  return {width * step, height * step};
}
Bytes bytes_from_uri(const std::string& uri) {
  size_t comma = uri.find(',');
  check(uri.starts_with("data:") && comma != uri.npos && comma < 128 && comma >= 7 &&
            uri.compare(comma - 7, 7, ";base64") == 0,
        "Only base64 data URLs are accepted for media. Remote URLs and paths are disabled");
  size_t n = uri.size() - comma - 1;
  check(n > 0 && n <= AV_BASE64_SIZE(MediaLimit) && uri.find('\0') == uri.npos,
        "Invalid or oversized attachment");
  Bytes bytes(AV_BASE64_DECODE_SIZE(n) + 4);
  int size = av_base64_decode(bytes.data(), uri.c_str() + comma + 1, bytes.size());
  check(size >= 12 && size_t(size) <= MediaLimit, "Invalid base64 media");
  bytes.resize(size);
  return bytes;
}
Media image(const Bytes& bytes, int cap) {
  std::string_view data(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  AVCodecID id = AV_CODEC_ID_NONE;
  if (data.starts_with("\x89PNG\r\n\x1A\n"))
    id = AV_CODEC_ID_PNG;
  else if (bytes[0] == 255 && bytes[1] == 216)
    id = AV_CODEC_ID_MJPEG;
  else if (data.starts_with("RIFF") && data.substr(8, 4) == "WEBP")
    id = AV_CODEC_ID_WEBP;
  else if (data.starts_with("BM"))
    id = AV_CODEC_ID_BMP;
  else if (data.starts_with("GIF8"))
    id = AV_CODEC_ID_GIF;
  check(id != AV_CODEC_ID_NONE, "Use a PNG, JPEG, WebP, BMP or GIF image");
  FrameDecoder decoder;
  decoder.open(id);
  avcheck(av_new_packet(decoder.packet, bytes.size()), "Cannot allocate image packet");
  std::memcpy(decoder.packet->data, bytes.data(), bytes.size());
  avcheck(avcodec_send_packet(decoder.ctx, decoder.packet), "Cannot decode image");
  int result = avcodec_receive_frame(decoder.ctx, decoder.frame);
  if (result == AVERROR(EAGAIN)) {
    avcheck(avcodec_send_packet(decoder.ctx, nullptr), "Cannot finish image");
    result = avcodec_receive_frame(decoder.ctx, decoder.frame);
  }
  avcheck(result, "Invalid image");
  auto [w, h] = grid(decoder.frame->width, decoder.frame->height, 28, cap);
  Media out{false, w, h};
  out.frames.push_back(decoder.resize_rgb(w, h, 0));
  out.times.push_back(0.);
  return out;
}
Media video(const Bytes& bytes, int cap, int max_frames, const std::function<bool()>& cancel) {
  Input src(bytes);
  src.open();
  int idx = av_find_best_stream(src.format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  avcheck(idx, "No video stream");
  AVStream* st = src.format->streams[idx];
  const auto* par = st->codecpar;
  FrameDecoder decoder;
  decoder.open(par->codec_id, par);
  double fps = av_q2d(av_guess_frame_rate(src.format, st, nullptr));
  if (!std::isfinite(fps) || fps <= 0 || fps > 1000) fps = 2.;
  double duration = st->duration > 0           ? st->duration * av_q2d(st->time_base)
                    : src.format->duration > 0 ? double(src.format->duration) / AV_TIME_BASE
                                               : 0.;
  int64_t frames = st->nb_frames;
  if (frames <= 0 && duration > 0 && duration < 86400)
    frames = std::max(1ll, std::llround(duration * fps));
  check(frames <= 1000000, "Video exceeds the frame limit");
  int rotation = 0;
  const auto* side =
      av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
  if (side && side->size >= 9 * sizeof(int32_t)) {
    double angle = av_display_rotation_get(reinterpret_cast<const int32_t*>(side->data));
    if (std::isfinite(angle)) rotation = (int(std::llround(-angle / 90)) % 4 + 4) % 4;
  }
  Media out{true};
  int count = frames > 0 ? std::min({int(frames), max_frames,
                                     int(std::clamp(2. * frames / fps, 2., double(max_frames)))})
                         : max_frames;
  auto sample = [&](size_t i) -> int64_t {
    if (frames <= 0) return int64_t(i * std::max(1., fps / 2.));
    if (count <= 1) return 0;
    if (int(i) == count - 1) return frames - 1;
    return int64_t((double(frames - 1) / (count - 1)) * i);
  };
  int64_t position = 0;
  while (int(out.frames.size()) < count) {
    if (cancel && cancel()) throw Cancelled();
    int status = av_read_frame(src.format, decoder.packet);
    bool eof = status == AVERROR_EOF;
    if (!eof) {
      avcheck(status, "Cannot read a video packet");
      if (decoder.packet->stream_index != idx) {
        av_packet_unref(decoder.packet);
        continue;
      }
    }
    status = avcodec_send_packet(decoder.ctx, eof ? nullptr : decoder.packet);
    av_packet_unref(decoder.packet);
    if (status == AVERROR_EOF) break;
    avcheck(status, "Error decoding video");
    while (int(out.frames.size()) < count) {
      int rc = avcodec_receive_frame(decoder.ctx, decoder.frame);
      if (rc == AVERROR_EOF || rc == AVERROR(EAGAIN)) break;
      avcheck(rc, "Cannot read decoded video frame");
      if (position >= sample(out.frames.size())) {
        if (!out.width) {
          int w = decoder.frame->width, h = decoder.frame->height;
          if (rotation % 2) std::swap(w, h);
          auto [width, height] = grid(w, h, 56, cap);
          out.width = width;
          out.height = height;
        }
        out.frames.emplace_back(decoder.resize_rgb(out.width, out.height, rotation));
        out.times.push_back(position / fps);
      }
      ++position;
      av_frame_unref(decoder.frame);
    }
    if (eof) break;
  }
  check(!out.frames.empty(), "No frames decoded from video");
  return out;
}
const std::string& uri_for(const Json& p, bool is_video) {
  auto key = is_video ? "video_url" : "image_url";
  const auto& item = p.contains(key)     ? p.at(key)
                     : p.contains("url") ? p.at("url")
                                         : p.at(is_video ? "video" : "image");
  return item.is_object() ? item.at("url").as_string() : item.as_string();
}
}  // namespace
Json local_attachment(const fs::path& file, bool is_video) {
  auto bytes = read_file(file, MediaLimit);
  std::string encoded(AV_BASE64_SIZE(bytes.size()), '\0');
  check(av_base64_encode(encoded.data(), encoded.size(), reinterpret_cast<const uint8_t*>(bytes.data()),
                         bytes.size()),
        "Could not encode file");
  encoded.resize(std::strlen(encoded.c_str()));
  std::string key = is_video ? "video_url" : "image_url";
  return Json{{"type", key}, {key, Json{{"url", "data:application/octet-stream;base64," + encoded}}}};
}
Media decode_media(const std::string& uri, bool is_video, int cap, int max_frames,
                   const std::function<bool()>& cancel) {
  static std::once_flag init;
  std::call_once(init, [] { av_log_set_level(AV_LOG_ERROR); });
  check(cap > 0 && cap <= (is_video ? 256 : 4096), "Invalid visual token cap");
  check(max_frames >= 2 && max_frames <= 600, "max_frames must be from 2 to 600");
  auto bytes = bytes_from_uri(uri);
  if (is_video) return video(bytes, cap, max_frames, cancel);
  return image(bytes, cap);
}

namespace {
struct Source {
  const std::string& uri;
  MediaKey key;
};
std::vector<Source> sources(const Json& req) {
  std::vector<Source> out;
  for (const auto& m : req.at("messages")) {
    if (!m.contains("content") || !m.at("content").is_array()) continue;
    for (const auto& p : m.at("content")) {
      auto& type = p.at("type").as_string();
      bool vid = type == "video" || type == "video_url" || type == "input_video";
      if (!vid && type != "image" && type != "image_url" && type != "input_image") continue;
      check(out.size() < 32, "At most 32 media attachments per request");
      int cap = vid ? req.value("max_video_frame_tokens", 256) : req.value("max_image_tokens", 4096);
      int max_frames = vid ? req.value("max_frames", 600) : 2;
      auto& uri = uri_for(p, vid);
      Source item{uri, {{}, vid, cap, max_frames}};
      std::unique_ptr<AVSHA, decltype(&av_free)> sha(av_sha_alloc(), av_free);
      check(sha && av_sha_init(sha.get(), 256) == 0, "Cannot initialize attachment identity check");
      av_sha_update(sha.get(), reinterpret_cast<const uint8_t*>(uri.data()), uri.size());
      av_sha_final(sha.get(), item.key.digest.data());
      out.push_back(item);
    }
  }
  return out;
}
struct Plan {
  std::vector<Media> items;
  int groups = 0;
};
Plan prepare_media(const std::vector<Source>& src, Features& output, const Tokenizer& tok, int capacity,
                   const std::function<bool()>& cancel) {
  Plan plan;
  size_t memory = 0;
  for (auto& [uri, key] : src) {
    if (cancel && cancel()) throw Cancelled();
    auto item = decode_media(uri, key.video, key.cap, key.max_frames, cancel);
    plan.groups += item.groups();
    memory += item.frames.size() * size_t(item.width) * item.height * 3;
    check(memory <= (2ull << 30), "Decoded media exceeds 2 GiB. Lower max_frames or max_image_tokens");
    check(output.count + item.per_group() * item.groups() < capacity,
          "Visual tokens exceed the context. Reduce max_frames or max_image_tokens");
    Tokens ids;
    ids.push_back(item.video ? 200082 : 200080);
    for (int group = 0; group < item.groups(); ++group) {
      if (item.video) {
        if (group) ids.push_back(200087);
        char timestamp[64];
        std::snprintf(timestamp, sizeof(timestamp), "Time: %.1fs", item.times[group * 2]);
        auto label = tok.encode(timestamp, false);
        ids.insert(ids.end(), label.begin(), label.end());
      }
      for (int i = 0; i < item.per_group(); ++i) ids.push_back(-(++output.count));
    }
    ids.push_back(item.video ? 200083 : 200081);
    output.keys.push_back(key);
    output.layout.push_back(std::move(ids));
    plan.items.push_back(std::move(item));
  }
  return plan;
}
void substitute(Tokens& ids, const Features& media, int capacity) {
  Tokens expanded;
  expanded.reserve(ids.size() + media.count);
  size_t cursor = 0;
  for (int token : ids) {
    if (token != Patch && token != 200091) {
      expanded.push_back(token);
      continue;
    }
    check(cursor < media.layout.size(), "A media placeholder is missing its attachment");
    check(media.keys[cursor].video == (token == 200091), "Media order mismatch");
    auto& part = media.layout[cursor++];
    expanded.insert(expanded.end(), part.begin(), part.end());
  }
  check(cursor == media.layout.size(), "Could not align media inputs");
  check(expanded.size() < size_t(capacity),
        "Media and text exceed the context. Reduce max_frames or max_image_tokens");
  ids = std::move(expanded);
}
}  // namespace

void expand_media_tokens(const Json& req, const Tokenizer& tok, Tokens& ids, int capacity,
                         const std::function<bool()>& cancel) {
  auto files = sources(req);
  if (files.empty()) return;
  Features layout;
  prepare_media(files, layout, tok, capacity, cancel);
  substitute(ids, layout, capacity);
  for (int& id : ids)
    if (id < 0) id = Patch;
}
void insert_media(Features& cache, std::unique_ptr<vision::Model>& model, const fs::path& root,
                  cudaStream_t stream, const Json& req, const Tokenizer& tok, Tokens& ids, int capacity,
                  const Listener& sink) {
  auto stop = [&] {
    if (sink.cancel && sink.cancel()) throw Cancelled();
  };
  stop();
  auto files = sources(req);
  check(!files.empty(), "Missing media attachment");
  if (files.size() == cache.keys.size() &&
      std::equal(files.begin(), files.end(), cache.keys.begin(),
                 [](const Source& src, const MediaKey& key) { return src.key == key; })) {
    substitute(ids, cache, capacity);
    if (sink.progress) sink.progress("vision_cached", cache.count, cache.count);
    return;
  }
  Features output;
  auto plan = prepare_media(files, output, tok, capacity, sink.cancel);
  substitute(ids, output, capacity);
  stop();
  if (sink.progress) sink.progress("vision", 0, plan.groups);
  // Release the old buffer before allocating a replacement. The new keys
  // become usable only after every encoder pass succeeds.
  cache = Features{};
  if (!model) model = std::make_unique<vision::Model>(root);
  output.data.resize(size_t(output.count) * Hidden);
  int index = 0, done = 0;
  for (auto& item : plan.items) {
    for (int i = 0; i < item.groups(); ++i) {
      stop();
      int first = 2 * i, last = std::min(first + 1, int(item.frames.size()) - 1);
      vision::Frames frames{item.width, item.height, item.frames[first], item.frames[last], item.video};
      vision::encode(stream, *model, frames, output.data.get() + size_t(index) * Hidden, [&]() {
        stop();
        return false;
      });
      index += frames.count();
      ++done;
      if (sink.progress) sink.progress("vision", done, plan.groups);
    }
  }
  check(index == output.count, "Incorrect number of visual features");
  cache = std::move(output);
}
}  // namespace glimmer
