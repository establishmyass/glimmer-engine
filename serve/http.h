#pragma once
#include <array>
#include <functional>
#include <map>
#include <string>

#include "chat.h"
namespace glimmer {
struct HttpError : std::runtime_error {
  int code;
  HttpError(int code, const std::string& message) : std::runtime_error(message), code(code) {}
};
struct Request {
  std::string path, body;
  std::map<std::string, std::string> headers;
  bool post = false;
  bool options = false;
  bool keep_alive = false;
};
class Client {
  int fd_;
  bool sent_ = false;
  bool stream_ = false;
  bool persistent_ = false;
  std::array<char, 32768> rx_buf_{};
  size_t rx_pos_ = 0, rx_len_ = 0;
  Clock::time_point last_event_ = Clock::now();
  mutable Clock::time_point last_poll_{};
  void write(std::string_view data);
  void write_stream(std::string_view data);
  void start(int code, std::string_view type, size_t bytes, bool stream);

 public:
  explicit Client(int fd);
  Client(const Client&) = delete;
  ~Client();
  bool gone() const;
  bool sent() const { return sent_; }
  bool persistent() const { return persistent_; }
  void close_connection() { persistent_ = false; }
  bool wait_readable(int timeout_ms, const std::function<bool()>& stopping);
  Request read();
  void respond(std::string_view data, std::string_view type, int code = 200);
  void no_content();
  void json(const Json& obj, int code = 200);
  void event(const Json& obj, std::string_view type = {});
  void keep_alive();
  void end_stream();
};
}  // namespace glimmer
