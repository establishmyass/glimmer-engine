#pragma once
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
};
class Client {
  int fd_;
  bool sent_ = false;
  Clock::time_point last_event_ = Clock::now();
  void write(std::string_view data);
  void start(int code, std::string_view type, size_t bytes, bool stream);

 public:
  explicit Client(int fd);
  Client(const Client&) = delete;
  ~Client();
  bool gone() const;
  bool sent() const { return sent_; }
  Request read();
  void respond(std::string_view data, std::string_view type, int code = 200);
  void json(const Json& obj, int code = 200);
  void event(const Json& obj, std::string_view type = {});
  void keep_alive();
  void end_stream();
};
}  // namespace glimmer
