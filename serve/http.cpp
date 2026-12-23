#include "http.h"

#include <arpa/inet.h>
#include <llhttp.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>

#include "generation.h"

namespace glimmer {
namespace {
constexpr size_t BodyLimit = 64u << 20, HeaderLimit = 32u << 10;
std::string lowercase(std::string s) {
  for (char& c : s)
    if (c >= 'A' && c <= 'Z') c += 32;
  return s;
}
struct Parser {
  llhttp_t parser{};
  llhttp_settings_t settings{};
  Request req;
  std::string field, value;
  size_t header_bytes = 0, body_hint = 0;
  bool too_large = false, done = false, expect = false;
  static Parser& get(llhttp_t* p) { return *static_cast<Parser*>(p->data); }
  Parser() {
    llhttp_settings_init(&settings);
    settings.on_url = [](llhttp_t* p, const char* data, size_t len) {
      auto& r = get(p);
      if ((r.header_bytes += len) > HeaderLimit) return -1;
      r.req.path.append(data, len);
      return 0;
    };
    settings.on_header_field = [](llhttp_t* p, const char* data, size_t len) {
      auto& r = get(p);
      if ((r.header_bytes += len) > HeaderLimit) return -1;
      r.field.append(data, len);
      return 0;
    };
    settings.on_header_value = [](llhttp_t* p, const char* data, size_t len) {
      auto& r = get(p);
      if ((r.header_bytes += len) > HeaderLimit) return -1;
      r.value.append(data, len);
      return 0;
    };
    settings.on_header_value_complete = [](llhttp_t* p) {
      auto& r = get(p);
      r.req.headers[lowercase(r.field)] = trim(r.value);
      r.field.clear();
      r.value.clear();
      return 0;
    };
    settings.on_headers_complete = [](llhttp_t* p) {
      auto& r = get(p);
      if (p->content_length > BodyLimit) {
        r.too_large = true;
        return -1;
      }
      r.body_hint = std::min<size_t>(p->content_length, 8u << 20);
      r.expect = lowercase(r.req.headers["expect"]) == "100-continue";
      return 0;
    };
    settings.on_body = [](llhttp_t* p, const char* data, size_t len) {
      auto& r = get(p);
      if (len > BodyLimit - r.req.body.size()) {
        r.too_large = true;
        return -1;
      }
      if (r.req.body.empty()) r.req.body.reserve(r.body_hint);
      r.req.body.append(data, len);
      return 0;
    };
    settings.on_message_complete = [](llhttp_t* p) {
      auto& r = get(p);
      r.done = true;
      auto method = llhttp_get_method(p);
      r.req.post = method == HTTP_POST;
      r.req.options = method == HTTP_OPTIONS;
      r.req.keep_alive = llhttp_should_keep_alive(p) != 0;
      return int(HPE_PAUSED);
    };
    llhttp_init(&parser, HTTP_REQUEST, &settings);
    parser.data = this;
  }
};
const char* description(int code) {
  switch (code) {
    case 200:
      return "OK";
    case 204:
      return "No Content";
    case 400:
      return "Bad Request";
    case 403:
      return "Forbidden";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
    case 413:
      return "Content Too Large";
    case 415:
      return "Unsupported Media Type";
    case 429:
      return "Too Many Requests";
    case 503:
      return "Service Unavailable";
    default:
      return "Internal Server Error";
  }
}
}  // namespace

Client::Client(int fd) : fd_(fd) {
  int yes = 1;
  timeval timeout{15, 0};
  setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
  setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
}
Client::~Client() {
  close(fd_);
}
bool Client::gone() const {
  auto now = Clock::now();
  if (last_poll_.time_since_epoch().count() != 0 &&
      std::chrono::duration_cast<std::chrono::milliseconds>(now - last_poll_).count() < 2)
    return false;
  last_poll_ = now;
  pollfd p{fd_, POLLRDHUP, 0};
  return poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLERR | POLLHUP | POLLNVAL));
}
bool Client::wait_readable(int timeout_ms, const std::function<bool()>& stopping) {
  if (rx_pos_ < rx_len_) return true;
  auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  while (!stopping()) {
    auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    if (left <= 0) return false;
    pollfd p{fd_, POLLIN | POLLRDHUP, 0};
    int rc = poll(&p, 1, int(std::min<int64_t>(left, 200)));
    if (rc < 0 && errno == EINTR) continue;
    if (rc < 0) return false;
    if (rc == 0) continue;
    if (p.revents & (POLLERR | POLLNVAL)) return false;
    if (p.revents & (POLLIN | POLLHUP | POLLRDHUP)) {
      char peek = 0;
      auto n = recv(fd_, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
      if (n > 0) return true;
      if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
      return false;
    }
  }
  return false;
}
Request Client::read() {
  sent_ = false;
  stream_ = false;
  persistent_ = false;
  Parser p;
  size_t wire_bytes = 0;
  auto start = Clock::now();
  while (!p.done) {
    if (rx_pos_ == rx_len_) {
      auto n = recv(fd_, rx_buf_.data(), rx_buf_.size(), 0);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0 || seconds(start) > 90) throw Cancelled();
      rx_pos_ = 0;
      rx_len_ = size_t(n);
    }
    const char* chunk = rx_buf_.data() + rx_pos_;
    const size_t avail = rx_len_ - rx_pos_;
    wire_bytes += avail;
    auto status = llhttp_execute(&p.parser, chunk, avail);
    if (p.too_large || wire_bytes > BodyLimit + 1048576) {
      rx_pos_ = rx_len_ = 0;
      throw HttpError(413, "Request exceeds the 64 MiB body limit");
    }
    if (status == HPE_PAUSED && p.done) {
      const char* end = llhttp_get_error_pos(&p.parser);
      if (end && end >= chunk && end < chunk + avail)
        rx_pos_ = size_t(end - rx_buf_.data());
      else
        rx_pos_ = rx_len_ = 0;
      break;
    }
    rx_pos_ = rx_len_ = 0;
    if (status != HPE_OK) throw HttpError(400, "Malformed HTTP request");
    if (p.expect && !p.done) {
      write("HTTP/1.1 100 Continue\r\n\r\n");
      p.expect = false;
    }
  }
  auto& r = p.req;
  persistent_ = r.keep_alive;
  if (!r.post && !r.options && llhttp_get_method(&p.parser) != HTTP_GET)
    throw HttpError(405, "Expected GET, POST or OPTIONS");
  if (r.post && r.headers.contains("content-type") && !r.headers["content-type"].empty()) {
    auto ct = trim(lowercase(r.headers["content-type"]).substr(0, r.headers["content-type"].find(';')));
    if (ct != "application/json") throw HttpError(415, "Send Content-Type application/json");
  }
  r.path = r.path.substr(0, r.path.find('?'));
  return std::move(p.req);
}
void Client::write(std::string_view bytes) {
  while (!bytes.empty()) {
    auto n = send(fd_, bytes.data(), bytes.size(), MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      persistent_ = false;
      throw Cancelled();
    }
    bytes.remove_prefix(n);
  }
}
void Client::write_stream(std::string_view data) {
  if (stream_ && persistent_) {
    char prefix[32];
    int n = std::snprintf(prefix, sizeof(prefix), "%zx\r\n", data.size());
    std::string frame;
    frame.reserve(size_t(n) + data.size() + 2);
    frame.append(prefix, size_t(n));
    frame.append(data);
    frame.append("\r\n");
    write(frame);
  } else {
    write(data);
  }
}
void Client::start(int code, std::string_view type, size_t bytes, bool stream) {
  sent_ = true;
  stream_ = stream;
  bool chunked = stream && persistent_;
  std::string head = "HTTP/1.1 " + std::to_string(code) + " " + description(code) +
                     "\r\nAccess-Control-Allow-Origin: *"
                     "\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS"
                     "\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-Glimmer-Session"
                     "\r\nConnection: " +
                     std::string(persistent_ ? "keep-alive" : "close") +
                     "\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n";
  if (!type.empty()) head += "Content-Type: " + std::string(type) + "\r\n";
  if (code == 429 || code == 503) head += "Retry-After: 1\r\n";
  if (chunked)
    head += "Transfer-Encoding: chunked\r\n";
  else if (!stream)
    head += "Content-Length: " + std::to_string(bytes) + "\r\n";
  write(head + "\r\n");
}
void Client::respond(std::string_view data, std::string_view type, int code) {
  start(code, type, data.size(), false);
  write(data);
}
void Client::no_content() {
  start(204, {}, 0, false);
}
void Client::json(const Json& obj, int code) {
  respond(obj.dump(), "application/json; charset=utf-8", code);
}
void Client::event(const Json& obj, std::string_view type) {
  if (!sent_) start(200, "text/event-stream; charset=utf-8", 0, true);
  std::string payload;
  if (!type.empty()) {
    payload = "event: ";
    payload.append(type);
    payload.push_back('\n');
  }
  payload.append("data: ");
  payload.append(obj.dump());
  payload.append("\n\n");
  write_stream(payload);
  last_event_ = Clock::now();
}
void Client::keep_alive() {
  if (seconds(last_event_) < 5) return;
  // SSE comments are ignored by the SDK. Do not send empty choices,
  // fabricated tokens or local progress objects to standard clients.
  if (!sent_) start(200, "text/event-stream; charset=utf-8", 0, true);
  write_stream(": keep-alive\n\n");
  last_event_ = Clock::now();
}
void Client::end_stream() {
  if (stream_ && persistent_)
    write("e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n");
  else
    write("data: [DONE]\n\n");
}
}  // namespace glimmer
