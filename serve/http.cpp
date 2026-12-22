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
      auto f = lowercase(r.field);
      if ((f == "host" || f == "origin" || f == "content-type" || f == "x-glimmer-session") &&
          r.req.headers.contains(f))
        return -1;
      r.req.headers[f] = trim(r.value);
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
      r.req.post = llhttp_get_method(p) == HTTP_POST;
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
  pollfd p{fd_, POLLRDHUP, 0};
  return poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLERR | POLLHUP | POLLNVAL));
}
Request Client::read() {
  Parser p;
  std::array<char, 32768> buf;
  size_t wire_bytes = 0;
  auto start = Clock::now();
  while (!p.done) {
    auto n = recv(fd_, buf.data(), buf.size(), 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0 || seconds(start) > 90) throw Cancelled();
    wire_bytes += n;
    auto status = llhttp_execute(&p.parser, buf.data(), n);
    if (p.too_large || wire_bytes > BodyLimit + 1048576)
      throw HttpError(413, "Request exceeds the 64 MiB body limit");
    if (status != HPE_OK && !(status == HPE_PAUSED && p.done))
      throw HttpError(400, "Malformed HTTP request");
    if (p.expect && !p.done) {
      write("HTTP/1.1 100 Continue\r\n\r\n");
      p.expect = false;
    }
  }
  auto& r = p.req;
  if (!r.post && llhttp_get_method(&p.parser) != HTTP_GET) throw HttpError(405, "Expected GET or POST");
  // Even a wildcard listener has a concrete local endpoint after accept().
  // Match that exact address and port without trusting arbitrary DNS names.
  sockaddr_in local{};
  socklen_t size = sizeof(local);
  char address[INET_ADDRSTRLEN];
  if (getsockname(fd_, reinterpret_cast<sockaddr*>(&local), &size) || local.sin_family != AF_INET ||
      !inet_ntop(AF_INET, &local.sin_addr, address, sizeof(address)))
    throw HttpError(500, "Could not identify the server address");
  int port = ntohs(local.sin_port);
  auto host = lowercase(r.headers["host"]);
  auto suffix = ":" + std::to_string(port);
  auto matches = [&](const std::string& name) {
    return host == name + suffix || (port == 80 && host == name);
  };
  bool loopback = (ntohl(local.sin_addr.s_addr) >> 24) == 127;
  if (!matches(address) && !(loopback && (matches("localhost") || matches("0.0.0.0"))))
    throw HttpError(403, "Host must match the server's IPv4 address and port");
  if (r.headers.contains("origin") && lowercase(r.headers["origin"]) != "http://" + host)
    throw HttpError(403, "Cross-origin requests are disabled");
  if (r.post &&
      trim(lowercase(r.headers["content-type"]).substr(0, r.headers["content-type"].find(';'))) !=
          "application/json")
    throw HttpError(415, "Send Content-Type application/json");
  r.path = r.path.substr(0, r.path.find('?'));
  return std::move(p.req);
}
void Client::write(std::string_view bytes) {
  while (!bytes.empty()) {
    auto n = send(fd_, bytes.data(), bytes.size(), MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw Cancelled();
    bytes.remove_prefix(n);
  }
}
void Client::start(int code, std::string_view type, size_t bytes, bool stream) {
  sent_ = true;
  std::string head = "HTTP/1.1 " + std::to_string(code) + " " + description(code) +
                     "\r\nContent-Type: " + std::string(type) +
                     "\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: "
                     "nosniff\r\nX-Frame-Options: DENY\r\n"
                     "Referrer-Policy: no-referrer\r\nContent-Security-Policy: default-src 'self'; "
                     "img-src 'self' data: blob:; "
                     "media-src 'self' blob: data:; style-src 'self'; style-src-attr 'unsafe-inline'; "
                     "frame-ancestors 'none'; base-uri 'none'; object-src 'none'\r\n";
  if (code == 429 || code == 503) head += "Retry-After: 1\r\n";
  if (!stream) head += "Content-Length: " + std::to_string(bytes) + "\r\n";
  write(head + "\r\n");
}
void Client::respond(std::string_view data, std::string_view type, int code) {
  start(code, type, data.size(), false);
  write(data);
}
void Client::json(const Json& obj, int code) {
  respond(obj.dump(), "application/json; charset=utf-8", code);
}
void Client::event(const Json& obj, std::string_view type) {
  if (!sent_) start(200, "text/event-stream; charset=utf-8", 0, true);
  std::string prefix;
  if (!type.empty()) prefix = "event: " + std::string(type) + "\n";
  write(prefix + "data: " + obj.dump() + "\n\n");
  last_event_ = Clock::now();
}
void Client::keep_alive() {
  if (seconds(last_event_) < 5) return;
  // SSE comments are ignored by the SDK. Do not send empty choices,
  // fabricated tokens or local progress objects to standard clients.
  if (!sent_) start(200, "text/event-stream; charset=utf-8", 0, true);
  write(": keep-alive\n\n");
  last_event_ = Clock::now();
}
void Client::end_stream() {
  write("data: [DONE]\n\n");
}
}  // namespace glimmer
