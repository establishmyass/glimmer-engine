#include "server.h"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <deque>
#include <iostream>
#include <mutex>
#include <optional>
#include <syncstream>
#include <thread>

#include "http.h"
#include "pool.h"
#include "responses.h"
#include "telemetry.h"

namespace glimmer {
namespace {
using namespace std::chrono_literals;
// Use the same names for model discovery and inference. Some SDKs
// URL-encode a repository slash when fetching an individual model.
bool known_model(std::string name, std::string_view active) {
  if (name.size() > 128) return false;
  auto lower = [](std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
  };
  name = lower(std::move(name));
  std::string_view id = name;
  if (id == "glimmer") return true;
  for (std::string_view prefix : {"meta-models/", "meta-models%2f", "nokeepai/", "nokeepai%2f"})
    if (id.starts_with(prefix)) {
      id.remove_prefix(prefix.size());
      break;
    }
  if (id.ends_with(".gguf")) id.remove_suffix(5);
  if (id == lower(std::string(active))) return true;
  return id == "muse-glimmer-1.5-30b" || id == "muse-glimmer-1.5-30b-int4" ||
         id == "muse-glimmer-1.5-30b-unbound" || id == "muse-glimmer-1.5-30b-unbound-gguf" ||
         id == "muse-glimmer-1.5-30b-unbound-int4-q4_k";
}
Json error(int code, std::string_view message) {
  return Json{{"error", Json{{"message", message},
                             {"type", code >= 500 ? "server_error" : "invalid_request_error"},
                             {"param", nullptr},
                             {"code", code}}}};
}
class Server {
  RuntimeConfig config;
  const Tokenizer& tok;
  Telemetry telemetry;
  const ServerOptions options;
  const std::function<bool()>& stopping;
  std::atomic<int64_t> seq{1};
  EnginePool pool;
  std::string model_id_;
  Json model;
  Json model_info() const {
    Json info = model;
    info["context_length"] = pool.capacity.load();
    return info;
  }
  Json status() {
    auto info = telemetry.read();
    info["status"] = "ok";
    info["model"] = model_id_;

    info["host"] = options.host;
    info["port"] = options.port;
    info["idle_timeout"] = options.idle_timeout;
    info["reasoning_effort"] = options.effort ? Json(*options.effort) : Json(nullptr);
    info["idle_cache"] = config.idle_cache;
    info["ram_cache"] = config.ram_cache;
    info["pid"] = int(getpid());
    info["sparse_prefill"] = config.sparse_prefill;
    info["fast_prefill"] = config.fast_prefill;
    info["draft_mode"] = config.draft;
    pool.report(info);
    return info;
  }
  void generate(Client& c, const Json& request, bool chat, bool responses, std::string_view session) {
    auto serial = seq.fetch_add(1);
    auto created = std::time(nullptr);
    std::string id =
        (chat ? "chatcmpl-" : "cmpl-") + std::to_string(created) + "-" + std::to_string(serial);
    if (!known_model(request.value("model", model_id_), model_id_))
      throw HttpError(404, "Unknown model. Use " + model_id_);
    bool stream = request.value("stream", false);
    std::osyncstream(std::cerr) << id << "  POST "
                                << (responses ? "/v1/responses"
                                    : chat    ? "/v1/chat/completions"
                                              : "/v1/completions")
                                << (stream ? " (stream)" : "") << '\n';
    std::optional<Responses> response;
    if (responses)
      response.emplace(c, request, std::to_string(created) + "_" + std::to_string(serial),
                       int64_t(created), model_id_);
    bool include =
        request.contains("stream_options") && request.at("stream_options").value("include_usage", false);
    bool status = request.value("glimmer_events", false);
    Json base{
        {"id", id},
        {"object", chat ? (stream ? "chat.completion.chunk" : "chat.completion") : "text_completion"},
        {"created", int64_t(created)},
        {"model", model_id_}};
    auto chunk = [&](Json payload, Json finish = {}) {
      Json choice{{"index", 0}, {"finish_reason", std::move(finish)}};
      choice[chat ? "delta" : "text"] = std::move(payload);
      Json obj = base;
      obj["choices"] = Json::Array{std::move(choice)};
      c.event(obj);
    };
    bool started = false;
    Listener sink;
    sink.cancel = [&] {
      if (stopping() || c.gone()) return true;
      if (stream) c.keep_alive();
      return false;
    };
    EnginePool::Ticket ticket(pool, request, session, chat);
    sink.sources = [&] { return ticket.sources(); };
    sink.share_point = [&] { ticket.share_point(); };
    sink.reserve = [&](int prefix, int prompt, int limit) {
      ticket.reserve(prefix, prompt, limit, sink.cancel);
    };
    auto last_report = Clock::now();
    int last_published = -1;
    sink.progress = [&](std::string_view stage, int n, int limit) {
      // Only publish committed prompt positions. The verification tree
      // temporarily moves the live cursor past the last accepted token.
      if (stage == "generate" && !n) {
        ticket.publish(true);
      } else if (stage == "prompt" &&
                 (last_published < 0 || n == limit || n - last_published >= 1024)) {
        ticket.publish(false);
        last_published = n;
      }
      if (seconds(last_report) >= 5) {
        std::osyncstream(std::cerr) << id << "  " << stage << " " << n << "/" << limit << '\n';
        last_report = Clock::now();
      }
      if (!stream) return;
      if (response) return response->begin();
      if (!started && chat) chunk(Json{{"role", "assistant"}, {"content", ""}});
      started = true;
      if (status) c.event(Json{{"glimmer", Json{{"stage", stage}, {"current", n}, {"total", limit}}}});
    };
    if (stream)
      sink.emit = [&](std::string_view s) {
        if (response)
          response->text(s);
        else if (chat)
          chunk(Json{{"content", s}});
        else
          chunk(Json(s));
      };
    auto waiting = Clock::now();
    Result result;
    try {
      Generator& runner = ticket.start(sink.cancel);
      double setup = seconds(waiting);
      double early_wait = ticket.memory_wait_seconds;
      result = runner.run(request, chat, sink);
      result.load_seconds = ticket.load_seconds;
      result.memory_wait_seconds = ticket.memory_wait_seconds;
      result.queue_seconds = ticket.wait_seconds + ticket.memory_wait_seconds;
      result.setup_seconds =
          std::max(0., setup - ticket.load_seconds - ticket.wait_seconds - early_wait);
      // The exact KV budget is known after tokenization. A wait for
      // memory at that point belongs in queue time, counted only once.
      double late_wait = ticket.memory_wait_seconds - early_wait;
      result.total_seconds -= late_wait;
      result.first_token_seconds -= late_wait;
      if (result.first_text_seconds >= 0) result.first_text_seconds -= late_wait;
      result.slot = ticket.index();
      result.live_fork = ticket.live_source && result.forked;
      ticket.finish();
    } catch (const Cancelled&) {
      ticket.abort();
      std::osyncstream(std::cerr) << id << "  cancelled\n";
      throw;
    } catch (const std::exception& e) {
      ticket.abort();
      if (response && stream && c.sent()) return response->failed(e.what());
      throw;
    }
    // IDs need to stay unambiguous across multiple tool rounds.
    int call = 0;
    for (auto& item : result.calls)
      item["id"] = "call_" + std::to_string(created) + "_" + std::to_string(serial) + "_" +
                   std::to_string(call++);
    if (response) {
      response->finish(result);
    } else if (stream) {
      if (!result.calls.empty()) {
        for (size_t i = 0; i < result.calls.size(); ++i) result.calls[i]["index"] = i;
        chunk(Json{{"tool_calls", result.calls}});
      }
      chunk(chat ? Json::object() : Json(""), result.reason);
      if (include || status) {
        base["choices"] = Json::array();
        base["usage"] = result.usage();
        base["timings"] = result.timings();
        c.event(base);
      }
      c.end_stream();
    } else {
      Json choice{{"index", 0}, {"finish_reason", result.reason}, {"logprobs", nullptr}};
      if (chat) {
        Json msg{{"role", "assistant"}, {"content", result.text}};
        if (!result.calls.empty()) {
          msg["tool_calls"] = result.calls;
          if (result.text.empty()) msg["content"] = nullptr;
        }
        choice["message"] = std::move(msg);
      } else
        choice["text"] = result.text;
      base["choices"] = Json::Array{std::move(choice)};
      base["usage"] = result.usage();
      base["timings"] = result.timings();
      c.json(base);
    }
    ticket.complete(result);
    std::osyncstream(std::cerr) << id << "  slot " << result.slot << "  " << result.stats()
                                << "  queued " << int(result.queue_seconds * 1000) << " ms, batch "
                                << result.peak_batch << "\n";
  }
  void route(Client& c, Request& r) {
    if (r.options) {
      c.no_content();
      return;
    }
    if (r.path.starts_with("/v1/") && r.path.ends_with('/')) r.path.pop_back();
    if (!r.post) {
      if (r.path == "/health" || r.path == "/api/status" || r.path == "/healthz") {
        c.json(status());
      } else if (r.path == "/v1/models") {
        std::osyncstream(std::cerr) << "GET /v1/models\n";
        c.json(Json{{"object", "list"}, {"data", Json::Array{model_info()}}});
      } else if (r.path.starts_with("/v1/models/")) {
        if (!known_model(r.path.substr(std::string_view("/v1/models/").size()), model_id_))
          throw HttpError(404, "Unknown model. Use " + model_id_);
        c.json(model_info());
      } else {
        if (r.path == "/") r.path = "/index.html";
        auto asset = web_asset(r.path);
        if (asset.empty()) throw HttpError(404, "Unknown route");
        c.respond(asset, r.path.ends_with(".css")     ? "text/css; charset=utf-8"
                         : r.path.ends_with(".js")    ? "text/javascript; charset=utf-8"
                         : r.path.ends_with(".woff2") ? "font/woff2"
                         : r.path.ends_with(".svg")   ? "image/svg+xml"
                         : r.path.ends_with(".txt")   ? "text/plain; charset=utf-8"
                                                      : "text/html; charset=utf-8");
      }
      return;
    }
    Json req = Json::parse(r.body);
    r.body.clear();
    r.body.shrink_to_fit();
    check(req.is_object(), "Expected a JSON object");
    bool responses = r.path == "/v1/responses" || r.path == "/v1/responses/input_tokens";
    if (responses) responses_input(req);
    // Token counts and inference must render exactly the same prefix.
    if (options.effort && req.contains("messages") &&
        (!req.contains("reasoning_effort") || req.at("reasoning_effort").is_null()))
      req["reasoning_effort"] = *options.effort;
    if (r.path == "/v1/chat/completions" || r.path == "/v1/completions" || r.path == "/v1/responses")
      generate(c, req, r.path != "/v1/completions", responses, r.headers["x-glimmer-session"]);
    else if (r.path == "/api/engine") {
      pool.control(req, [&] { return stopping() || c.gone(); });
      c.json(status());
    } else if (r.path == "/api/tokenize" || r.path == "/tokenize" ||
               r.path == "/v1/responses/input_tokens") {
      Tokens tokens;
      if (req.contains("messages")) {
        tokens = chat_input(req, tok);
        expand_media_tokens(req, tok, tokens, pool.capacity.load(),
                            [&] { return stopping() || c.gone(); });
      } else
        tokens = tok.encode(req.at("content").as_string(), true, req.value("add_special", false));
      if (responses)
        return c.json(Json{{"object", "response.input_tokens"}, {"input_tokens", tokens.size()}});
      Json response{{"count", tokens.size()}};
      if (req.value("return_tokens", true)) response["tokens"] = tokens;
      c.json(response);
    } else
      throw HttpError(404, "Unknown route");
  }

 public:
  Server(RuntimeConfig cfg, const Tokenizer& tokenizer, const ServerOptions& opts,
         const std::function<bool()>& stop)
      : config(cfg), tok(tokenizer), options(opts), stopping(stop), pool(cfg, tokenizer, opts) {
    config.normalize();
    model_id_ = config.model_id();
    if (options.effort) reasoning_strength(*options.effort);
    model = Json{{"id", model_id_},
                 {"object", "model"},
                 {"created", int64_t(std::time(nullptr))},
                 {"owned_by", "local"}};
  }
  void warmup() { pool.load(); }
  void release_if_idle() { pool.release_if_idle(); }
  void handle(int fd) {
    Client c(fd);
    for (int requests = 0;; ++requests) {
      if (requests && (!c.persistent() || !c.wait_readable(30000, stopping))) break;
      std::string target = "request headers";
      auto fail = [&](int code, std::string_view msg) {
        std::osyncstream(std::cerr) << "HTTP " << code << "  " << target
                                    << (msg == "Unknown route" ? "  unknown route"
                                        : code == 404          ? "  unknown model"
                                        : code == 429          ? "  queue full"
                                                               : "")
                                    << '\n';
        if (!c.sent()) {
          if (code == 400 || code == 413) c.close_connection();
          c.json(error(code, msg), code);
        } else {
          c.event(error(code, msg));
          c.end_stream();
          c.close_connection();
        }
      };
      try {
        auto r = c.read();
        // Exclude query strings, request bodies, identifiers and arbitrary
        // binary bytes. A missing endpoint is actionable in a harness log.
        auto path = r.path.substr(0, 128);
        for (char& ch : path)
          if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '/' || ch == '-' || ch == '_' ||
                ch == '.'))
            ch = '_';
        target = (r.options ? "OPTIONS " : r.post ? "POST " : "GET ") + path;
        route(c, r);
      } catch (const Cancelled&) {
        return;
      } catch (const HttpError& e) {
        fail(e.code, e.what());
      } catch (const std::bad_alloc&) {
        c.close_connection();
        fail(500, "Server memory exhausted");
      } catch (const std::exception& e) {
        std::string_view msg = e.what();
        fail(msg.find("cuda") != msg.npos ? 500 : 400, msg);
      }
    }
  }
};

void print_urls(const ServerOptions& options) {
  auto show = [&](const std::string& address) {
    auto base = "http://" + address + ":" + std::to_string(options.port);
    std::cerr << "  Chat " << base << "/   API " << base << "/v1\n";
  };
  if (options.host != "0.0.0.0") return show(options.host);
  show("127.0.0.1");
  ifaddrs* interfaces = nullptr;
  if (getifaddrs(&interfaces) != 0) return;
  std::unique_ptr<ifaddrs, decltype(&freeifaddrs)> owner(interfaces, freeifaddrs);
  for (auto* i = interfaces; i; i = i->ifa_next) {
    if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET || !(i->ifa_flags & IFF_UP) ||
        (i->ifa_flags & IFF_LOOPBACK))
      continue;
    char address[INET_ADDRSTRLEN];
    auto* ip = reinterpret_cast<sockaddr_in*>(i->ifa_addr);
    if (inet_ntop(AF_INET, &ip->sin_addr, address, sizeof(address))) show(address);
  }
}
}  // namespace

int serve(RuntimeConfig cfg, const Tokenizer& tok, const ServerOptions& options,
          const std::function<bool()>& stop) {
  int port = options.port;
  check(port > 0 && port <= 65535, "Port must be between 1 and 65535");
  check(options.idle_timeout >= 0, "Idle timeout must be nonnegative");
  Server server(cfg, tok, options, stop);
  int listener = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, IPPROTO_TCP);
  check(listener >= 0, "Could not create a local socket");
  struct Owner {
    int fd;
    ~Owner() { close(fd); }
  } owner{listener};
  int on = 1;
  setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  check(inet_pton(AF_INET, options.host.c_str(), &addr.sin_addr) == 1,
        "Use an IPv4 address for --host (e.g. 0.0.0.0 or 127.0.0.1)");
  addr.sin_port = htons(port);
  std::string endpoint = options.host + ":" + std::to_string(port);
  if (bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(listener, 32) != 0)
    throw std::runtime_error("Cannot listen on " + endpoint + ". " + std::strerror(errno));
  std::cerr << "Glimmer listening on " << endpoint << " (PID " << getpid() << ")\n"
            << "  Context " << cfg.context << " tokens, fast prefill "
            << (cfg.fast_prefill ? "on" : "off") << ", draft " << cfg.draft << ", idle timeout "
            << options.idle_timeout << " s\n";
  if ((ntohl(addr.sin_addr.s_addr) >> 24) != 127)
    std::cerr << "  No authentication. Only expose this port on trusted networks.\n";
  std::cerr << "  Up to " << options.parallel << " sequences, " << options.queue_limit << " waiting, "
            << (cfg.paged_kv ? "paged" : "fixed") << " KV cache\n";
  if (!options.lazy) server.warmup();
  std::cerr << (options.lazy ? "Glimmer ready. Model loads on first request.\n" : "Glimmer ready.\n");
  print_urls(options);
  const size_t pool_size = size_t(std::max(16, options.parallel + options.queue_limit + 8));
  std::mutex queue_lock;
  std::condition_variable queue_cv;
  std::deque<int> pending_fds;
  size_t active_conns = 0;
  bool shutting_down = false;
  std::vector<std::thread> workers;
  workers.reserve(pool_size);
  for (size_t i = 0; i < pool_size; ++i) {
    workers.emplace_back([&] {
      for (;;) {
        int fd = -1;
        {
          std::unique_lock guard(queue_lock);
          queue_cv.wait(guard, [&] { return shutting_down || !pending_fds.empty(); });
          if (shutting_down && pending_fds.empty()) return;
          fd = pending_fds.front();
          pending_fds.pop_front();
          ++active_conns;
        }
        try {
          server.handle(fd);
        } catch (const Cancelled&) {
        } catch (const std::exception& e) {
          std::cerr << "Connection error: " << e.what() << '\n';
        }
        std::lock_guard guard(queue_lock);
        --active_conns;
      }
    });
  }
  struct PoolGuard {
    std::mutex& lock;
    std::condition_variable& cv;
    std::deque<int>& fds;
    bool& done;
    std::vector<std::thread>& threads;
    ~PoolGuard() {
      {
        std::lock_guard guard(lock);
        done = true;
        for (int fd : fds) close(fd);
        fds.clear();
      }
      cv.notify_all();
      for (auto& t : threads)
        if (t.joinable()) t.join();
    }
  } pool_guard{queue_lock, queue_cv, pending_fds, shutting_down, workers};
  while (!stop()) {
    pollfd f{listener, POLLIN, 0};
    int ready = poll(&f, 1, 200);
    if (ready < 0 && errno == EINTR) continue;
    if (ready < 0) throw std::runtime_error("Socket polling failed");
    server.release_if_idle();
    if (ready == 0) continue;
    int fd = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) continue;
    {
      std::lock_guard guard(queue_lock);
      if (active_conns + pending_fds.size() >= pool_size * 2) {
        close(fd);
        continue;
      }
      pending_fds.push_back(fd);
    }
    queue_cv.notify_one();
  }
  std::cerr << "Stopping Glimmer.\n";
  return 0;
}
}  // namespace glimmer
