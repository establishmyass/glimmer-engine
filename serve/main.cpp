#include <unistd.h>

#include <atomic>
#include <charconv>
#include <clocale>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <sstream>
#ifdef GLIMMER_USE_EDITLINE
#include <editline/readline.h>
#endif
#include "generation.h"
#include "server.h"
namespace glimmer {
namespace {
std::atomic<int> interrupted{0};
static_assert(std::atomic<int>::is_always_lock_free);
void signal_handler(int code) {
  interrupted.store(code, std::memory_order_relaxed);
}
const char* help = R"HELP(Glimmer · native INT4 inference on the RTX 4090

  glimmer ask "What is the capital of France?"
  glimmer chat
  glimmer serve            Browser and OpenAI-compatible API, 256K, fast prefill
  glimmer complete "Once upon a time"
  glimmer request --file request.json
  glimmer tokenize "text"

  -p, --prompt TEXT      Prompt or read from stdin if omitted
  -f, --file FILE        UTF-8 prompt or JSON for request
  --image FILE           Attach a local image (repeatable)
  --video FILE           Attach a local video (repeatable)
  --max-frames N         Maximum sampled frames per video (2 to 600)
  --image-tokens N       Image token cap (default 4096)
  -s, --system TEXT      System instructions
  -n, --max-tokens N     Output budget including reasoning (default 4096)
  --effort LEVEL         low, medium, high or xhigh (CLI medium, server takes requests)
  --direct               Start in the final answer channel
  --temperature T        Sampling temperature (default 1, use 0 for greedy)
  --top-k N              Candidate count (default 64, 0 for all)
  --top-p P              Nucleus probability (default 0.95)
  --seed N               Reproducible sampler seed
  --sampler METHOD       auto, cdf or gumbel
  --draft-nodes N        Verification budget (auto=0, 4, 8, 16 or 32)
  --date YYYY-MM-DD      Override today's date in the chat template
  --stop TEXT            Stop string, may repeat
  --context N            Total tokens, e.g. 32768 or 32K (default 256K, max 1M)
  --batch N              Limit prompt chunk size (adaptive, max 2048)
  --no-checkpoints       Disable local KV snapshots for edits in long prompts
  --fast-prefill         INT8/FP8 global attention for long text (on for serve)
  --no-fast-prefill      Use reference prefill precision
  --sparse-prefill       Experimental key selection, may miss details
  -m, --model PATH       INT4 safetensors dir, GGUF dir, or INT4-Q4_K .gguf file
  --gguf                 Use nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF (INT4 QAT)
  --mmproj FILE          Optional INT4 vision projector .gguf (auto-detected in dir)
  --host IPV4            Listen address (default 0.0.0.0, all IPv4 interfaces)
  --port N               HTTP port (default 8080). Use a trusted network.
  --parallel N           Concurrent sequences, 1 to 4 (default 4, allocated on demand)
  --queue N              Extra waiting requests, 0 to 64 (default 5)
  --ram-slots N          Evicted named text sessions to keep in RAM, 0 to 8 (default 5)
  --no-paged-kv          Allocate the whole KV cache for each slot at load
  --start-unloaded       Load weights on first request instead of at startup
  --idle-timeout N       Release GPU memory after N idle seconds (default 0, disabled)
  --idle-cache           Keep one long text prefix in RAM across idle GPU release
  --ram-cache            Keep one displaced long text prompt in RAM during chat switches
  --draft MODE           auto, on or off (default auto)
  --draft-model PATH     Optional matched INT4 assistant dir or dflash .gguf file
  --no-graph             Disable CUDA graph replay
  --json                 Write a JSON response with timings
  -q, --quiet            Suppress progress and timing information

Chat commands include /reset, /effort low, /direct, /stats and /quit.
Use /image FILE, /video FILE or /file FILE before the next question.
)HELP";
int number(std::string value) {
  return Json::parse(value).get<int>();
}
int context_length(std::string_view value) {
  int unit = 1;
  if (value.ends_with('K') || value.ends_with('k')) unit = 1024;
  if (value.ends_with('M') || value.ends_with('m')) unit = 1024 * 1024;
  if (unit != 1) value.remove_suffix(1);
  int n = 0;
  auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
  check(ec == std::errc{} && end == value.data() + value.size() && n > 0 && n <= MaxContext / unit,
        "Context must be between 1 and 1048576 tokens (e.g. 32768, 256K or 1M)");
  return n * unit;
}
struct Args {
  RuntimeConfig config;
  std::string command = "chat", prompt, system;
  Json opts = Json{{"reasoning_effort", "medium"}};
  bool quiet = false, json = false;
  ServerOptions server;
  Json parts = Json::array();
  Args(int argc, char** argv) {
    int i = 1;
    if (i < argc && argv[i][0] != '-') command = argv[i++];
    if (command == "serve") {
      config.fast_prefill = true;
      config.paged_kv = true;
    }
    if (command == "help") {
      std::cout << help;
      std::exit(0);
    }
    for (; i < argc; ++i) {
      std::string arg = argv[i];
      auto next = [&]() -> std::string {
        check(++i < argc, "Missing value for " + arg);
        return argv[i];
      };
      if (arg == "--") {
        for (++i; i < argc; ++i) prompt += (prompt.empty() ? "" : " ") + std::string(argv[i]);
        break;
      }
      if (arg == "-h" || arg == "--help") {
        std::cout << help;
        std::exit(0);
      } else if (arg == "--host") {
        server.host = next();
        if (server.host == "localhost") server.host = "127.0.0.1";
      } else if (arg == "--port")
        server.port = number(next());
      else if (arg == "--parallel")
        server.parallel = number(next());
      else if (arg == "--queue")
        server.queue_limit = number(next());
      else if (arg == "--ram-slots")
        server.ram_slots = number(next());
      else if (arg == "--draft")
        config.draft = next();
      else if (arg == "--draft-model")
        config.draft_root = next();
      else if (arg == "--mmproj")
        config.vision_root = next();
      else if (arg == "--model" || arg == "-m")
        config.root = next();
      else if (arg == "--gguf")
        config.root = gguf_model_path();
      else if (arg == "--context")
        config.context = context_length(next());
      else if (arg == "--batch")
        config.batch = number(next());
      else if (arg == "--start-unloaded")
        server.lazy = true;
      else if (arg == "--idle-timeout")
        server.idle_timeout = number(next());
      else if (arg == "--ram-cache")
        config.ram_cache = true;
      else if (arg == "--idle-cache")
        config.idle_cache = true;
      else if (arg == "--no-graph")
        config.graphs = false;
      else if (arg == "--no-checkpoints")
        config.checkpoints = false;
      else if (arg == "--sparse-prefill")
        config.sparse_prefill = true;
      else if (arg == "--fast-prefill")
        config.fast_prefill = true;
      else if (arg == "--no-fast-prefill")
        config.fast_prefill = false;
      else if (arg == "--no-paged-kv")
        config.paged_kv = false;
      else if (arg == "--prompt" || arg == "-p")
        prompt = next();
      else if (arg == "--file" || arg == "-f")
        prompt = read_file(next());
      else if (arg == "--image" || arg == "--video")
        parts.push_back(local_attachment(next(), arg == "--video"));
      else if (arg == "--max-frames")
        opts["max_frames"] = number(next());
      else if (arg == "--image-tokens")
        opts["max_image_tokens"] = number(next());
      else if (arg == "--system" || arg == "-s")
        system = next();
      else if (arg == "--effort") {
        if (command == "serve")
          server.effort = next();
        else
          opts["reasoning_effort"] = next();
      } else if (arg == "--direct")
        opts["direct"] = true;
      else if (arg == "--max-tokens" || arg == "-n")
        opts["max_tokens"] = number(next());
      else if (arg == "--temperature" || arg == "--temp")
        opts["temperature"] = Json::parse(next());
      else if (arg == "--top-k")
        opts["top_k"] = number(next());
      else if (arg == "--top-p")
        opts["top_p"] = Json::parse(next());
      else if (arg == "--sampler")
        opts["sampler"] = next();
      else if (arg == "--draft-nodes")
        opts["draft_nodes"] = number(next());
      else if (arg == "--seed")
        opts["seed"] = Json::parse(next());
      else if (arg == "--stop")
        opts["stop"].push_back(next());
      else if (arg == "--date")
        opts["current_date"] = next();
      else if (arg == "--quiet" || arg == "-q")
        quiet = true;
      else if (arg == "--json")
        json = true;
      else if (!arg.starts_with('-'))
        prompt += (prompt.empty() ? "" : " ") + arg;
      else
        throw std::runtime_error("Unknown option " + arg);
    }
    if (command == "chat" && !prompt.empty()) command = "ask";
    check(command == "serve" || command == "ask" || command == "chat" || command == "complete" ||
              command == "request" || command == "tokenize",
          "Unknown command. Use glimmer --help");
    if (command != "chat" && command != "serve" && prompt.empty()) {
      if (isatty(STDIN_FILENO)) throw std::runtime_error("Pass a prompt or pipe it through stdin");
      std::ostringstream stream;
      stream << std::cin.rdbuf();
      prompt = stream.str();
    }
  }
};
Json message(const std::string& role, const std::string& content) {
  return Json{{"role", role}, {"content", content}};
}
void describe(const Runtime& engine) {
  auto m = engine.memory();
  std::cerr << engine.config().model_id() << " · " << m.device << " · " << engine.config().context
            << " context · " << (m.free >> 20) << " MiB free\n";
}
bool read_chat(std::string& text, bool tty) {
#ifdef GLIMMER_USE_EDITLINE
  if (tty) {
    std::unique_ptr<char, decltype(&std::free)> line(readline("\nYou › "), std::free);
    if (!line) return false;
    text = line.get();
    if (!text.empty()) add_history(line.get());
    return true;
  }
#endif
  if (tty) std::cout << "\nYou › " << std::flush;
  return bool(std::getline(std::cin, text));
}
}  // namespace

int main_impl(int argc, char** argv) {
  Args args(argc, argv);
  Tokenizer tokenizer(args.config.root);
  if (args.command == "tokenize") {
    std::cout << Json(tokenizer.encode(args.prompt)).dump() << "\n";
    return 0;
  }
  if (args.command == "serve")
    return serve(args.config, tokenizer, args.server, [] { return bool(interrupted); });
  auto start = Clock::now();
  if (!args.quiet) std::cerr << "Loading model…\n";
  Runtime runtime(args.config);
  Generator generator(runtime, tokenizer);
  double load_seconds = seconds(start);
  if (!args.quiet) {
    describe(runtime);
    std::cerr << "Ready in " << seconds(start) << " s.\n";
  }
  bool interactive = args.command == "chat";
  bool tty = interactive && !args.json && isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
#ifdef GLIMMER_USE_EDITLINE
  if (tty) {
    using_history();
    stifle_history(100);
  }
#endif
  Json req = args.opts;
  req["messages"] = Json::array();
  auto reset = [&] {
    generator.clear();
    req["messages"] = Json::array();
    if (!args.system.empty()) req["messages"].push_back(message("system", args.system));
  };
  reset();
  if (interactive) std::cerr << "Enter a message. /reset starts over. /quit exits.\n";
  do {
    if (interrupted.load() == SIGTERM) break;
    interrupted.store(0);
    bool chat = args.command != "complete";
    if (interactive) {
      if (!read_chat(args.prompt, tty)) break;
      if (args.prompt == "/quit" || args.prompt == "/exit") break;
      if (args.prompt.empty()) continue;
      if (args.prompt == "/reset") {
        reset();
        args.parts = Json::array();
#ifdef GLIMMER_USE_EDITLINE
        if (tty) clear_history();
#endif
        std::cerr << "History cleared.\n";
        continue;
      }
      if (args.prompt == "/stats") {
        describe(runtime);
        std::cerr << runtime.position() << " cached tokens\n";
        continue;
      }
      if (args.prompt.starts_with("/effort ")) {
        auto level = trim(args.prompt.substr(8));
        if (level == "low" || level == "medium" || level == "high" || level == "xhigh") {
          req["reasoning_effort"] = level;
          req["direct"] = false;
          std::cerr << "Reasoning effort " << level << '\n';
        } else
          std::cerr << "Choose low, medium, high or xhigh.\n";
        continue;
      }
      if (args.prompt.starts_with("/image ") || args.prompt.starts_with("/video ") ||
          args.prompt.starts_with("/file ")) {
        try {
          auto path = trim(args.prompt.substr(args.prompt.find(' ') + 1));
          check(!path.empty(), "Enter a file path");
          if (args.prompt.starts_with("/file ")) {
            auto text = read_file(path, MaxTextBytes);
            check(text.find('\0') == text.npos, "Attach a UTF-8 text file");
            args.parts.push_back(
                Json{{"type", "text"},
                     {"text", "File " + fs::path(path).filename().string() + "\n\n" + text + "\n\n"}});
          } else
            args.parts.push_back(local_attachment(path, args.prompt.starts_with("/video ")));
          std::cerr << "Attached " << path << " to your next message.\n";
        } catch (const std::exception& e) {
          std::cerr << e.what() << '\n';
        }
        continue;
      }
      if (args.prompt == "/direct") {
        req["direct"] = !req.value("direct", false);
        std::cerr << "Direct answers " << (req.value("direct", false) ? "on" : "off") << "\n";
        continue;
      }
      if (args.prompt == "/help") {
        std::cerr << help;
        continue;
      }
    }
    if (args.command == "request") {
      req = Json::parse(args.prompt);
      chat = req.contains("messages");
    } else if (chat && !args.parts.empty()) {
      args.parts.push_back(Json{{"type", "text"}, {"text", args.prompt}});
      req["messages"].push_back(Json{{"role", "user"}, {"content", std::move(args.parts)}});
      args.parts = Json::array();
    } else if (chat)
      req["messages"].push_back(message("user", args.prompt));
    else
      req["prompt"] = args.prompt;
    Listener sink;
    sink.cancel = [] { return bool(interrupted); };
    bool writing = false, showing = false;
    auto clear_status = [&] {
      if (showing) std::cerr << "\r\033[2K";
      showing = false;
    };
    if (!args.quiet && isatty(STDERR_FILENO) && !args.json) {
      sink.progress = [&](std::string_view stage, int n, int total) {
        if (writing) return;
        clear_status();
        if (stage == "generate")
          std::cerr << "Thinking · " << n << " tokens";
        else if (stage == "draft")
          std::cerr << "Loading DFlash-2…";
        else if (stage == "vision_cached")
          std::cerr << "Reusing visual tokens…";
        else
          std::cerr << (stage == "vision" ? "Encoding media" : "Reading prompt") << " · " << n << "/"
                    << total;
        showing = true;
      };
    }
    if (!args.json)
      sink.emit = [&](std::string_view s) {
        clear_status();
        if (tty && !writing) std::cout << "Glimmer › ";
        writing = true;
        std::cout << s << std::flush;
      };
    try {
      auto r = generator.run(req, chat, sink);
      if (!interactive) r.load_seconds = load_seconds;
      clear_status();
      if (args.json) {
        Json response{{"content", r.text},
                      {"tool_calls", r.calls},
                      {"finish_reason", r.reason},
                      {"usage", r.usage()},
                      {"timings", r.timings()}};
        std::cout << response.dump() << "\n";
      } else {
        if (!r.calls.empty()) std::cout << r.calls.dump();
        std::cout << "\n" << std::flush;
      }
      if (!args.quiet) std::cerr << r.stats() << '\n';
      if (interactive) req["messages"].push_back(message("assistant", r.text));
      if (r.reason == "length" && r.text.empty() && !args.quiet)
        std::cerr << "No final answer within token budget. Increase -n or use --direct.\n";
    } catch (const std::exception& e) {
      clear_status();
      if (!interactive) throw;
      std::cerr << "\n" << e.what() << "\n";
      req["messages"].as_array().pop_back();
    }
  } while (interactive);
  return 0;
}
}  // namespace glimmer

int main(int argc, char** argv) try {
  std::setlocale(LC_CTYPE, "");
  struct sigaction action{};
  action.sa_handler = glimmer::signal_handler;
  sigemptyset(&action.sa_mask);
  sigaction(SIGINT, &action, nullptr);
  sigaction(SIGTERM, &action, nullptr);
  std::signal(SIGPIPE, SIG_IGN);
  return glimmer::main_impl(argc, argv);
} catch (const glimmer::Cancelled& e) {
  std::cerr << "\n" << e.what() << "\n";
  return 130;
} catch (const std::exception& e) {
  std::cerr << "Glimmer error: " << e.what() << "\n";
  return 1;
}
