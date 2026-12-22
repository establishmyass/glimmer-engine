#pragma once
#include <optional>

#include "generation.h"
namespace glimmer {
struct ServerOptions {
  std::string host = "0.0.0.0";
  int port = 8080;
  int idle_timeout = 0;
  int parallel = MaxParallel;
  int queue_limit = 5;
  int ram_slots = 5;
  bool lazy = false;
  std::optional<std::string> effort;
};
int serve(RuntimeConfig config, const Tokenizer& tok, const ServerOptions& options,
          const std::function<bool()>& stopping);
std::string_view web_asset(std::string_view path);
}  // namespace glimmer
