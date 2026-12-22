#pragma once
#include "json.h"
#include "tokenizer.h"
namespace glimmer {
std::string today();
int reasoning_strength(std::string_view level);
std::string render_chat(const Json& request);
const Json& request_tools(const Json& request);
Tokens chat_input(const Json& request, const Tokenizer& tok, PromptCache* cache = nullptr);
std::string trim(std::string_view s);
std::string render_content(const Json& content);
// Decode one assistant turn. Only to=user and to=commentary bodies can
// reach the content callback. Tool arguments stay structured and inert.
Json parse_tool(std::string_view recipient, std::string_view body, const Json& tools, int index);
class Turn {
 public:
  explicit Turn(bool chat, const Json& tools);
  std::string accept(int id, std::string_view bytes);
  // A guess for target verification. This never emits or commits a tool call.
  Tokens tool_proposal(const Tokenizer&, const Json& request, int anchor, int limit) const;
  Json calls = Json::array();
  int internal_tokens = 0;
  bool done = false;
  bool answering() const { return recipient_ == "user"; }

 private:
  bool chat_;
  const Json& tools_;
  std::string header_, recipient_, tool_, separator_;
};
}  // namespace glimmer
