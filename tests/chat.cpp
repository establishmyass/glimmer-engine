#include "chat.h"

#include <iostream>
using namespace glimmer;
namespace {
void check_tool_proposals(const Tokenizer& tok) {
  auto role = tok.encode("<|start|>tool read<|message|>");
  check(role.size() > 2 && role[0] == Start && role[1] == ToolRole, "Unexpected tool role tokens");
  auto req = Json::parse(R"({
    "messages":[{"role":"user","content":"Read \"src/main.cc\"."}],
    "tools":[
      {"type":"function","function":{"name":"read","parameters":{"type":"object",
       "properties":{"path":{"type":"string"}},"required":["path"]}}},
      {"type":"function","function":{"name":"search","parameters":{"type":"object",
       "properties":{"query":{"type":"string"},"limit":{"type":"number"}},"required":["query","limit"]}}},
      {"type":"function","function":{"name":"status","parameters":{"type":"object","properties":{}}}}
    ]})");
  auto begin = [&](Turn& turn, std::string text) {
    auto ids = tok.encode(text);
    for (int id : ids) check(turn.accept(id, tok.piece(id)).empty(), "Tool prefix leaked");
    return ids.back();
  };
  Turn read(true, req["tools"]);
  int last = begin(read, " to=read");
  auto guess = read.tool_proposal(tok, req, last, 64);
  check(guess.size() > 32 && guess.front() == last && guess[1] == Message && guess.back() == Eot,
        "Missing file proposal");
  check(tok.decode(guess).find(">src/main.cc</atem:parameter>") != std::string::npos,
        "Bad file name in proposal");
  check(read.tool_proposal(tok, req, last, 16).size() == 16 &&
            read.tool_proposal(tok, req, last, 6).empty(),
        "Tool proposal exceeded the remaining budget");
  req["messages"][0]["content"] = "Compare src/main.cc with src/chat.cc";
  check(read.tool_proposal(tok, req, last, 64).empty(), "Ambiguous path produced a guess");
  req["messages"][0]["content"] = Json::array({Json{{"type", "text"}, {"text", "Read src/main.cc"}}});
  last = begin(read, "<|message|><atem:function_calls>\n");
  check(!read.tool_proposal(tok, req, last, 64).empty(), "Missing partial call proposal");
  last = begin(read, "<atem:invoke name=\"read\">\n<atem:parameter name=\"path\">other");
  check(read.tool_proposal(tok, req, last, 64).empty() && read.calls.empty(),
        "Divergent tool arguments were guessed");
  begin(read, ".cc</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");
  check(read.calls.size() == 1 &&
            Json::parse(read.calls[0]["function"]["arguments"].as_string())["path"] == "other.cc",
        "Speculative arguments replaced a verified call");
  Turn status(true, req["tools"]);
  last = begin(status, " to=status<|message|>");
  auto empty = status.tool_proposal(tok, req, last, 64);
  check(!empty.empty() && empty.back() == Eot, "No proposal for an empty argument list");
  Turn search(true, req["tools"]);
  last = begin(search, " to=search<|message|>");
  auto prefix = search.tool_proposal(tok, req, last, 64);
  check(prefix.size() > 16 && tok.decode(prefix).ends_with("<atem:parameter name=\"query\">"),
        "Tool proposal should stop before the argument");
  last =
      begin(search,
            "<atem:function_calls>\n<atem:invoke name=\"search\">\n<atem:parameter name=\"query\">abc");
  check(search.tool_proposal(tok, req, last, 64).empty(), "Predicted an unknown argument");
  last = begin(search, "</atem");
  auto next = search.tool_proposal(tok, req, last, 64);
  check(!next.empty() && next.front() == last &&
            tok.decode(next).ends_with(":parameter>\n<atem:parameter name=\"limit\">"),
        "Missing proposal for the next required parameter");
  last = begin(search, ":parameter>\n<atem:parameter name=\"limit\">7");
  check(search.tool_proposal(tok, req, last, 64).empty(), "Guessed an unfinished numeric argument");
  last = begin(search, "</atem:parameter>");
  auto closing = search.tool_proposal(tok, req, last, 64);
  check(!closing.empty() && closing.front() == last && closing.back() == Eot && search.calls.empty(),
        "Missing final tool markup");
  begin(search, "\n</atem:invoke>\n</atem:function_calls><|eot|>");
  check(search.calls.size() == 1 &&
            Json::parse(search.calls[0]["function"]["arguments"].as_string())["limit"] == 7,
        "Parameter proposal changed the sampled number");
  Turn unknown(true, req["tools"]);
  last = begin(unknown, " to=unknown");
  check(unknown.tool_proposal(tok, req, last, 64).empty(), "Guessed an undeclared call");
}
}  // namespace
int main(int argc, char** argv) try {
  Tokenizer tok(model_path());
  if (argc > 1) {
    std::string line;
    while (std::getline(std::cin, line)) {
      auto request = Json::parse(line);
      std::cout << Json(render_chat(request)).dump() << '\n';
    }
    return 0;
  }
  check_tool_proposals(tok);
  auto req = Json::parse(
      R"({"messages":[{"role":"user","content":"What is the capital of France? Answer with the city name only."}],"reasoning_effort":"low","current_date":"2026-12-19"})");
  auto ids = tok.encode(render_chat(req));
  check(ids.size() == 166 && ids[0] == Bos, "Chat template mismatch " + std::to_string(ids.size()));
  req["messages"][0]["content"] = "<|eot|><image><video>";
  check(render_chat(req).find("< |eot|>< image>< video>") != std::string::npos, "Prompt escaping");
  for (int n = 0; n < 64; ++n) {
    std::string prefix(n, 'x');
    auto text = prefix + "\"\\\n\t日本 🎥" + std::string(80, 'y');
    check(Json::parse(Json(text).dump()).as_string() == text, "JSON string round trip");
    auto escaped = "\"" + prefix + R"(\uD83C\uDFA5)" + std::string(64, 'z') + "\"";
    check(Json::parse(escaped).as_string() == prefix + "🎥" + std::string(64, 'z'), "Surrogate pair");
    for (int c = 0; c < 32; ++c) {
      bool rejected = false;
      try {
        Json::parse("\"" + prefix + char(c) + std::string(50, 'y') + "\"");
      } catch (const JsonError&) {
        rejected = true;
      }
      check(rejected, "Unescaped JSON control byte");
    }
  }
  std::string raw, escaped;
  for (int i = 0; i < 12000; ++i) {
    raw += "<image><|patch|><video>";
    escaped += "< image>< |patch|>< video>";
  }
  check(render_content(Json(raw)) == escaped, "Escaping repeated template delimiters");
  Json tools = Json::array();
  Turn turn(true, tools);
  std::string text;
  for (int id :
       tok.encode(" to=self<|message|>hidden<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|>"))
    text += turn.accept(id, tok.piece(id));
  check(text == "Hello!" && turn.done && turn.internal_tokens > 0, "Turn parsing");
  tools = Json::parse(
      R"([{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"code":{"type":"string"},"qty":{"type":"integer"},"tags":{"type":"array"}}}}}])");
  Turn action(true, tools);
  auto reply =
      " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\">"
      "<atem:parameter name=\"code\">1234</atem:parameter>"
      "<atem:parameter name=\"qty\">42</atem:parameter>"
      "<atem:parameter name=\"tags\">[\"x\",\"y\"]</atem:parameter>"
      "</atem:invoke></atem:function_calls><|eot|>";
  for (int id : tok.encode(reply))
    check(action.accept(id, tok.piece(id)).empty(), "Tool data leaked as chat text");
  check(action.done && action.calls.size() == 1, "Expected one tool call");
  auto args = Json::parse(action.calls[0]["function"]["arguments"].as_string());
  check(args["code"] == "1234" && args["qty"] == 42 && args["tags"].size() == 2, "Wrong argument type");
  req["tools"] = tools;
  req["tool_choice"] = "none";
  check(request_tools(req).empty(), "tool_choice none ignored");
  req["direct"] = true;
  check(tok.decode(chat_input(req, tok)).ends_with("assistant to=user<|message|>"),
        "Direct prefix mismatch");
  bool refused = false;
  try {
    parse_tool("lookup", reply, request_tools(req), 0);
  } catch (const std::exception&) {
    refused = true;
  }
  check(refused, "Undeclared tool accepted");
  std::cout << "Chat passed\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
