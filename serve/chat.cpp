#include "chat.h"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <map>
#include <set>

#include "template_literals.h"
namespace glimmer {
namespace {
std::string optional(const Json& obj, std::string_view name, std::string def = {}) {
  auto it = obj.find(name);
  if (it == obj.end() || it->is_null()) return def;
  return it->as_string();
}
void replace(std::string& text, std::string_view from, std::string_view to) {
  size_t p = text.find(from);
  if (p == text.npos) return;
  // Pasted conversations can contain thousands of template markers.
  // Avoid moving the entire remaining message for every replacement.
  std::string result;
  result.reserve(text.size() + to.size());
  size_t cursor = 0;
  do {
    result.append(text, cursor, p - cursor);
    result += to;
    cursor = p + from.size();
    p = text.find(from, cursor);
  } while (p != text.npos);
  result.append(text, cursor);
  text = std::move(result);
}
std::string esc(std::string text) {
  if (text.find('<') == std::string::npos) return text;
  replace(text, "<|", "< |");
  replace(text, "<image>", "< image>");
  replace(text, "<video>", "< video>");
  return text;
}
std::string header(std::string text) {
  replace(text, "\r", " ");
  replace(text, "\n", " ");
  return esc(std::move(text));
}
std::string attr(std::string text) {
  auto a = header(std::move(text));
  replace(a, "&", "&amp;");
  replace(a, "\"", "&quot;");
  replace(a, "'", "&#39;");
  replace(a, "<", "&lt;");
  replace(a, ">", "&gt;");
  return a;
}
std::string unattr(std::string text) {
  replace(text, "&gt;", ">");
  replace(text, "&lt;", "<");
  replace(text, "&#39;", "'");
  replace(text, "&quot;", "\"");
  replace(text, "&amp;", "&");
  return text;
}
std::string lower(std::string text) {
  for (auto& c : text)
    if (c >= 'A' && c <= 'Z') c += 32;
  return text;
}
std::string spaced(const Json& value) {
  if (!value.is_array() && !value.is_object()) return value.dump();
  std::string out = value.is_array() ? "[" : "{";
  if (value.is_array())
    for (const auto& child : value) {
      if (out.size() > 1) out += ", ";
      out += spaced(child);
    }
  else
    for (const auto& [key, child] : value.items()) {
      if (out.size() > 1) out += ", ";
      out += Json(key).dump() + ": " + spaced(child);
    }
  out += value.is_array() ? "]" : "}";
  return out;
}
const Json& function(const Json& tool) {
  return tool.contains("function") ? tool.at("function") : tool;
}
std::string fn_line(const std::string& name, const Json& fn, bool deferred) {
  auto desc = optional(fn, "description");
  if (deferred) desc += " [deferred: use tool_search to load full schema]";
  auto prefix =
      "\n{\"name\": " + esc(Json(name).dump()) + ", \"description\": " + esc(Json(desc).dump());
  if (deferred) return prefix + ", \"defer_loading\": true}";
  Json p = fn.contains("parameters") ? fn.at("parameters") : Json();
  if (p.empty()) p = Json{{"type", "object"}, {"properties", Json::object()}};
  check(p.is_object(), "Tool parameters must be a JSON schema object");
  if (!p.contains("additionalProperties")) p["additionalProperties"] = false;
  return prefix + ", \"parameters\": " + esc(spaced(p)) + "}";
}
std::string definitions(const Json& tools, std::string& recipients) {
  std::string meta, fns;
  std::set<std::string> names;
  bool loose = false;
  for (const auto& tool : tools) {
    if (optional(tool, "type") == "namespace") {
      auto name = tool.at("name").as_string();
      auto desc = optional(tool, "description");
      bool deferred = tool.value("defer_loading", false);
      if (deferred)
        desc +=
            (desc.empty() ? "" : " ") + std::string("[deferred: use tool_search to discover functions]");
      meta += "\n{\"name\": " + esc(Json(name).dump()) + ", \"description\": " + esc(Json(desc).dump()) +
              (deferred ? ", \"has_deferred_functions\": true}" : "}");
      names.insert(name + ".*");
      if (tool.contains("tools")) {
        bool yes = false, no = false;
        for (const auto& m : tool.at("tools")) {
          if (function(m).value("defer_loading", true))
            yes = true;
          else
            no = true;
        }
        for (const auto& m : tool.at("tools")) {
          auto& fn = function(m);
          bool eager = yes && no && !fn.value("defer_loading", true);
          if (!deferred || eager)
            fns += fn_line(name + "." + fn.at("name").as_string(), fn, fn.value("defer_loading", false));
        }
      }
    } else {
      auto& fn = function(tool);
      std::string name = fn.at("name").as_string();
      check(!name.empty(), "Tool requires a name");
      if (!loose) {
        meta += "\n{\"name\": \"\", \"description\": \"\"}";
        names.insert("[func_name] (e.g., " + name + ")");
        loose = true;
      }
      fns += fn_line(name, fn, fn.value("defer_loading", false));
    }
  }
  recipients = prompts::tool_recipients_prefix;
  for (const auto& name : names) recipients += ", \"" + header(name) + "\"";
  recipients += prompts::tool_recipients_suffix;
  return std::string(prompts::tool_prefix) + "// Tool metadata" + meta + "\n// Function schemas" + fns +
         prompts::tool_suffix;
}
std::string invoke_start(std::string_view name) {
  return "<atem:function_calls>\n<atem:invoke name=\"" + attr(std::string(name)) + "\">\n";
}
std::string parameter_start(const std::string& key) {
  return "<atem:parameter name=\"" + attr(key) + "\">";
}
constexpr std::string_view ParameterEnd = "</atem:parameter>\n";
constexpr std::string_view InvocationEnd = "</atem:invoke>\n</atem:function_calls>";
std::string atem(const Json& fn) {
  auto args = fn.at("arguments");
  if (args.is_string()) args = Json::parse(args.as_string());
  check(args.is_object(), "Tool call arguments must encode a JSON object");
  std::string out = invoke_start(fn.at("name").as_string());
  for (const auto& [key, value] : args.items()) {
    out += parameter_start(key) + esc(value.is_string() ? value.as_string() : spaced(value));
    out += ParameterEnd;
  }
  out += InvocationEnd;
  return out;
}
std::string argtype(const Json& fn, const std::string& key) {
  if (!fn.contains("parameters")) return {};
  auto& p = fn.at("parameters");
  if (!p.contains("properties") || !p.at("properties").contains(key)) return {};
  const auto& prop = p.at("properties").at(key);
  return prop.contains("type") && prop.at("type").is_string() ? prop.at("type").as_string() : "";
}
}  // namespace
std::string today() {
  std::time_t t = std::time(nullptr);
  std::tm local{};
  localtime_r(&t, &local);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%d", &local);
  return buf;
}
std::string trim(std::string_view text) {
  size_t begin = text.find_first_not_of(" \n\r\t");
  if (begin == text.npos) return {};
  return std::string(text.substr(begin, text.find_last_not_of(" \n\r\t") - begin + 1));
}
std::string render_content(const Json& content) {
  if (content.is_null()) return {};
  if (content.is_string()) return esc(content.as_string());
  check(content.is_array(), "Message content must be a string or an array of parts");
  std::string text;
  for (const auto& p : content) {
    auto type = p.at("type").as_string();
    if (type == "image" || type == "image_url" || type == "input_image")
      text += "<|patch|>";
    else if (type == "video" || type == "video_url" || type == "input_video")
      text += "<|video|>";
    else if (type == "text" || type == "input_text" || type == "output_text")
      text += esc(p.at("text").as_string());
    else
      throw std::runtime_error("Unsupported message content part " + type);
  }
  return text;
}
Json request_tools(const Json& req) {
  if (!req.contains("tool_choice") || req.at("tool_choice").is_null()) {
    if (!req.contains("tools") || req.at("tools").is_null()) return Json::array();
    check(req.at("tools").is_array(), "tools must be an array");
    return req.at("tools");
  }
  const auto& tc = req.at("tool_choice");
  if (tc.is_string()) {
    const auto& choice = tc.as_string();
    check(choice == "auto" || choice == "none" || choice == "required",
          "Supported tool_choice values are auto, none, required or a function object");
    if (choice == "none") return Json::array();
    if (!req.contains("tools") || req.at("tools").is_null()) {
      check(choice != "required", "tool_choice=required requires declared tools");
      return Json::array();
    }
    check(req.at("tools").is_array(), "tools must be an array");
    check(choice != "required" || !req.at("tools").empty(), "tool_choice=required requires declared tools");
    return req.at("tools");
  }
  check(tc.is_object() && optional(tc, "type") == "function",
        "Supported tool_choice values are auto, none, required or a function object");
  std::string wanted = tc.contains("function") && tc.at("function").is_object()
                           ? optional(tc.at("function"), "name")
                           : optional(tc, "name");
  check(!wanted.empty(), "tool_choice function requires a name");
  check(req.contains("tools") && req.at("tools").is_array(), "tool_choice requires declared tools");
  Json filtered = Json::array();
  for (const auto& tool : req.at("tools").as_array()) {
    if (optional(tool, "type") == "namespace") {
      if (tool.contains("tools")) {
        for (const auto& m : tool.at("tools").as_array()) {
          if (optional(tool, "name") + "." + optional(function(m), "name") == wanted) {
            filtered.push_back(tool);
            break;
          }
        }
      }
    } else if (optional(function(tool), "name") == wanted) {
      filtered.push_back(tool);
      break;
    }
  }
  check(!filtered.empty(), "Requested tool_choice function is not declared in tools");
  return filtered;
}
Tokens chat_input(const Json& request, const Tokenizer& tok, PromptCache* cache) {
  auto text = render_chat(request);
  if (request.value("direct", false)) text += " to=user<|message|>";
  return cache ? cache->encode(tok, text) : tok.encode(text);
}
int reasoning_strength(std::string_view level) {
  if (level == "low") return 8;
  if (level == "medium") return 32;
  if (level == "high") return 256;
  if (level == "xhigh") return 512;
  throw std::runtime_error("reasoning_effort must be low, medium, high or xhigh");
}
std::string render_chat(const Json& request) {
  const auto& messages = request.at("messages").as_array();
  check(!messages.empty(), "messages must contain at least one message");
  int value = reasoning_strength(optional(request, "reasoning_effort", "xhigh"));
  std::string user_system;
  size_t begin = 0;
  if (messages[0].at("role") == "system" || messages[0].at("role") == "developer") {
    user_system = render_content(messages[0].at("content"));
    replace(user_system, "Reasoning effort", "Reasoning strength");
    replace(user_system, "Reasoning Effort", "Reasoning Strength");
    replace(user_system, "reasoning effort", "reasoning strength");
    replace(user_system, "REASONING EFFORT", "REASONING STRENGTH");
    ++begin;
  }
  std::string out =
      "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained "
      "by Meta Superintelligence Labs";
  out += "\n\nKnowledge cutoff: 2026-02-28.";
  std::string date = optional(request, "current_date", today());
  if (!date.empty()) out += "\n\nCurrent date: " + header(date) + ".";
  if (!user_system.empty()) out += "\n\n" + user_system;
  std::string recipients = prompts::recipients;
  const auto& tools = request_tools(request);
  if (!tools.empty()) out += "\n\n" + definitions(tools, recipients);
  if (request.contains("response_format") && !request.at("response_format").is_null()) {
    auto& format = request.at("response_format");
    auto type = optional(format, "type", "text");
    if (type == "json_schema" || type == "json_object") {
      Json schema =
          type == "json_object" ? Json{{"type", "object"}} : format.at("json_schema").at("schema");
      check(schema.is_object(), "Expected a JSON schema object");
      out +=
          "\n\nIn your final response to the user's latest message the output must adhere to the "
          "following json schema: " +
          esc(spaced(schema));
    } else
      check(type == "text", "Unsupported response_format");
  }
  if (lower(user_system).find("reasoning strength:") == std::string::npos)
    out += "\n\nReasoning strength: " + std::to_string(value) + ".";
  out += "\n\n" + recipients + "<|eot|>";
  std::map<std::string, std::string> call_names;
  for (size_t i = begin; i < messages.size(); ++i) {
    auto& m = messages[i];
    auto role = m.at("role").as_string();
    auto body = m.contains("content") ? render_content(m.at("content")) : "";
    if (role == "user" || role == "system" || role == "developer") {
      out += "<|start|>" + role + "<|message|>";
      if (role == "user" && m.value("render_timestamp", false) && !optional(m, "timestamp").empty())
        out += "[" + header(optional(m, "timestamp")) + "] ";
      if (body.size() >= 4096) out.reserve(out.size() + body.size() + 128);
      out += body;
      out += "<|eot|>";
    } else if (role == "tool") {
      auto name = optional(m, "name");
      auto id = optional(m, "tool_call_id");
      if (name.empty()) name = call_names.contains(id) ? call_names[id] : id;
      check(!name.empty(), "Tool reply needs a name or tool_call_id");
      out += "<|start|>tool " + header(name) + "<|message|><tool_output name=\"" + attr(name) + "\">\n" +
             body + "\n</tool_output><|eot|>";
    } else if (role == "assistant") {
      auto reasoning = optional(m, "reasoning_content", optional(m, "reasoning"));
      if (!reasoning.empty())
        out += "<|start|>assistant to=self<|message|>" + esc(reasoning) + "<|eom|>";
      if (m.contains("tool_calls") && !m.at("tool_calls").empty()) {
        if (!body.empty()) out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
        const auto& calls = m.at("tool_calls").as_array();
        for (size_t j = 0; j < calls.size(); ++j) {
          auto& fn = calls[j].at("function");
          auto name = fn.at("name").as_string();
          if (calls[j].contains("id")) call_names[optional(calls[j], "id")] = name;
          bool more = j + 1 < calls.size() ||
                      (i + 1 < messages.size() && messages[i + 1].at("role") == "assistant");
          out += "<|start|>assistant to=" + header(name) + "<|message|>" + atem(fn) +
                 (more ? "<|eom|>" : "<|eot|>");
        }
      } else if (!body.empty() || reasoning.empty()) {
        std::string to = optional(m, "recipient", "user");
        bool end = to == "user" || (to != "self" && to != "commentary" && m.value("end_turn", false));
        out +=
            "<|start|>assistant to=" + header(to) + "<|message|>" + body + (end ? "<|eot|>" : "<|eom|>");
      }
    } else
      throw std::runtime_error("Unsupported message role " + role);
  }
  out += "<|start|>assistant";
  return out;
}

namespace {
const Json* find_schema(const Json& tools, const std::string& name) {
  const Json* schema = nullptr;
  if (tools.is_array())
    for (const auto& tool : tools) {
      if (optional(tool, "type") == "namespace") {
        if (tool.contains("tools"))
          for (const auto& m : tool.at("tools")) {
            auto& fn = function(m);
            if (optional(tool, "name") + "." + optional(fn, "name") == name) schema = &fn;
          }
      } else if (optional(function(tool), "name") == name)
        schema = &function(tool);
    }
  return schema;
}
// Inspect only the last fragment of a user request. Avoid turning a file
// list or a pasted source file into a long sequence of failed speculation.
std::string file_hint(const Json& req) {
  const auto& msgs = req.at("messages").as_array();
  if (msgs.empty() || msgs.back().at("role") != "user") return {};
  const auto& m = msgs.back();
  if (!m.contains("content")) return {};
  const Json* content = &m.at("content");
  if (content->is_array() && !content->empty()) {
    const auto& part = content->as_array().back();
    if (!part.contains("text")) return {};
    content = &part.at("text");
  }
  if (!content->is_string()) return {};
  std::string_view text = content->as_string(), found;
  constexpr auto boundary = " \t\r\n\"'<>\x60!,:;(){}[]*?";
  if (text.size() > 512) {
    text.remove_prefix(text.size() - 512);
    auto i = text.find_first_of(boundary);
    if (i == text.npos) return {};
    text.remove_prefix(i);
  }
  while (!text.empty()) {
    auto i = text.find_first_not_of(boundary);
    if (i == text.npos) break;
    text.remove_prefix(i);
    auto word = text.substr(0, text.find_first_of(boundary));
    text.remove_prefix(word.size());
    if (word.ends_with('.')) word.remove_suffix(1);
    if (word.size() < 3 || word.size() > 240 ||
        (word.find('/') == word.npos && word.find('.', 1) == word.npos))
      continue;
    if (!found.empty() && found != word) return {};
    found = word;
  }
  return std::string(found);
}
}  // namespace

Tokens Turn::tool_proposal(const Tokenizer& tok, const Json& req, int anchor, int limit) const {
  if (!chat_ || tools_.empty() || done || limit < 8 || recipient_ == "self" || recipient_ == "user" ||
      recipient_ == "commentary")
    return {};
  std::string name = recipient_;
  if (name.empty()) {
    auto p = header_.find("to=");
    if (p == header_.npos) return {};
    name = trim(header_.substr(p + 3));
  }
  if (name.empty() || name.size() > 256) return {};
  auto* fn = find_schema(tools_, name);
  if (!fn || !fn->contains("parameters")) return {};
  const auto& params = fn->at("parameters");
  if (!params.contains("properties") || !params.at("properties").is_object()) return {};

  // Predict template syntax for any declared tool. Only fill a value
  // for a single path named unambiguously by the user. All other values
  // begin with a fresh target draw at the end of the proposed opening.
  std::string_view seen = tool_;
  std::string body;
  bool complete = false;
  if (params.at("properties").empty()) {
    body = atem(Json{{"name", name}, {"arguments", Json::object()}});
    complete = true;
  } else {
    if (!params.contains("required")) return {};
    const auto& required = params.at("required");
    if (!required.is_array() || required.empty() || !required[0].is_string()) return {};
    const auto& key = required[0].as_string();
    if (key.empty() || key.size() > 128 || !params.at("properties").contains(key)) return {};
    auto kind = lower(key);
    if (required.size() == 1 && argtype(*fn, key) == "string" &&
        (kind == "path" || kind == "filepath" || kind == "file_path" || kind == "filename")) {
      auto path = file_hint(req);
      if (path.empty()) return {};
      body = atem(Json{{"name", name}, {"arguments", Json{{key, path}}}});
      complete = true;
    } else {
      body = invoke_start(name) + parameter_start(key);
      if (!body.starts_with(seen)) {
        // Resume structural proposals when the model starts closing a
        // value. Find the preceding field, then stop before the next
        // value. Do not search a long argument on every decode step.
        auto tail = seen.substr(seen.size() > 256 ? seen.size() - 256 : 0);
        if (tail.find("</") == tail.npos || required.size() > 64) return {};
        auto field = seen.rfind("<atem:parameter name=\"");
        if (field == seen.npos) return {};
        seen.remove_prefix(field);
        auto close = seen.find("</");
        if (close == seen.npos) return {};
        size_t i = 0;
        for (; i < required.size(); ++i) {
          if (!required[i].is_string() || required[i].as_string().size() > 128) return {};
          if (seen.starts_with(parameter_start(required[i].as_string()))) break;
        }
        if (i == required.size()) return {};
        seen.remove_prefix(close);
        body = ParameterEnd;
        if (++i == required.size()) {
          body += InvocationEnd;
          complete = true;
        } else {
          if (!required[i].is_string()) return {};
          const auto& next = required[i].as_string();
          if (next.empty() || next.size() > 128 || !params.at("properties").contains(next)) return {};
          body += parameter_start(next);
        }
      }
    }
  }
  if (!body.starts_with(seen)) return {};
  auto rest = tok.encode(std::string_view(body).substr(seen.size()), false);
  Tokens guess{anchor};
  if (recipient_.empty()) guess.push_back(Message);
  guess.insert(guess.end(), rest.begin(), rest.end());
  if (complete) guess.push_back(Eot);
  if (int(guess.size()) > limit) guess.resize(limit);
  if (guess.size() < 8) return {};
  return guess;
}

Json parse_tool(std::string_view recipient, std::string_view body, const Json& tools, int index) {
  constexpr std::string_view invoke = "<atem:invoke name=\"", param = "<atem:parameter name=\"";
  size_t pos = body.find(invoke);
  check(pos != body.npos, "Malformed ATEM invocation");
  pos += invoke.size();
  size_t end = body.find("\">", pos);
  check(end != body.npos, "Malformed ATEM name");
  std::string name = unattr(std::string(body.substr(pos, end - pos)));
  check(name == recipient || recipient == "tool", "Tool invocation recipient mismatch");
  auto* schema = find_schema(tools, name);
  check(schema, "Model requested an undeclared tool");
  Json args = Json::object();
  pos = end + 2;
  while ((pos = body.find(param, pos)) != body.npos) {
    pos += param.size();
    end = body.find("\">", pos);
    check(end != body.npos, "Malformed ATEM parameter");
    auto key = unattr(std::string(body.substr(pos, end - pos)));
    pos = end + 2;
    end = body.find("</atem:parameter>", pos);
    check(end != body.npos, "Unclosed ATEM parameter");
    std::string value(body.substr(pos, end - pos));
    auto type = argtype(*schema, key);
    Json parsed = Json::parse(value, false);
    if (type == "string" || parsed.is_discarded() || parsed.is_string())
      args[key] = value;
    else
      args[key] = std::move(parsed);
    pos = end + 17;
  }
  check(body.find("</atem:invoke>") != body.npos, "Incomplete ATEM invocation");
  return Json{{"id", "call_" + std::to_string(index)},
              {"type", "function"},
              {"function", Json{{"name", name}, {"arguments", args.dump()}}}};
}
Turn::Turn(bool chat, Json tools) : chat_(chat), tools_(std::move(tools)) {
}
std::string Turn::accept(int id, std::string_view bytes) {
  if (id == Eos || id == Eot) done = true;
  if (!chat_) return done ? std::string() : std::string(bytes);
  if (done || id == Eom || id == Start) {
    if (!tool_.empty()) calls.push_back(parse_tool(recipient_, tool_, tools_, calls.size()));
    if (recipient_ == "commentary") separator_ = "\n\n";
    header_.clear();
    recipient_.clear();
    tool_.clear();
    return {};
  }
  if (id == Message) {
    auto p = header_.find("to=");
    recipient_ = p == header_.npos ? "user" : trim(header_.substr(p + 3));
    header_.clear();
    return {};
  }
  if (recipient_.empty()) {
    check(header_.size() < 4096, "Invalid assistant recipient");
    header_ += bytes;
    return {};
  }
  if (recipient_ == "self") {
    ++internal_tokens;
    return {};
  }
  if (recipient_ == "user" || recipient_ == "commentary")
    return std::exchange(separator_, {}) + std::string(bytes);
  tool_ += bytes;
  return {};
}
}  // namespace glimmer
