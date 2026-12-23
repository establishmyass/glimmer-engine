#include "responses.h"

#include <ctime>
#include <set>

namespace glimmer {
namespace {
bool given(const Json& object, std::string_view key) {
  return object.contains(key) && !object.at(key).is_null();
}
Json field(const Json& object, std::string_view key, Json fallback = {}) {
  return given(object, key) ? object.at(key) : std::move(fallback);
}
Json content(std::string_view text) {
  return Json{{"type", "output_text"},
              {"text", text},
              {"annotations", Json::array()},
              {"logprobs", Json::array()}};
}
}  // namespace

void responses_input(Json& req) {
  check(!given(req, "previous_response_id") && !given(req, "conversation") && !given(req, "prompt") &&
            !field(req, "background", false).get<bool>(),
        "Stateless Responses only. Send the transcript in input.");
  check(!given(req, "messages") && given(req, "input"), "Expected Responses input");
  if (given(req, "truncation")) {
    auto mode = req.at("truncation").as_string();
    check(mode == "disabled" || mode == "auto", "Unsupported truncation mode");
  }
  if (given(req, "reasoning")) {
    const auto& r = req.at("reasoning");
    check(r.is_object(), "reasoning must be an object");
    if (given(r, "effort")) req["reasoning_effort"] = Json(r.at("effort"));
  }
  if (given(req, "max_output_tokens")) req["max_completion_tokens"] = Json(req.at("max_output_tokens"));
  if (given(req, "text") && given(req.at("text"), "format")) {
    const auto& fmt = req.at("text").at("format");
    auto type = fmt.at("type").as_string();
    if (type == "json_schema")
      req["response_format"] = Json{{"type", type}, {"json_schema", fmt}};
    else if (type == "json_object")
      req["response_format"] = Json{{"type", type}};
    else
      check(type == "text", "Unsupported text.format type");
  }
  if (given(req, "tools")) {
    for (auto& tool : req["tools"].as_array()) {
      check(tool.at("type") == "function", "Only function tools are supported");
      if (!given(tool, "name") && given(tool, "function") && given(tool.at("function"), "name")) {
        auto fn = tool.at("function");
        tool["name"] = fn.at("name");
        if (given(fn, "description") && !given(tool, "description")) tool["description"] = fn.at("description");
        if (given(fn, "parameters") && !given(tool, "parameters")) tool["parameters"] = fn.at("parameters");
      }
      check(given(tool, "name"), "Function tool requires a name");
    }
  }
  request_tools(req);
  Json::Array messages;
  auto add = [&](std::string_view role, Json body) -> Json& {
    auto& message = messages.emplace_back(Json{{"role", role}});
    message["content"] = std::move(body);
    return message;
  };
  if (given(req, "instructions")) {
    check(req.at("instructions").is_string(), "instructions must be a string");
    add("developer", std::move(req["instructions"]));
  }
  auto& input = req["input"];
  if (input.is_string())
    add("user", std::move(input));
  else {
    std::set<std::string> calls;
    check(!input.as_array().empty(), "Expected at least one input item");
    for (auto& item : input.as_array()) {
      auto type = item.value("type", "message");
      if (type == "message") {
        auto role = item.at("role").as_string();
        check(role == "system" || role == "developer" || role == "user" || role == "assistant",
              "Invalid message role");
        check(given(item, "content"), "Missing message content");
        add(role, std::move(item["content"]));
      } else if (type == "function_call") {
        auto id = item.at("call_id").as_string();
        check(!id.empty() && calls.insert(id).second, "Missing or duplicate call_id");
        auto fn = Json{{"name", item.at("name")}, {"arguments", item.at("arguments")}};
        if (messages.empty() || messages.back().at("role") != "assistant") add("assistant", nullptr);
        messages.back()["tool_calls"].push_back(
            Json{{"type", "function"}, {"id", id}, {"function", std::move(fn)}});
      } else if (type == "function_call_output") {
        auto id = item.at("call_id").as_string();
        check(calls.erase(id) == 1,
              "Include the matching function_call in input before function_call_output");
        check(given(item, "output"), "Missing function output");
        add("tool", std::move(item["output"]))["tool_call_id"] = id;
      } else {
        throw std::runtime_error("Unsupported Responses input item " + type);
      }
    }
  }
  req["messages"] = std::move(messages);
}

Responses::Responses(Client& client, const Json& request, std::string id, int64_t created,
                     std::string_view model_id)
    : client_(client), message_id_("msg_" + id), stream_(request.value("stream", false)) {
  response_ =
      Json{{"id", "resp_" + id},
           {"object", "response"},
           {"created_at", created},
           {"completed_at", nullptr},
           {"status", "in_progress"},
           {"error", nullptr},
           {"incomplete_details", nullptr},
           {"model", std::string(model_id)},
           {"output", Json::array()},
           {"usage", nullptr},
           {"store", false},
           {"parallel_tool_calls", field(request, "parallel_tool_calls", true)},
           {"tool_choice", field(request, "tool_choice", "auto")},
           {"tools", field(request, "tools", Json::array())},
           {"max_output_tokens", field(request, "max_output_tokens")},
           {"temperature", field(request, "temperature", 1.)},
           {"top_p", field(request, "top_p", .95)},
           {"reasoning", Json{{"effort", field(request, "reasoning_effort")}, {"summary", nullptr}}},
           {"text", field(request, "text", Json{{"format", Json{{"type", "text"}}}})},
           {"truncation", "disabled"},
           {"metadata", field(request, "metadata", Json::object())}};
}
void Responses::event(std::string_view type, Json data) {
  data["type"] = type;
  data["sequence_number"] = sequence_++;
  client_.event(data, type);
}
void Responses::begin() {
  if (!stream_ || sequence_) return;
  event("response.created", Json{{"response", response_}});
  event("response.in_progress", Json{{"response", response_}});
}
void Responses::message() {
  if (!message_.is_null()) return;
  message_ = Json{{"type", "message"},
                  {"role", "assistant"},
                  {"id", message_id_},
                  {"content", Json::array()},
                  {"status", "in_progress"}};
  if (stream_) {
    begin();
    event("response.output_item.added", Json{{"output_index", 0}, {"item", message_}});
    event(
        "response.content_part.added",
        Json{
            {"output_index", 0}, {"content_index", 0}, {"item_id", message_id_}, {"part", content("")}});
  }
}
void Responses::text(std::string_view delta) {
  if (delta.empty()) return;
  message();
  event("response.output_text.delta", Json{{"output_index", 0},
                                           {"content_index", 0},
                                           {"item_id", message_id_},
                                           {"delta", delta},
                                           {"logprobs", Json::array()}});
}
void Responses::finish(const Result& r) {
  begin();
  bool incomplete = r.reason == "length";
  auto& output = response_["output"];
  if (!r.text.empty() || r.calls.empty()) {
    message();
    auto part = content(r.text);
    message_["status"] = incomplete ? "incomplete" : "completed";
    message_["content"].push_back(part);
    if (stream_) {
      event("response.output_text.done", Json{{"output_index", 0},
                                              {"content_index", 0},
                                              {"item_id", message_id_},
                                              {"text", r.text},
                                              {"logprobs", Json::array()}});
      event("response.content_part.done",
            Json{{"output_index", 0}, {"content_index", 0}, {"item_id", message_id_}, {"part", part}});
      event("response.output_item.done", Json{{"output_index", 0}, {"item", message_}});
    }
    output.push_back(std::move(message_));
  }
  for (const auto& call : r.calls) {
    auto id = "fc_" + call.at("id").as_string();
    auto& fn = call.at("function");
    auto& args = fn.at("arguments");
    auto idx = output.size();
    Json item{{"type", "function_call"},  {"status", "in_progress"}, {"id", id},
              {"call_id", call.at("id")}, {"name", fn.at("name")},   {"arguments", ""}};
    if (stream_) {
      event("response.output_item.added", Json{{"output_index", idx}, {"item", item}});
      event("response.function_call_arguments.delta",
            Json{{"output_index", idx}, {"item_id", id}, {"delta", args}});
      event("response.function_call_arguments.done",
            Json{{"output_index", idx}, {"item_id", id}, {"name", fn.at("name")}, {"arguments", args}});
    }
    item["status"] = "completed";
    item["arguments"] = args;
    if (stream_) event("response.output_item.done", Json{{"output_index", idx}, {"item", item}});
    output.push_back(std::move(item));
  }
  response_["status"] = incomplete ? "incomplete" : "completed";
  if (incomplete)
    response_["incomplete_details"] = Json{{"reason", "max_output_tokens"}};
  else
    response_["completed_at"] = int64_t(std::time(nullptr));
  response_["usage"] = Json{{"input_tokens", r.prompt},
                            {"input_tokens_details", Json{{"cached_tokens", r.cached}}},
                            {"output_tokens", r.generated},
                            {"output_tokens_details", Json{{"reasoning_tokens", r.internal}}},
                            {"total_tokens", r.prompt + r.generated}};
  response_["timings"] = r.timings();
  if (stream_) {
    event(incomplete ? "response.incomplete" : "response.completed", Json{{"response", response_}});
    client_.end_stream();
  } else
    client_.json(response_);
}
void Responses::failed(std::string_view message) {
  begin();
  response_["status"] = "failed";
  response_["error"] = Json{{"code", "server_error"}, {"message", message}};
  event("response.failed", Json{{"response", response_}});
  client_.end_stream();
  client_.close_connection();
}
}  // namespace glimmer
