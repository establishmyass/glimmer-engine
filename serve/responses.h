#pragma once
#include "generation.h"
#include "http.h"

namespace glimmer {
// Translate stateless Responses input in place. In particular, do not copy
// an entire million-token transcript to adapt the conversation envelope.
void responses_input(Json& request);

class Responses {
 public:
  Responses(Client& client, const Json& request, std::string id, int64_t created,
            std::string_view model_id = ModelId);
  void begin();
  void text(std::string_view delta);
  void finish(const Result& result);
  void failed(std::string_view message);

 private:
  Client& client_;
  Json response_, message_;
  std::string message_id_;
  int sequence_ = 0;
  bool stream_;
  void event(std::string_view type, Json data);
  void message();
};
}  // namespace glimmer
