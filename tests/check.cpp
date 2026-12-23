#include <iostream>

#include "draft.h"
#include "gguf.h"
#include "runtime.h"
#include "vision.h"
#include "weights.h"
using namespace glimmer;
int main(int argc, char** argv) try {
  RuntimeConfig cfg;
  if (argc > 1) {
    std::string arg = argv[1];
    cfg.root = arg == "--gguf" ? gguf_model_path() : fs::path(arg);
  } else {
    cfg.root = model_path();
  }
  cfg.normalize();
  Decoder net(cfg.root, true);
  if (has_vision_checkpoint(cfg.vision_root)) {
    vision::Model vision(cfg.vision_root, true);
    std::cout << "Vision encoder index and shapes verified.\n";
  }
  if (has_draft_checkpoint(cfg.draft_root)) {
    draft::Model drafter(cfg.draft_root, true);
    std::cout << "DFlash-2 assistant index and shapes verified.\n";
  }
  std::cout << "Checkpoint (" << cfg.model_id() << ") index, payloads and all tensor shapes verified.\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
