#include <iostream>

#include "draft.h"
#include "vision.h"
#include "weights.h"
using namespace glimmer;
int main(int argc, char** argv) try {
  auto root = model_path();
  Decoder net(root, true);
  vision::Model vision(root, true);
  auto assistant = fs::weakly_canonical(root).parent_path() / (std::string(ModelId) + "-assistant");
  if (fs::exists(assistant / "model.safetensors")) {
    draft::Model drafter(assistant, true);
    std::cout << "DFlash-2 assistant index and shapes verified.\n";
  }
  std::cout << "Checkpoint index, payloads and all tensor shapes verified.\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
