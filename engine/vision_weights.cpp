#include "json.h"
#include "vision.h"
namespace glimmer::vision {
Model::Model(const fs::path& root, bool inspect_only) : store(root, WeightSet::Vision, inspect_only) {
  Json v;
  if (!store.is_gguf()) {
    auto config = Json::parse(read_file(root / "config.json"));
    v = config.at("vision_config");
    check(v["use_ij_pos_encoding"] == true && v["video_compression_ratio"] == 4 &&
              v["hidden_size"] == Width && v["intermediate_size"] == Inner &&
              v["num_attention_heads"] == 16 && v["num_hidden_layers"] == Depth && v["patch_size"] == 14 &&
              v["merge_size"] == 2 && v["patch_temporal"] == 2 && v["pos_emb_height"] == 32 &&
              v["pos_emb_width"] == 32,
          "Expected the Glimmer 1.5 vision encoder");
  }
  auto affine = [&](const std::string& name, size_t m, size_t k, bool small) {
    auto s = name + ".weight";
    return Affine{small ? store.tensor<unsigned char>(s + "_packed", {m, k / 2}) : nullptr,
                  small ? nullptr : store.tensor<signed char>(s, {m, k}),
                  store.tensor<F16>(s + "_scale", {m, k / 32}),
                  small ? store.tensor<F16>(s + "_min", {m, k / 32}) : nullptr,
                  store.tensor<BF>(name + ".bias", {m}),
                  int(m),
                  int(k)};
  };
  auto norm = [&](const std::string& name) {
    return LayerNorm{store.tensor<BF>(name + ".weight", {Width}),
                     store.tensor<BF>(name + ".bias", {Width})};
  };
  std::string p = "model.vision_tower.";
  patch = store.tensor<BF>(p + "patch_embedder.patch_embedding.weight", {Width, PatchWidth});
  position = store.tensor<BF>(p + "patch_embedder.position_embedding_table.weight", {1024, Width});
  pre = norm(p + "ln_pre");
  post = norm(p + "ln_post");
  for (int i = 0; i < Depth; ++i) {
    if (!store.is_gguf())
      check(v["layer_types"][i] == ((i % 4 == 3 || i == 49) ? "full_attention" : "window_attention"),
            "Incompatible vision attention schedule");
    auto prefix = p + "layers." + std::to_string(i) + ".";
    auto& b = layers[i];
    b.first = norm(prefix + "norm1");
    b.second = norm(prefix + "norm2");
    b.q = affine(prefix + "attn.q_proj", Width, Width, true);
    b.k = affine(prefix + "attn.k_proj", Width, Width, true);
    b.v = affine(prefix + "attn.v_proj", Width, Width, false);
    b.out = affine(prefix + "attn.proj", Width, Width, true);
    b.fc1 = affine(prefix + "mlp.fc1", Inner, Width, true);
    b.fc2 = affine(prefix + "mlp.fc2", Width, Inner, false);
  }
  adapter1 = store.tensor<BF>("model.vision_adapter.fc1.weight", {4096, 6144});
  adapter2 = store.tensor<BF>("model.vision_adapter.fc2.weight", {4096, 4096});
  projection = store.tensor<BF>("model.vision_projection.weight", {Hidden, 4096});
  store.check_all();
}
}  // namespace glimmer::vision
