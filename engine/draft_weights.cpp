#include "draft.h"
#include "json.h"

namespace glimmer::draft {
Model::Model(const fs::path& root, bool inspect) : store(root, WeightSet::Draft, inspect) {
  if (!store.is_gguf()) {
    const auto cfg = Json::parse(read_file(root / "config.json"));
    const auto& d = cfg.at("dflash_config");
    check(cfg["architectures"][0] == "DFlash2DraftModel" && cfg["num_hidden_layers"] == Depth &&
              cfg["hidden_size"] == Hidden && cfg["intermediate_size"] == FF &&
              cfg["num_key_value_heads"] == 8 && cfg["num_attention_heads"] == Heads &&
              cfg["head_dim"] == Dim && cfg["sliding_window"] == Window && cfg["vocab_size"] == Vocab &&
              cfg["rms_norm_eps"] == 1e-5 && cfg["is_causal"] == false &&
              cfg["rope_parameters"]["rope_theta"] == 500000 &&
              cfg["quantization_config"]["group_size"] == 256 && d["block_size"] == BlockSize &&
              d["mask_token_id"] == Mask && d["conv_group_size"] == 16 && d["conv_kernel_size"] == 2 &&
              d["selector_rank"] == Rank && d["selector_top_k"] == Top &&
              d["target_layer_ids"] == Json::Array{1, 13, 25, 37, 49},
          "Incompatible DFlash-2 assistant");
  }
  auto conv = [&](std::string name) {
    return Conv{store.tensor<BF>(name + ".base_kernel", {2, 2, Hidden}),
                store.tensor<BF>(name + ".kernel_projection.weight", {Coeff, Hidden})};
  };
  fc = store.matrix("fc", Hidden, Hidden * FeatureCount);
  hidden_norm = store.tensor<BF>("hidden_norm.weight", {Hidden});
  final_norm = store.tensor<BF>("norm.weight", {Hidden});
  selector = store.tensor<BF>("candidate_selector.hidden_projection.weight", {Rank, Hidden});
  prev = store.tensor<BF>("candidate_selector.predecessor_codebook", {Vocab, Rank});
  next = store.tensor<BF>("candidate_selector.successor_codebook", {Vocab, Rank});
  for (int i = 0; i < Depth; ++i) {
    auto p = "layers." + std::to_string(i) + ".", a = p + "self_attn.", m = p + "mlp.";
    auto& l = layers[i];
    l.first = store.tensor<BF>(p + "input_layernorm.weight", {Hidden});
    l.second = store.tensor<BF>(p + "post_attention_layernorm.weight", {Hidden});
    l.qnorm = store.tensor<BF>(a + "q_norm.weight", {Dim});
    l.knorm = store.tensor<BF>(a + "k_norm.weight", {Dim});
    l.q = store.matrix(a + "q_proj", Q, Hidden);
    l.k = store.matrix(a + "k_proj", KVWidth, Hidden);
    l.v = store.matrix(a + "v_proj", KVWidth, Hidden);
    l.o = store.matrix(a + "o_proj", Hidden, Q);
    l.gate = store.matrix(m + "gate_proj", FF, Hidden);
    l.up = store.matrix(m + "up_proj", FF, Hidden);
    l.down = store.matrix(m + "down_proj", Hidden, FF);
    l.attention = conv(p + "attention_conv");
    l.mlp = conv(p + "mlp_conv");
  }
  store.check_all();
  if (!inspect) {
    // Tile each shared matrix exactly once before publishing the model.
    Stream stream;
    tile_matrix(stream, fc);
    for (const auto& l : layers)
      for (auto w : {l.q, l.k, l.v, l.o, l.gate, l.up, l.down}) tile_matrix(stream, w);
    stream.sync();
  }
}
}  // namespace glimmer::draft
