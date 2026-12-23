#include "gguf.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unistd.h>

using namespace glimmer;
namespace {

void append_u32(std::vector<unsigned char>& out, uint32_t v) {
  unsigned char b[4];
  std::memcpy(b, &v, 4);
  out.insert(out.end(), b, b + 4);
}
void append_u64(std::vector<unsigned char>& out, uint64_t v) {
  unsigned char b[8];
  std::memcpy(b, &v, 8);
  out.insert(out.end(), b, b + 8);
}
void append_f32(std::vector<unsigned char>& out, float v) {
  unsigned char b[4];
  std::memcpy(b, &v, 4);
  out.insert(out.end(), b, b + 4);
}
void append_str(std::vector<unsigned char>& out, std::string_view s) {
  append_u64(out, s.size());
  out.insert(out.end(), s.begin(), s.end());
}

void write_bytes(const fs::path& path, const std::vector<unsigned char>& bytes) {
  std::ofstream out(path, std::ios::binary);
  check(bool(out), "Cannot create " + path.string());
  out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
  check(bool(out), "Cannot write " + path.string());
}

void pack_q4k_scales(unsigned char sc_raw[12], const uint8_t sc[8], const uint8_t mn[8]) {
  std::memset(sc_raw, 0, 12);
  for (int j = 0; j < 4; ++j) {
    sc_raw[j] = sc[j] & 63u;
    sc_raw[j + 4] = mn[j] & 63u;
  }
  for (int j = 4; j < 8; ++j) {
    sc_raw[j + 4] = (sc[j] & 0x0fu) | ((mn[j] & 0x0fu) << 4);
    sc_raw[j - 4] |= (sc[j] >> 4) << 6;
    sc_raw[j] |= (mn[j] >> 4) << 6;
  }
}

void test_q4k_conversion() {
  unsigned char src[144]{};
  F16 d(0.025f), dmin(0.004f);
  std::memcpy(src, &d, 2);
  std::memcpy(src + 2, &dmin, 2);
  uint8_t sc[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  uint8_t mn[8] = {39, 39, 39, 39, 39, 39, 39, 39};
  pack_q4k_scales(src + 4, sc, mn);

  // Fill 256 deterministic 4-bit codes in Q4_K chunked order.
  uint8_t expected[256];
  for (int i = 0; i < 256; ++i) expected[i] = uint8_t((i * 7 + 3) & 15);
  unsigned char* qs = src + 16;
  for (int chunk = 0; chunk < 4; ++chunk) {
    for (int l = 0; l < 32; ++l) {
      uint8_t lo = expected[chunk * 64 + l];
      uint8_t hi = expected[chunk * 64 + 32 + l];
      qs[chunk * 32 + l] = static_cast<unsigned char>(lo | (hi << 4));
    }
  }

  unsigned char codes[128]{};
  F16 out_scale(0.f), out_offset(0.f);
  unpack_q4k_block(src, codes, out_scale, out_offset, "test.weight");
  check(float(out_scale) == float(d), "Q4_K scale mismatch");
  F16 expected_off(-float(dmin) * 39.f / float(d));
  check(float(out_offset) == float(expected_off), "Q4_K offset mismatch");
  for (int k = 0; k < 128; ++k) {
    uint8_t got_even = codes[k] & 0x0fu;
    uint8_t got_odd = codes[k] >> 4;
    check(got_even == expected[2 * k] && got_odd == expected[2 * k + 1], "Q4_K nibble repack mismatch");
  }

  // Zero block must not produce NaN.
  unsigned char zero[144]{};
  unpack_q4k_block(zero, codes, out_scale, out_offset, "zero.weight");
  check(float(out_scale) == 0.f && float(out_offset) == 0.f, "Zero Q4_K block failed");

  // Non-uniform sub-blocks must be rejected cleanly.
  sc[5] = 2;
  pack_q4k_scales(src + 4, sc, mn);
  bool rejected = false;
  try {
    unpack_q4k_block(src, codes, out_scale, out_offset, "nonuniform.weight");
  } catch (const std::exception& e) {
    rejected = std::string(e.what()).find("non-uniform") != std::string::npos;
  }
  check(rejected, "Non-uniform Q4_K block was not rejected");
}

void test_q4_1_and_q8_0() {
  unsigned char src4[20]{};
  F16 d(0.125f), m(-1.5f);
  std::memcpy(src4, &d, 2);
  std::memcpy(src4 + 2, &m, 2);
  uint8_t expected[32];
  for (int i = 0; i < 32; ++i) expected[i] = uint8_t((i * 5 + 1) & 15);
  for (int l = 0; l < 16; ++l)
    src4[4 + l] = static_cast<unsigned char>(expected[l] | (expected[l + 16] << 4));
  unsigned char codes[16]{};
  F16 out_s(0.f), out_m(0.f);
  unpack_q4_1_block(src4, codes, out_s, out_m);
  check(float(out_s) == float(d) && float(out_m) == float(m), "Q4_1 scale/min mismatch");
  for (int k = 0; k < 16; ++k)
    check((codes[k] & 15u) == expected[2 * k] && (codes[k] >> 4) == expected[2 * k + 1],
          "Q4_1 nibble repack mismatch");

  unsigned char src8[34]{};
  std::memcpy(src8, &d, 2);
  for (int i = 0; i < 32; ++i) src8[2 + i] = static_cast<unsigned char>(static_cast<signed char>(i - 16));
  signed char out_i8[32]{};
  unpack_q8_0_block(src8, out_i8, out_s);
  check(float(out_s) == float(d), "Q8_0 scale mismatch");
  for (int i = 0; i < 32; ++i) check(out_i8[i] == i - 16, "Q8_0 payload mismatch");
}

void test_parser_and_resolution(const fs::path& dir) {
  std::vector<unsigned char> g;
  g.insert(g.end(), {'G', 'G', 'U', 'F'});
  append_u32(g, 3);  // version
  append_u64(g, 2);  // n_tensors
  append_u64(g, 5);  // n_kv
  // KV 0: string
  append_str(g, "general.architecture");
  append_u32(g, 8);
  append_str(g, "muse-glimmer");
  // KV 1: uint32
  append_str(g, "muse-glimmer.block_count");
  append_u32(g, 4);
  append_u32(g, 52);
  // KV 2: float32
  append_str(g, "muse-glimmer.final_logit_softcapping");
  append_u32(g, 6);
  append_f32(g, 20.f);
  // KV 3: bool array
  append_str(g, "muse-glimmer.attention.sliding_window_pattern");
  append_u32(g, 9);
  append_u32(g, 7);
  append_u64(g, 4);
  g.insert(g.end(), {1, 1, 1, 0});
  // KV 4: string array
  append_str(g, "tokenizer.ggml.tokens");
  append_u32(g, 9);
  append_u32(g, 8);
  append_u64(g, 2);
  append_str(g, "hello");
  append_str(g, "<|eot|>");

  // Tensor 0: F32 [4] at offset 0 (16 bytes)
  append_str(g, "norm.weight");
  append_u32(g, 1);
  append_u64(g, 4);
  append_u32(g, 0);
  append_u64(g, 0);
  // Tensor 1: Q4_K [256, 1] at offset 32 (144 bytes)
  append_str(g, "proj.weight");
  append_u32(g, 2);
  append_u64(g, 256);
  append_u64(g, 1);
  append_u32(g, 12);
  append_u64(g, 32);

  while (g.size() % 32 != 0) g.push_back(0);
  const size_t data_start = g.size();
  for (float v : {1.f, 2.f, 3.f, 4.f}) append_f32(g, v);
  while (g.size() < data_start + 32 + 144) g.push_back(0);

  auto main_path = dir / GgufMainFile;
  write_bytes(main_path, g);
  write_bytes(dir / GgufVisionFile, g);
  write_bytes(dir / GgufDraftFile, g);

  GgufFile parsed(main_path, true);
  check(parsed.version() == 3 && parsed.str("general.architecture") == "muse-glimmer", "KV string failed");
  check(parsed.i64("muse-glimmer.block_count") == 52, "KV int failed");
  check(std::abs(parsed.f64("muse-glimmer.final_logit_softcapping") - 20.0) < 1e-6, "KV float failed");
  check(parsed.bool_array("muse-glimmer.attention.sliding_window_pattern") ==
            std::vector<bool>({true, true, true, false}),
        "KV bool array failed");
  check(parsed.str_array("tokenizer.ggml.tokens") == std::vector<std::string>({"hello", "<|eot|>"}),
        "KV string array failed");
  const auto& t0 = parsed.tensor("norm.weight");
  float vals[4]{};
  parsed.read(vals, sizeof(vals), t0.abs_offset);
  check(vals[0] == 1.f && vals[3] == 4.f, "Tensor payload read failed");

  check(is_gguf_file(main_path) && is_gguf_target(dir), "GGUF detection failed");
  check(resolve_gguf_path(dir, WeightSet::Text) == main_path, "Text GGUF resolution failed");
  check(resolve_gguf_path(dir, WeightSet::Vision) == dir / GgufVisionFile, "Vision GGUF resolution failed");
  check(resolve_gguf_path(dir, WeightSet::Draft) == dir / GgufDraftFile, "Draft GGUF resolution failed");
  check(has_draft_checkpoint(dir) && has_vision_checkpoint(dir), "Companion detection failed");

  // Bad magic must fail.
  auto bad = dir / "bad.gguf";
  auto corrupt = g;
  corrupt[0] = 'X';
  write_bytes(bad, corrupt);
  bool failed = false;
  try {
    GgufFile invalid(bad);
  } catch (const std::exception&) {
    failed = true;
  }
  check(failed, "Corrupt GGUF magic was accepted");
}

void test_rope_unpermutation() {
  for (auto [heads, head_dim] : std::vector<std::pair<size_t, size_t>>{{32, 128}, {2, 128}, {16, 96}}) {
    const size_t rows = heads * head_dim;
    const size_t half = head_dim / 2;
    std::vector<size_t> hf(rows), gguf(rows), restored(rows, SIZE_MAX);
    for (size_t r = 0; r < rows; ++r) hf[r] = r;
    // Simulate llama.cpp convert_hf_to_gguf: [heads, 2, head_dim/2] -> [heads, head_dim/2, 2].
    for (size_t h = 0; h < heads; ++h) {
      for (size_t d = 0; d < half; ++d) {
        gguf[h * head_dim + 2 * d] = hf[h * head_dim + d];
        gguf[h * head_dim + 2 * d + 1] = hf[h * head_dim + half + d];
      }
    }
    for (size_t g = 0; g < rows; ++g) {
      size_t dst_r = rope_unpermute_row(g, head_dim);
      check(dst_r < rows && restored[dst_r] == SIZE_MAX, "RoPE un-permutation is not a bijection");
      restored[dst_r] = gguf[g];
    }
    check(restored == hf, "RoPE un-permutation failed to restore split-half order");
  }
}

}  // namespace

int main() try {
  test_q4k_conversion();
  test_q4_1_and_q8_0();
  test_rope_unpermutation();
  auto dir = fs::temp_directory_path() / ("glimmer-gguf-test-" + std::to_string(getpid()));
  fs::create_directories(dir);
  try {
    test_parser_and_resolution(dir);
  } catch (...) {
    fs::remove_all(dir);
    throw;
  }
  fs::remove_all(dir);
  std::cout << "GGUF parser, Q4_K/Q4_1/Q8_0 converters, and path resolution passed.\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
