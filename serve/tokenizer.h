#pragma once
#include <array>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include "base.h"
namespace glimmer {
using Tokens = std::vector<int>;
class Tokenizer {
 public:
  explicit Tokenizer(const fs::path& root);
  ~Tokenizer();
  Tokenizer(const Tokenizer&) = delete;
  Tokens encode(std::string_view text, bool recognize_special = true, bool add_bos = false) const;
  const std::string& piece(int id) const;
  std::string decode(std::span<const int> ids, bool skip_special = false) const;

 private:
  friend class PromptCache;
  Tokens encode_part(std::string_view text, bool recognize_special, bool add_bos) const;
  bool independent_word(std::string_view text, size_t pos) const;
  struct Pattern;
  struct Merge {
    int rank, result;
  };
  void bpe(std::string_view text, Tokens& out) const;
  std::unique_ptr<Pattern> pattern_;
  std::vector<std::string> pieces_;
  std::unordered_map<std::string_view, int> ids_, special_;
  std::unordered_map<uint64_t, Merge> merges_;
  std::array<int, 256> bytes_;
};
// Per generator, separate from the immutable tokenizer shared by HTTP workers.
class PromptCache {
 public:
  Tokens encode(const Tokenizer& tok, std::string_view text, bool add_bos = false);

 private:
  std::string source_;
  Tokens tokens_;
  bool added_bos_ = false;
};
// Number of bytes ending at a complete code point. Only a partial tail is
// held back. The JSON serializer replaces malformed byte sequences.
size_t utf8_prefix(std::string_view s);
}  // namespace glimmer
