#define PCRE2_CODE_UNIT_WIDTH 8
#include "tokenizer.h"

#include <pcre2.h>

#include <algorithm>
#include <cstring>
#include <future>
#include <mutex>
#include <queue>
#include <thread>

#include "gguf.h"
#include "json.h"
namespace glimmer {
namespace {
uint64_t pair_key(int a, int b) {
  return (uint64_t(a) << 32) | unsigned(b);
}
std::string from_gpt2(std::string_view word) {
  static constexpr auto table = [] {
    std::array<int, 512> map{};
    map.fill(-1);
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
      bool printable = (33 <= b && b <= 126) || (161 <= b && b <= 172) || (174 <= b);
      map[printable ? b : extra++] = b;
    }
    return map;
  }();
  std::string bytes;
  for (size_t i = 0; i < word.size(); ++i) {
    unsigned cp = (unsigned char)word[i];
    if (cp >= 128) {
      check(cp >= 192 && cp < 224 && i + 1 < word.size(), "Invalid byte-level alphabet");
      cp = ((cp & 31) << 6) | (word[++i] & 63);
    }
    check(cp < table.size() && table[cp] >= 0, "Unknown byte-level character");
    bytes += char(table[cp]);
  }
  return bytes;
}
}  // namespace

size_t utf8_prefix(std::string_view s) {
  if (s.empty()) return 0;
  size_t i = s.size() - 1;
  while (i && s.size() - i < 4 && (s[i] & 0xc0) == 0x80) --i;
  auto b = static_cast<unsigned char>(s[i]);
  size_t width = b >= 240 ? 4 : b >= 224 ? 3 : b >= 192 ? 2 : 1;
  return s.size() - i < width ? i : s.size();
}
struct Tokenizer::Pattern {
  bool word_breaks = false;
  bool has_jit = false;
  pcre2_code* regex = nullptr;
  ~Pattern() {
    if (regex) pcre2_code_free(regex);
  }
};
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(const fs::path& root) : pattern_(std::make_unique<Pattern>()), pieces_(Vocab) {
  static constexpr std::string_view GlimmerRegex =
      R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
      R"(|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
  auto compile_regex = [&](std::string_view regex) {
    // Use the additional edit boundaries only for the known Glimmer
    // pre-tokenizer. A different regex falls back to complete special tokens.
    pattern_->word_breaks = regex == GlimmerRegex;
    int err;
    PCRE2_SIZE offset;
    pattern_->regex = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(regex.data()), regex.size(),
                                    PCRE2_UTF | PCRE2_UCP, &err, &offset, nullptr);
    check(pattern_->regex, "Unable to compile tokenizer split pattern");
    pattern_->has_jit = pcre2_jit_compile(pattern_->regex, PCRE2_JIT_COMPLETE) == 0;
  };
  auto finish_vocab = [&] {
    check(ids_.size() == Bos && special_.size() == Vocab - Bos && piece(Bos) == "<|begin_of_text|>" &&
              piece(Eot) == "<|eot|>" && piece(Message) == "<|message|>" && piece(Patch) == "<|patch|>" &&
              piece(Start) == "<|start|>" && piece(ToolRole) == "tool",
          "Incompatible tokenizer vocabulary");
    for (int i = 0; i < 256; ++i) bytes_[i] = ids_.at(std::string(1, char(i)));
  };

  if (is_gguf_target(root)) {
    GgufFile gguf(resolve_gguf_path(root, WeightSet::Text), /*load_large_arrays=*/true);
    check(gguf.str("tokenizer.ggml.model") == "gpt2", "Expected byte-level GPT-2 BPE tokenizer in GGUF");
    if (gguf.has("tokenizer.ggml.pre")) {
      const auto& pre = gguf.str("tokenizer.ggml.pre");
      check(pre == "inkling2" || pre == "llama4" || pre == "muse-glimmer",
            "Unsupported GGUF pre-tokenizer: " + pre);
    }
    compile_regex(GlimmerRegex);
    const auto& tokens = gguf.str_array("tokenizer.ggml.tokens");
    const auto types = gguf.int_array("tokenizer.ggml.token_type");
    check(tokens.size() == Vocab && types.size() == Vocab, "Incompatible GGUF tokenizer size");
    ids_.reserve(Bos);
    for (int id = 0; id < Bos; ++id) {
      check(types[id] == 1, "Unexpected token type in GGUF base vocabulary");
      pieces_[id] = from_gpt2(tokens[id]);
      ids_.emplace(pieces_[id], id);
    }
    for (int id = Bos; id < Vocab; ++id) {
      check(types[id] != 1, "Unexpected normal token in GGUF special range");
      pieces_[id] = tokens[id];
      special_.emplace(pieces_[id], id);
      if (pieces_[id].find_first_of(" \r\n") != std::string::npos) pattern_->word_breaks = false;
    }
    finish_vocab();
    const auto& pairs = gguf.str_array("tokenizer.ggml.merges");
    merges_.reserve(pairs.size());
    int rank = 0;
    for (const auto& entry : pairs) {
      size_t sp = entry.find(' ');
      check(sp != std::string::npos && entry.find(' ', sp + 1) == std::string::npos,
            "Invalid GGUF BPE merge entry");
      auto a = from_gpt2(std::string_view(entry).substr(0, sp));
      auto b = from_gpt2(std::string_view(entry).substr(sp + 1));
      auto key = pair_key(ids_.at(a), ids_.at(b));
      merges_.emplace(key, Merge{rank++, ids_.at(a + b)});
    }
    return;
  }

  const auto file = Json::parse(read_file(root / "tokenizer.json"));
  const auto& model = file.at("model");
  check(model.at("type") == "BPE" && model.at("ignore_merges") == true &&
            model.at("vocab").size() == Bos && file["added_tokens"].size() == Vocab - Bos,
        "Expected Glimmer byte-level BPE tokenizer");
  const auto& regex = file["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"].as_string();
  compile_regex(regex);
  ids_.reserve(Bos);
  for (const auto& [text, value] : model["vocab"].items()) {
    int id = value.get<int>();
    check(id >= 0 && id < Bos && pieces_[id].empty(), "Invalid BPE ID");
    pieces_[id] = from_gpt2(text);
    ids_.emplace(pieces_[id], id);
  }
  for (auto& sp : file["added_tokens"]) {
    int id = sp.at("id").get<int>();
    check(id >= Bos && id < Vocab && pieces_[id].empty(), "Invalid special ID");
    pieces_[id] = sp.at("content").as_string();
    special_.emplace(pieces_[id], id);
    if (pieces_[id].find_first_of(" \r\n") != std::string::npos) pattern_->word_breaks = false;
  }
  finish_vocab();
  const auto& pairs = model["merges"];
  merges_.reserve(pairs.size());
  int rank = 0;
  for (const auto& item : pairs) {
    auto a = from_gpt2(item[0].as_string()), b = from_gpt2(item[1].as_string());
    auto key = pair_key(ids_.at(a), ids_.at(b));
    merges_.emplace(key, Merge{rank++, ids_.at(a + b)});
  }
}
void Tokenizer::bpe(std::string_view word, Tokens& out) const {
  if (word.empty()) return;
  if (word.size() == 1) {
    out.push_back(bytes_[static_cast<unsigned char>(word[0])]);
    return;
  }
  if (auto it = ids_.find(word); it != ids_.end()) {
    out.push_back(it->second);
    return;
  }
  // Stable rank heap and a linked list avoid quadratic behavior on long
  // unsplit runs. Old heap entries are discarded when either symbol changes.
  struct Symbol {
    int id, prev, next;
  };
  struct Candidate {
    int rank, pos, result;
    uint64_t key;
    bool operator<(const Candidate& b) const { return rank == b.rank ? pos > b.pos : rank > b.rank; }
  };
  struct Scratch {
    std::vector<Symbol> nodes;
    std::vector<Candidate> heap;
  };
  thread_local Scratch scratch;
  auto& nodes = scratch.nodes;
  auto& heap = scratch.heap;
  int n = int(word.size());
  nodes.resize(n);
  heap.clear();
  auto insert = [&](int p) {
    if (p < 0 || nodes[p].next >= n) return;
    uint64_t key = pair_key(nodes[p].id, nodes[nodes[p].next].id);
    auto it = merges_.find(key);
    if (it != merges_.end()) {
      heap.push_back({it->second.rank, p, it->second.result, key});
      std::push_heap(heap.begin(), heap.end());
    }
  };
  for (int i = 0; i < n; ++i) nodes[i] = {bytes_[static_cast<unsigned char>(word[i])], i - 1, i + 1};
  for (int i = 0; i < n - 1; ++i) insert(i);
  while (!heap.empty()) {
    std::pop_heap(heap.begin(), heap.end());
    auto top = heap.back();
    heap.pop_back();
    auto& left = nodes[top.pos];
    if (left.next == n || left.id < 0) continue;
    auto& right = nodes[left.next];
    if (pair_key(left.id, right.id) != top.key) continue;
    left.id = top.result;
    left.next = right.next;
    if (left.next < n) nodes[left.next].prev = top.pos;
    right.id = -1;
    insert(left.prev);
    insert(top.pos);
  }
  for (int i = 0; i < n; i = nodes[i].next) out.push_back(nodes[i].id);
}
Tokens Tokenizer::encode(std::string_view text, bool recognize_special, bool add_bos) const {
  check(text.size() <= MaxTextBytes, "Input exceeds the 32 MiB text limit");
  constexpr size_t Grain = 64 * 1024, MaxParts = 8;
  if (text.size() < 2 * Grain || !pattern_->word_breaks)
    return encode_part(text, recognize_special, add_bos);

  // Allow one large input at a time to use extra CPU cores. Independent
  // HTTP requests can still tokenize on their own thread without waiting.
  static std::mutex workers;
  std::unique_lock lock(workers, std::try_to_lock);
  if (!lock) return encode_part(text, recognize_special, add_bos);
  size_t target = std::min({MaxParts, text.size() / Grain, size_t(std::thread::hardware_concurrency())});
  std::array<size_t, MaxParts + 1> cuts{};
  size_t count = 1;
  for (size_t i = 1; i < target; ++i) {
    size_t pos = text.size() * i / target;
    const size_t end = pos + Grain / 2;
    // A boundary inside a word, whitespace run, special token or Unicode
    // character could change the BPE. Skip a cut if none is known safe.
    while (pos < end && !independent_word(text, pos)) ++pos;
    if (pos < end) cuts[count++] = pos;
  }
  if (count == 1) return encode_part(text, recognize_special, add_bos);
  cuts[count] = text.size();
  std::array<std::future<Tokens>, MaxParts> jobs;
  for (size_t i = 1; i < count; ++i) {
    auto part = text.substr(cuts[i], cuts[i + 1] - cuts[i]);
    jobs[i] = std::async(
        [this, part, recognize_special] { return encode_part(part, recognize_special, false); });
  }
  auto result = encode_part(text.substr(0, cuts[1]), recognize_special, add_bos);
  std::array<Tokens, MaxParts - 1> pieces;
  size_t total = result.size();
  for (size_t i = 1; i < count; ++i) {
    pieces[i - 1] = jobs[i].get();
    total += pieces[i - 1].size();
  }
  result.reserve(total);
  for (const auto& part : pieces) result.insert(result.end(), part.begin(), part.end());
  return result;
}
Tokens Tokenizer::encode_part(std::string_view text, bool recognize_special, bool add_bos) const {
  Tokens result;
  result.reserve(text.size() / 3 + 16);
  if (add_bos) result.push_back(Bos);
  struct MatchCache {
    const pcre2_code* owner = nullptr;
    pcre2_match_data* match = nullptr;
    pcre2_match_context* ctx = nullptr;
    pcre2_jit_stack* stack = nullptr;
    ~MatchCache() {
      if (match) pcre2_match_data_free(match);
      if (ctx) pcre2_match_context_free(ctx);
      if (stack) pcre2_jit_stack_free(stack);
    }
    void ensure(const pcre2_code* code, bool jit) {
      if (!ctx) {
        ctx = pcre2_match_context_create(nullptr);
        check(bool(ctx), "Cannot allocate tokenizer match context");
        if (jit) {
          stack = pcre2_jit_stack_create(32768, 1048576, nullptr);
          if (stack) pcre2_jit_stack_assign(ctx, nullptr, stack);
        }
      }
      if (owner != code || !match) {
        if (match) pcre2_match_data_free(match);
        match = pcre2_match_data_create_from_pattern(code, nullptr);
        check(bool(match), "Cannot allocate tokenizer match state");
        owner = code;
      }
    }
  };
  thread_local MatchCache cache;
  cache.ensure(pattern_->regex, pattern_->has_jit);
  auto* match = cache.match;
  auto* ctx = cache.ctx;
  const bool use_jit = pattern_->has_jit;
  auto ordinary = [&](std::string_view part) {
    if (part.empty()) return;
    const auto* ptr = reinterpret_cast<PCRE2_SPTR>(part.data());
    const size_t len = part.size();
    for (size_t off = 0; off < len;) {
      int rc = (off && use_jit)
                   ? pcre2_jit_match(pattern_->regex, ptr, len, off, PCRE2_NO_UTF_CHECK, match, ctx)
                   : pcre2_match(pattern_->regex, ptr, len, off, off ? PCRE2_NO_UTF_CHECK : 0, match, ctx);
      if (rc == PCRE2_ERROR_NOMATCH) {
        bpe(part.substr(off), result);
        break;
      }
      check(rc > 0, "Tokenizer split failed. Check UTF-8 encoding and input size");
      auto* pos = pcre2_get_ovector_pointer(match);
      check(pos[1] > off, "Empty tokenizer match");
      if (pos[0] > off) bpe(part.substr(off, pos[0] - off), result);
      bpe(part.substr(pos[0], pos[1] - pos[0]), result);
      off = pos[1];
    }
  };
  size_t begin = 0;
  if (recognize_special) {
    for (size_t pos = text.find("<|"); pos != text.npos; pos = text.find("<|", pos + 2)) {
      auto window = text.substr(pos, 32);
      size_t end = window.find("|>", 2);
      if (end == window.npos) continue;
      auto it = special_.find(window.substr(0, end + 2));
      if (it == special_.end()) continue;
      ordinary(text.substr(begin, pos - begin));
      result.push_back(it->second);
      pos += end;
      begin = pos + 2;
    }
  }
  ordinary(text.substr(begin));
  return result;
}
bool Tokenizer::independent_word(std::string_view text, size_t pos) const {
  // No Glimmer match spans an ASCII alphanumeric, a space and the
  // following alphanumeric. Restart *before* the space so the next word
  // can absorb it. A newline ends before an alphanumeric as well.
  if (!pattern_->word_breaks || !pos || pos + 1 >= text.size()) return false;
  auto word = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
  };
  char before = text[pos - 1];
  if (text[pos] == ' ') return word(before) && word(text[pos + 1]);
  if (before != '\n' && before != '\r') return false;
  // Only whitespace or '/' can continue a match past a line ending.
  // These UTF-8 lead bytes cover U+0400–06FF and U+4000–DFFF, including
  // Cyrillic, Arabic, Han and Hangul. Neither range includes whitespace.
  auto lead = static_cast<unsigned char>(text[pos]);
  return word(text[pos]) || (lead >= 0xd0 && lead <= 0xdb) || (lead >= 0xe4 && lead <= 0xed);
}
Tokens PromptCache::encode(const Tokenizer& tok, std::string_view text, bool add_bos) {
  check(text.size() <= MaxTextBytes, "Input exceeds the 32 MiB text limit");
  constexpr size_t minimum = 4096;
  if (text.size() < minimum) {
    *this = {};
    return tok.encode(text, true, add_bos);
  }
  size_t bytes = 0, count = 0;
  if (added_bos_ == add_bos && !source_.empty()) {
    if (text == source_) return tokens_;
    size_t common = 0, end = std::min(text.size(), source_.size());
    while (end - common >= minimum &&
           !std::memcmp(text.data() + common, source_.data() + common, minimum))
      common += minimum;
    while (common < end && text[common] == source_[common]) ++common;
    if (common >= minimum) {
      // Walk back through exact token boundaries. Stay inside the common
      // prefix for both bytes of lookahead, including around UTF-8 edits.
      count = tokens_.size();
      bytes = source_.size();
      while (count > size_t(add_bos)) {
        if (bytes <= common && tokens_[count - 1] >= Bos) break;
        if (bytes + 2 <= common && tok.independent_word(text, bytes)) break;
        bytes -= tok.piece(tokens_[--count]).size();
      }
    }
  }
  auto suffix = tok.encode(text.substr(bytes), true, !bytes && add_bos);
  if (!bytes) count = 0;
  if (count + suffix.size() > MaxContext) {
    suffix.insert(suffix.begin(), tokens_.begin(), tokens_.begin() + count);
    return suffix;
  }
  source_.clear();
  tokens_.resize(count);
  tokens_.insert(tokens_.end(), suffix.begin(), suffix.end());
  source_ = text;
  added_bos_ = add_bos;
  return tokens_;
}
const std::string& Tokenizer::piece(int id) const {
  check(id >= 0 && id < Vocab, "Invalid token ID");
  return pieces_[id];
}
std::string Tokenizer::decode(std::span<const int> ids, bool skip_special) const {
  std::string out;
  for (int id : ids)
    if (!skip_special || id < Bos) out += piece(id);
  return out;
}
}  // namespace glimmer
