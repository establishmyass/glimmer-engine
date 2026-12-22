#include "repetition.h"

#include <algorithm>
#include <charconv>

namespace glimmer {
namespace {
int number(const Tokenizer& tok, int id) {
  auto& text = tok.piece(id);
  if (text.empty() || text.size() > 3 || text[0] < '0' || text[0] > '9') return -1;
  int value;
  const auto* end = text.data() + text.size();
  auto result = std::from_chars(text.data(), end, value);
  return result.ptr == end && result.ec == std::errc{} ? value : -1;
}
}  // namespace

std::span<const int> Repetition::propose(const Tokenizer& tok, std::span<const int> generated,
                                         int anchor, int limit, int position) {
  int size = int(generated.size()) + 1;
  if (size < 24 || limit < BlockSize || size < retry_ || anchor < 0 || anchor >= Bos) return {};
  auto at = [&](int i) { return i + 1 == size ? anchor : generated[i]; };
  int cap = position >= 131072 ? MaxVerify : position >= 32768 ? 64 : MaxLookup;
  bool aligned = width_ && position_ + width_ == size;
  int bound = std::min({limit, aligned ? width_ * 2 : MaxVerify, cap});
  // Require two matching cycles, and more evidence for short periods.
  // Stop at special tokens, including message and tool boundaries.
  for (int period = 1; period <= std::min(192, size / 2); ++period) {
    int length = std::max(period, 16);
    if (length + period > size) break;
    std::array<int, 192> delta;
    bool match = true;
    for (int i = size - 1; i >= size - length; --i) {
      int a = at(i - period), b = at(i);
      if (a < 0 || b < 0 || a >= Bos || b >= Bos) {
        match = false;
        break;
      }
      int increment = 0;
      if (a != b) {
        int x = number(tok, a), y = number(tok, b);
        if (x < 0 || y < 0) {
          match = false;
          break;
        }
        increment = y - x;
      }
      int j = (i - size + length) % period;
      if (i + period < size && delta[j] != increment) {
        match = false;
        break;
      }
      delta[j] = increment;
    }
    if (!match) continue;
    // Grow only after a complete verification. Keep blocks smaller
    // when a failed guess would require a long global attention pass.
    guesses_[0] = anchor;
    int n = 1;
    for (; n < bound; ++n) {
      int index = size - period + (n - 1) % period;
      int id = at(index);
      int step = delta[(index - size + length) % period];
      if (step) {
        int next = number(tok, id) + step * ((n - 1) / period + 1);
        if (next < 0 || next > 999) break;
        auto value = std::to_string(next);
        const auto& text = tok.piece(id);
        if (text.front() == '0' && value.size() < text.size())
          value.insert(0, text.size() - value.size(), '0');
        const auto encoded = tok.encode(value, false);
        if (encoded.size() != 1) break;
        id = encoded.front();
      }
      guesses_[n] = id;
    }
    if (n < BlockSize) return {};
    position_ = size;
    width_ = n / BlockSize * BlockSize;
    return std::span(guesses_).first(width_);
  }
  // A repeated code fragment may be separated from its earlier copy
  // by unrelated text. Search only the current message, within a bounded
  // distance. Do not let either occurrence overlap the proposed span.
  constexpr int match = 24, search = 16384;
  if (size < 2 * match + BlockSize) return {};
  const auto tail = generated.last(match - 1);
  const int last = size - match;
  for (int i = size - 2; i >= std::max(match - 1, size - search); --i) {
    int id = generated[i];
    if (id < 0 || id >= Bos) break;
    if (id != anchor || i + BlockSize > last) continue;
    auto start = generated.begin() + (i - (match - 1));
    if (!std::equal(tail.begin(), tail.end(), start)) continue;
    position_ = size;
    width_ = std::min(bound, last - i) / BlockSize * BlockSize;
    return generated.subspan(i, width_);
  }
  return {};
}

void Repetition::observe(int accepted) {
  if (accepted != width_) {
    if (accepted < 8) retry_ = position_ + 128;
    width_ = 0;
  }
}
}  // namespace glimmer
