#include <algorithm>
#include <cmath>
#include <utility>

#include "draft.h"

namespace glimmer::draft {
namespace {
struct Node {
  float score;
  int parent, rank, token;
  bool operator<(const Node& other) const {
    if (score != other.score) return score < other.score;
    if (token != other.token) return token > other.token;
    return parent > other.parent;
  }
};
}  // namespace

Tree::Tree(const Proposal& p, int anchor, int width, int max_depth, float temperature) {
  check(width >= 1 && width <= MaxVerify && max_depth > 0 && max_depth < BlockSize &&
            (max_depth > 1 || width <= Top + 1) && temperature > 0,
        "Invalid verification tree");
  // Best first search by cumulative conditional log probability. An edge
  // always decreases the score. Parents therefore precede their children.
  Node queue[MaxVerify * Top];
  queue[0] = {0, -1, 0, anchor};
  int count = 1;
  for (int i = 0; i < width; ++i) {
    std::pop_heap(queue, queue + count);
    Node node = queue[--count];
    if (i < 16) {
      // The ancestors of a node are always in the same prefix of the
      // tree. Summing path probabilities estimates the accepted length.
      first_sixteen += std::exp(node.score);
      if (i == 3) first_four = first_sixteen;
      if (i == 7) first_eight = first_sixteen;
    }
    ids[i] = node.token;
    parent[i] = node.parent;
    auto& path = paths[i];
    if (i) {
      path = paths[node.parent];
      path.path[++path.depth] = i;
    }
    if (path.depth == max_depth || i + 1 == width) continue;
    int t = path.depth + 1;
    auto& logits = p.transition[t][node.rank];
    float peak = *std::max_element(logits, logits + Top);
    float score[Top], mass = 0;
    for (int j = 0; j < Top; ++j) {
      score[j] = (logits[j] - peak) / temperature;
      mass += std::exp(score[j]);
    }
    float base = node.score - std::log(mass);
    for (int j = 0; j < Top; ++j) {
      queue[count++] = {base + score[j], i, j, p.candidates[t][j].id};
      std::push_heap(queue, queue + count);
    }
  }
}

// Approximate proposal plus verification time in ms on a warmed 4090.
// Use the same estimates for sizing a tree and for backing off on misses.
float verification_ms(int position, int width) {
  float fraction = float(position) / MaxContext;
  if (width <= 4) return 21.4f + 7.5f * fraction;
  if (width <= 8) return 21.4f + 12.5f * fraction;
  if (width <= 16) return 22.0f + 24.5f * fraction;
  return 23.4f + 50.0f * fraction;
}
int Tree::preferred_width(int position, int width, bool greedy) const {
  if (position < 163840 || (width != 8 && width != 16)) return width;
  if (greedy && position < 262144) return width;
  if (!greedy && position < 524288) return 8;
  // Discount deeper matches, especially when the target is sampling.
  float time = verification_ms(position, 8);
  float penalty = greedy ? 1.1f : 1.3f;
  float extra = penalty * (verification_ms(position, 16) - time);
  if (width == 16 && first_sixteen * time > first_eight * (time + extra)) return 16;
  float saved = penalty * (time - verification_ms(position, 4));
  if (position >= 524288 && first_four * time > first_eight * (time - saved)) return 4;
  return 8;
}

int Tree::child(int row, int token, int width) const {
  for (int i = row + 1; i < width; ++i)
    if (parent[i] == row && ids[i] == token) return i;
  return -1;
}

unsigned PromptLookup::hash(std::span<const int> before, int anchor) {
  unsigned h = unsigned(anchor) * 0x9e3779b1u;
  h ^= unsigned(before.back()) * 0x94d049bbu;
  h ^= unsigned(before[before.size() - 3]) * 0x85ebca6bu;
  h ^= unsigned(before[before.size() - 6]) * 0xc2b2ae35u;
  return h >> 16;
}

void PromptLookup::learn(std::span<const int> prompt, std::span<const int> history, int start) {
  // The last failed continuation fixes the left edge. A newly verified
  // suffix fixes the right edge, even if a rename changed the token count.
  int written = int(history.size()) - position_, read = start - next_;
  if (complete_ || written < Match || written > 2 * MaxVerify || read < Match) return;
  while (read && written && prompt[next_ + read - 1] == history[position_ + written - 1]) {
    --read;
    --written;
  }
  if (!read && !written) return;
  // Include a common token after a pure insertion or deletion. Both sides
  // must advance, and the continuation must not include a control token.
  if (!read || !written) {
    ++read;
    ++written;
  }
  if (read > Edit || written > Edit) return;
  auto before = prompt.subspan(next_, read), after = history.subspan(position_, written);
  auto text = [](int id) { return id >= 0 && id < Bos; };
  if (!std::ranges::all_of(before, text) || !std::ranges::all_of(after, text)) return;
  std::copy(before.begin(), before.end(), from_);
  std::copy(after.begin(), after.end(), to_);
  source_ = read;
  target_ = written;
}

std::span<const int> PromptLookup::find(std::span<const int> prompt, std::span<const int> history,
                                        int anchor, int limit) {
  int n = prompt.size();
  if (misses_ >= 2 || limit < BlockSize || n < Match + BlockSize || history.size() < Match - 1 ||
      anchor < 0 || anchor >= Bos)
    return {};
  auto matches = [&](int i) {
    return i >= Match - 1 && i + BlockSize <= n && prompt[i] == anchor &&
           std::equal(history.end() - Match + 1, history.end(), prompt.begin() + i - Match + 1);
  };
  int pos = int(history.size());
  int expected = next_ + (pos - position_);
  auto replace = [&](int j) {
    return source_ && j + source_ <= n && std::equal(from_, from_ + source_, prompt.begin() + j);
  };
  // A complete block may include a verified rename in its final suffix.
  bool aligned = complete_ && pos == position_ && next_ >= 0 && next_ + BlockSize <= n &&
                 (prompt[next_] == anchor || (replace(next_) && to_[0] == anchor));
  int i = aligned ? next_ : -1;
  if (!aligned && next_ >= 0 && pos >= position_) {
    // Prefer the same occurrence in the source to other near-duplicates.
    if (matches(expected)) i = expected;
    for (int delta = 1; i < 0 && delta <= Edit; ++delta) {
      if (matches(expected + delta))
        i = expected + delta;
      else if (matches(expected - delta))
        i = expected - delta;
    }
    if (i >= 0) learn(prompt, history, i);
  }
  if (i < 0) {
    // Keep the index local to this prompt. Check a bounded chain rather
    // than losing most unique matches to collisions on million-token input.
    if (index_.empty()) {
      index_.resize(65536, -1);
      links_.resize(n);
      for (int j = n - BlockSize; j >= Match - 1; --j) {
        int& first = index_[hash(prompt.first(j), prompt[j])];
        links_[j] = std::exchange(first, j);
      }
    }
    i = index_[hash(history, anchor)];
    for (int tries = 0; i >= 0 && tries < 32 && !matches(i); ++tries) i = links_[i];
    if (!matches(i)) return {};
  }
  // A long proposal is worthwhile only after a complete verified match.
  // Bound streaming gaps when full attention is expensive.
  int budget = !aligned || pos >= 131072 ? MaxVerify : pos >= 32768 ? 64 : MaxLookup;
  int count = 0, j = i;
  while (count < std::min(limit, budget) && j < n && prompt[j] >= 0 && prompt[j] < Bos) {
    if (!source_) {
      ++j;
      ++count;
    } else if (replace(j) && (count || to_[0] == anchor)) {
      if (count + target_ > std::min(limit, budget)) break;
      for (int k = 0; k < target_; ++k) {
        cursor_[count] = j;
        guesses_[count++] = to_[k];
      }
      j += source_;
    } else {
      cursor_[count] = j;
      guesses_[count++] = prompt[j++];
    }
  }
  if (count < BlockSize) return {};
  width_ = count / BlockSize * BlockSize;
  next_ = i;
  position_ = pos;
  if (!source_) return prompt.subspan(i, width_);
  cursor_[count] = j;
  return {guesses_, size_t(width_)};
}
}  // namespace glimmer::draft
