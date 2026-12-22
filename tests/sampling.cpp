#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>

#include "generation.h"
using namespace glimmer;

void test_lookup() {
  using draft::PromptLookup;
  Tokens source(180);
  std::iota(source.begin(), source.end(), 100);
  source[75] = source[38];
  source[76] = source[39];
  Tokens reply = source;
  reply[38] = reply[75] = 500;
  reply[39] = reply[76] = 501;
  auto probe = [&](PromptLookup& lookup, int i, int limit = MaxVerify) {
    return lookup.find(source, std::span(reply).first(i), reply[i], limit);
  };
  PromptLookup lookup;
  check(probe(lookup, 5).empty() && probe(lookup, 25, 15).empty(),
        "Lookup guessed without enough history or room");
  auto first = probe(lookup, 25);
  check(first.size() == MaxVerify && first[13] == source[38], "Original prompt span not found");
  lookup.observe(13);
  auto second = probe(lookup, 57);
  check(second.size() == MaxVerify && std::equal(second.begin(), second.end(), reply.begin() + 57),
        "Lookup lost an aligned replacement");
  lookup.observe(MaxVerify);
  check(probe(lookup, 89, 16).size() == 16, "Lookup ignored the batch limit");
  lookup.observe(2);
  check(probe(lookup, 117).size() == MaxVerify, "Lookup stopped after one miss");
  lookup.observe(1);
  check(probe(lookup, 132).empty(), "Lookup failed to back off");
  PromptLookup other;
  check(probe(other, 57)[18] == source[75], "A replacement leaked into another request");
  PromptLookup media;
  source[86] = -1;
  check(probe(media, 73).empty(), "Lookup crossed a media position");
  source[86] = Eot;
  PromptLookup control;
  check(probe(control, 73).empty(), "Lookup crossed a special token");
  source[86] = reply[86];
  reply[65] += 1;  // A different suffix with the same four hash inputs.
  PromptLookup collision;
  check(probe(collision, 73).empty(), "Lookup used a hash collision");
  // A fresh hit starts small. A complete verified block can unlock a
  // longer contiguous copy, still limited by the available token budget.
  Tokens document(400);
  std::iota(document.begin(), document.end(), 23);
  PromptLookup extended;
  auto span = [&](int offset, int limit = MaxLookup) {
    return extended.find(document, std::span(document).first(offset), document[offset], limit);
  };
  check(span(32).size() == MaxVerify, "First match was too speculative");
  extended.observe(MaxVerify);
  check(span(64).size() == MaxLookup, "A complete copy did not expand the next lookup");
  extended.observe(MaxLookup);
  check(span(192, 79).size() == 64, "Lookup exceeded the remaining output budget");
  extended.observe(19);
  check(span(211).size() == MaxVerify, "A partial match did not reduce the next lookup");
  // A rejected edit can change the number of tokens. Verify that the next
  // full block still points into the right place in the original prompt.
  for (auto [removed, added] : {std::pair{2, 4}, {3, 1}, {0, 2}, {2, 0}}) {
    Tokens original(350);
    std::iota(original.begin(), original.end(), 23);
    std::copy_n(original.begin() + 38, 5, original.begin() + 81);
    Tokens edited = original;
    for (int at : {81, 38}) {
      edited.erase(edited.begin() + at, edited.begin() + at + removed);
      edited.insert(edited.begin() + at, added, 611);
    }
    PromptLookup rename;
    auto guess = [&](int offset) {
      return rename.find(original, std::span(edited).first(offset), edited[offset], MaxLookup);
    };
    check(guess(25).size() == MaxVerify, "First edit probe failed");
    rename.observe(13);
    int at = 66 + added - removed;
    auto revised = guess(at);
    check(revised.size() == MaxVerify && std::equal(revised.begin(), revised.end(), edited.begin() + at),
          "Failed to reuse a length-changing edit");
    rename.observe(MaxVerify);
    at += MaxVerify;
    auto following = guess(at);
    check(following.size() == MaxLookup &&
              std::equal(following.begin(), following.end(), edited.begin() + at),
          "Edit shifted the next block");
  }
  // Two occurrences have identical hash inputs. Only the second suffix
  // matches in full. The first must not evict the matching continuation.
  Tokens repeat = document;
  std::copy_n(repeat.begin() + 120, 12, repeat.begin() + 20);
  repeat[23] = 616;
  PromptLookup chain;
  auto later = chain.find(repeat, std::span(document).first(131), document[131], MaxVerify);
  check(later.size() == MaxVerify && later[1] == document[132], "Hash collision lost the second hit");
}

void test_adaptive_tree() {
  draft::Proposal p{};
  for (int t = 1; t < BlockSize; ++t)
    for (int j = 0; j < draft::Top; ++j) p.candidates[t][j].id = t * 100 + j;
  constexpr int pos = MaxContext - BlockSize;
  draft::Tree uniform(p, 37, BlockSize, BlockSize - 1, 1.5f);
  check(uniform.preferred_width(4096, BlockSize, false) == BlockSize &&
            uniform.preferred_width(pos, BlockSize, true) == 8 &&
            uniform.preferred_width(pos, BlockSize, false) == 4,
        "Uncertain tree did not shrink at long context");
  for (auto& step : p.transition)
    for (auto& row : step) row[0] = 80.f;
  draft::Tree certain(p, 37, BlockSize, BlockSize - 1, 1.5f);
  check(certain.preferred_width(pos, BlockSize, true) == BlockSize,
        "A high-confidence continuation should keep its full depth");
  for (int width : {4, 8, 16}) {
    draft::Tree narrow(p, 37, width, BlockSize - 1, 1.5f);
    for (int i = 0; i < width; ++i)
      check(narrow.ids[i] == certain.ids[i] && narrow.parent[i] == certain.parent[i] &&
                narrow.paths[i].depth == i,
            "Pruning the tree changed a retained node");
  }
}

void test_nucleus() {
  std::mt19937 random(1851);
  std::vector<float> logits(Vocab);
  // Include common scores split across the cutoff, signed zeros, a
  // heavy tail and adjusted scores that are no longer representable as BF16.
  for (int shape = 0; shape < 3; ++shape) {
    for (auto& v : logits) v = float(BF(-16.f + .001f * (random() % 12000)));
    for (int id = 0; id < 1700; ++id) {
      if (!shape)
        logits[id] = id % 3 == 0 ? -0.f : 0.f;
      else
        logits[id] = float(BF((int(random() % 600) - 200) * .025f));
    }
    if (shape == 2) logits[1777] = logits[1779] = 20.f;
    for (auto method : {"cdf", "gumbel"}) {
      for (int k : {0, 257, 1024, 4096, 16384}) {
        for (double top_p : {.15, .95, 1.}) {
          Sampler ref(Json{{"seed", random()},
                           {"sampler", method},
                           {"temperature", .85},
                           {"top_k", k},
                           {"top_p", top_p},
                           {"frequency_penalty", .03},
                           {"presence_penalty", -.21},
                           {"repetition_penalty", 1.014}});
          auto fast = ref;
          for (int round = 0; round < 3; ++round) {
            if (round) {
              for (int j = 0; j < 96; ++j) {
                int id = random() % 1900;
                ref.observe(id);
                fast.observe(id);
              }
            }
            int a = ref.next(logits), b = fast.next_bf16(logits);
            check(a == b && ref.rng == fast.rng, "Compressed nucleus changed sampling");
            check(fast.best.size() <= ref.best.size() &&
                      std::equal(fast.best.begin(), fast.best.end(), ref.best.begin()),
                  "A retained candidate or its weight changed");
          }
        }
      }
    }
  }
}

int main() try {
  test_lookup();
  test_adaptive_tree();
  test_nucleus();
  // Manufacture a tiny probability distribution in the full model vocabulary.
  std::vector<float> logits(Vocab, -1000);
  logits[2] = logits[3] = 1.5f;
  logits[7] = 1.f;
  Sampler greedy(Json{{"temperature", 0}});
  check(greedy.next(logits) == 2, "Greedy ties should select the lower ID");
  Sampler penalties(Json{{"temperature", 0}, {"presence_penalty", .5}, {"frequency_penalty", .3}});
  penalties.observe(2);
  check(penalties.next(logits) == 3, "Previously used token should be penalized");
  penalties.observe(3);
  check(penalties.next(logits) == 7, "Frequency and presence penalties were not applied");
  Sampler nucleus(Json{{"seed", 5}, {"top_k", 3}, {"top_p", .35}});
  for (int i = 0; i < 20; ++i)
    check(nucleus.next(logits) == 2, "Top-p threshold selected too many candidates");
  Json options{{"seed", 1234}, {"top_k", 2}, {"top_p", 1.0}};
  Sampler first(options), second(options);
  int seen = 0;
  for (int i = 0; i < 200; ++i) {
    int id = first.next(logits);
    check((id == 2 || id == 3) && id == second.next(logits), "Unstable top-k or seed");
    seen += (id == 2);
  }
  check(seen > 60 && seen < 140, "Sampling bias");
  // Shared randomness changes the order in a seeded stream but not the
  // categorical distribution. Previewing draft keys must consume no draws.
  options["sampler"] = "gumbel";
  options["top_k"] = 3;
  options["top_p"] = .9;
  Sampler noise(options), control(options);
  check(noise.shared && !first.shared && Sampler(Json::object()).shared, "Unexpected sampler default");
  draft::Proposal proposals{};
  for (int t = 1; t < BlockSize; ++t)
    for (int i = 0; i < draft::Top; ++i) proposals.candidates[t][i].id = i;
  int freq[3]{};
  for (int i = 0; i < 4096; ++i) {
    if (i % 4 == 0) noise.guide(proposals);
    int id = noise.next(logits);
    check(id == control.next(logits), "Draft preview consumed target randomness");
    check(id == 2 || id == 3 || id == 7, "Unexpected Gumbel token");
    ++freq[id == 2 ? 0 : id == 3 ? 1 : 2];
  }
  double p = 1. / (2 + std::exp(-.5));
  for (int i = 0; i < 3; ++i)
    check(std::abs(freq[i] / 4096. - (i == 2 ? 1 - 2 * p : p)) < .035,
          "Gumbel probabilities outside tolerance");
  options["top_p"] = .3;
  Sampler limited(options);
  for (int i = 0; i < 8; ++i) check(limited.next(logits) == 2, "Gumbel ignored the nucleus");
  // Compare both the single-pass BF16 ranking and the full-precision
  // penalty path to a comparison sort over the complete vocabulary.
  std::mt19937 random(9582);
  for (auto& v : logits) v = float(BF((int(random() % 12001) - 6000) * .002f));
  logits[0] = -0.f;
  logits[9] = 0.f;
  for (float penalty : {0.f, .0371f}) {
    std::vector<std::pair<float, int>> sorted;
    Sampler wide(Json{{"seed", 1234}, {"top_k", 0}, {"presence_penalty", penalty}});
    for (int id = 0; id < Vocab; ++id) {
      if (id % 5 == 0) wide.observe(id);
      sorted.emplace_back(logits[id] - (id % 5 == 0 && id < Bos ? penalty : 0.f), -id);
    }
    std::sort(sorted.begin(), sorted.end(), std::greater<>());
    wide.next(logits);
    for (int i = 0; i < Vocab; ++i)
      check(wide.best[i].second == sorted[i].second, "Vocabulary order changed");
  }
  for (auto bad : {Json{{"temperature", -1}}, Json{{"top_p", 0}}, Json{{"top_k", Vocab + 1}},
                   Json{{"repetition_penalty", 0}}, Json{{"sampler", "invalid"}}}) {
    bool failed = false;
    try {
      Sampler rejected(bad);
    } catch (const std::exception&) {
      failed = true;
    }
    check(failed, "Invalid sampling parameter accepted");
  }
  std::cout << "Sampling, tie-breaking, seed, penalties and validation passed.\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
