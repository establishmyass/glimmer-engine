#include "tokenizer.h"

#include <future>
#include <iostream>
#include <random>

#include "json.h"
#include "repetition.h"
using namespace glimmer;
void repetitions(const Tokenizer& tok) {
  std::string source;
  for (int i = 70; i < 155; ++i)
    source += "    results[" + std::to_string(i) + "] = values[" + std::to_string(i + 1) + "]\n";
  auto ids = tok.encode(source);
  auto sequence = std::span(ids);
  for (int i = 24; i < 32; ++i) {
    Repetition r;
    auto part = sequence.first(i);
    auto guess = r.propose(tok, part, ids[i], MaxLookup, i);
    check(std::equal(guess.begin(), guess.end(), ids.begin() + i), "Incorrect short repetition");
  }
  Repetition r;
  int pos = 214;
  auto probe = [&](int n) { return r.propose(tok, sequence.first(pos), ids[pos], n, pos); };
  for (int width : {MaxVerify, 64, MaxLookup}) {
    auto guess = probe(MaxLookup);
    check(int(guess.size()) == width && std::equal(guess.begin(), guess.end(), ids.begin() + pos),
          "Repeated counter proposal changed");
    r.observe(width);
    pos += width;
  }
  check(probe(9).empty(), "Prediction exceeded remaining budget");
  check(probe(53).size() == 48, "Incorrect partial block size");
  r.observe(2);
  pos += 2;
  check(probe(64).empty(), "Failed repetition did not back off");
  pos += 130;
  ids[pos - 4] = Eot;
  check(probe(64).empty(), "Prediction crossed a message boundary");
  // Copy a nonperiodic fragment from the same response, then try the
  // same copy across a message boundary and with one token changed.
  Tokens answer(500);
  for (int i = 0; i < 500; ++i) answer[i] = 1100 + i;
  std::copy_n(answer.begin() + 10, 25, answer.begin() + 475);
  Repetition copy;
  auto tail = [&] {
    return copy.propose(tok, std::span(answer).first(499), answer.back(), MaxVerify, 500);
  };
  auto found = tail();
  check(found.size() == MaxVerify && std::equal(found.begin(), found.end(), answer.begin() + 34),
        "Missing repeated fragment");
  answer[250] = Eom;
  check(tail().empty(), "Copied across a message boundary");
  answer[250] = 1350;
  ++answer[490];
  check(tail().empty(), "Copied a fragment with a mismatched suffix");
}
void large_prompt(const Tokenizer& tok) {
  std::string line = "Test 1234 A'LL 日本語\r\n words <|eot|> 👋 \t 999!\n";
  std::string text;
  for (int i = 0; i < 10000; ++i) text += line;
  auto compare = [&](bool special, bool bos) {
    auto unit = tok.encode(line, special);
    Tokens expected;
    if (bos) expected.push_back(Bos);
    for (int i = 0; i < 10000; ++i) expected.insert(expected.end(), unit.begin(), unit.end());
    check(tok.encode(text, special, bos) == expected, "Large input changed token boundaries");
  };
  // Several threads may use the same immutable tokenizer for the editor
  // token count and for inference. Only the first piece can supply a BOS.
  auto other = std::async(std::launch::async, compare, false, true);
  compare(true, false);
  other.get();
  compare(true, true);
  compare(false, false);
  auto malformed = text;
  malformed[malformed.size() - 2] = char(0xff);
  bool invalid = false;
  try {
    tok.encode(malformed);
  } catch (const std::runtime_error&) {
    invalid = true;
  }
  check(invalid, "Invalid UTF-8 was accepted in the final piece");
}

int main(int argc, char** argv) try {
  Tokenizer tok(model_path());
  if (argc > 1) {
    std::string line;
    while (std::getline(std::cin, line)) {
      auto text = Json::parse(line).as_string();
      auto ids = tok.encode(text);
      check(tok.decode(ids) == text, "Tokenizer failed roundtrip");
      std::cout << Json(ids).dump() << '\n';
    }
  } else {
    repetitions(tok);
    large_prompt(tok);
    check(tok.encode("The capital of France is", false, true) == Tokens{Bos, 954, 7963, 323, 11698, 373},
          "Raw tokens mismatch");
    check(tok.encode("<|start|><|message|><|eot|>") == Tokens{Start, Message, Eot},
          "Special token mismatch");
    for (std::string symbol : {"é", "謝", "🦊"}) {
      for (size_t i = 1; i < symbol.size(); ++i)
        check(utf8_prefix("abc" + symbol.substr(0, i)) == 3, "Premature UTF-8 stream split");
      check(utf8_prefix(symbol) == symbol.size(), "Complete code point was withheld");
    }
    for (auto text : {"\n\t hello  THERE 👩‍💻", "café 中文 العربية 👋🏾", "\r\n\n 12345\r\n",
                      "a<|eot|><|eot|>b"}) {
      auto ids = tok.encode(text);
      check(tok.decode(ids) == text, "Tokenizer failed roundtrip");
    }
    PromptCache cache;
    std::string long_text;
    for (int i = 0; i < 512; ++i) long_text += "Apples, pears and oranges.\n";
    for (bool bos : {false, true, false}) {
      for (auto suffix : {"<|eot|>\nA", "<|eot|>\nA", "<|eot|>\nApple", "<|eot|>\n🍏", "<|eot|>\n🍎",
                          "<|eot", "<|eot|>", "<|eot|><|start|>assistant", "ordinary", "ordinarily"}) {
        auto text = long_text + suffix;
        check(cache.encode(tok, text, bos) == tok.encode(text, true, bos),
              "A cached prompt changed tokenization");
      }
    }
    // Changing an ordinary suffix must not fuse with the last retained
    // BPE piece or change special-token recognition before the edit.
    std::mt19937 rng(811);
    std::array<std::string, 20> fragments = {"A",  "B",      "ABC",     "012345",   " xx", " 😺",    "é",
                                             "📂", "\n\r\n", "  ",      " ",        "'s",  "'RE",    "/",
                                             "|>", "<|",     "<|eot|>", "abcd1234", "畫",  "\t?!\n/"};
    std::string root;
    for (int i = 0; i < 512; ++i) root += "Seed 007\n";
    for (int i = 0; i < 350; ++i) {
      auto text = root;
      for (int j = 0; j < 50; ++j) text += fragments[rng() % fragments.size()];
      for (int j = 0; j < 3; ++j) {
        bool bos = i % 2;
        check(cache.encode(tok, text, bos) == tok.encode(text, true, bos),
              "Retokenizing an edit changed the prefix");
        text += fragments[rng() % fragments.size()];
      }
    }
    std::cout << "Tokenizer passed\n";
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
