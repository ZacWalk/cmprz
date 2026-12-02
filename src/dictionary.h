#pragma once
// Word dictionary built from the input in a first pass. Words are merged
// bottom-up into a binary tree by where they are used, and a word's code is
// its path in that tree. Words used in similar places share their first code
// bits, so the model can predict the kind of word before the word itself.
#include <string>
#include <vector>

#include "core.h"

namespace cz {

// In the transformed text a dictionary word is two code bytes, 0x80 | path
// bits 13..7 and 0x80 | bits 6..0. kCapital before them upper-cases the first
// letter. kEscape makes the next byte literal: it protects input bytes that
// would otherwise read as codes or markers.
constexpr u8 kEscape = 1;
constexpr u8 kCapital = 2;
constexpr int kCodeBits = 14;

// How the word tree is built. kAgglomerative is the default; the others are
// for comparison, and kNone codes the text without a dictionary.
enum class WordOrder : u8 { kAgglomerative, kBisect, kFrequency, kAlphabet, kSuffix, kRandom, kNone };
const char* word_order_name(WordOrder order);
bool parse_word_order(const char* name, WordOrder& order);

struct DictConfig {
  int max_words = 1 << kCodeBits;
  int min_count = 6;  // occurrences a word needs to enter the dictionary
  WordOrder order = WordOrder::kAgglomerative;
};

class Dictionary {
 public:
  Dictionary() = default;
  // Words in tree order. Codes follow from the order alone: each subtree takes
  // the first half (rounded up) of its words on the left.
  explicit Dictionary(std::vector<std::string> words);

  bool empty() const { return words_.empty(); }
  std::size_t size() const { return words_.size(); }
  const std::string& word(u32 code) const { return words_[std::size_t(by_code_[code])]; }
  const std::string* find(u32 code) const {  // nullptr for an unused code
    return code < by_code_.size() && by_code_[code] >= 0 ? &words_[std::size_t(by_code_[code])] : nullptr;
  }

  std::vector<u8> serialize() const;  // each word followed by '\n'
  static bool parse(const u8* p, std::size_t n, Dictionary& d);

  std::vector<u8> transform(const std::vector<u8>& in) const;
  bool restore(const u8* t, std::size_t n, std::vector<u8>& out) const;

 private:
  std::vector<std::string> words_;
  std::vector<u32> codes_;
  std::vector<int> by_code_;
};

Dictionary build_dictionary(const std::vector<u8>& in, const DictConfig& cfg);

}  // namespace cz
