#pragma once
// Predictor of the tree engine: the context tree with CTW and the match tree,
// combined by a gated mixer and an APM, over the dictionary-coded stream.
// Optionally the mixer and an APM also use the wikitext parser's mode, with
// the parser reading the original text expanded from the coded stream.
#include <memory>
#include <string>

#include "context_tree.h"
#include "dictionary.h"

namespace cz {

class TreePredictor {
 public:
  // mode_mix: 0 off, 1 mixer weights by mode and bit, 2 by mode and partial byte.
  TreePredictor(const TreeConfig& cfg, int mode_mix, bool mode_apm, u64 stream_len);
  ~TreePredictor();
  TreePredictor(const TreePredictor&) = delete;
  TreePredictor& operator=(const TreePredictor&) = delete;

  u32 p();               // P(next bit is 1) as 16-bit fixed point, in [16, 65520]
  void update(int bit);  // learn the bit that was coded
  // Called before the first byte of the coded text, after the word list.
  void begin_text(const Dictionary* dict);
  std::string stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cz
