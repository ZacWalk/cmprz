#pragma once
// Bitwise context-mixing predictor. The baseline is a compact PAQ-style model;
// each experiment is a Config flag so all variants share one code path.
#include <memory>
#include <string>

#include "context_tree.h"
#include "core.h"
#include "dictionary.h"
#include "neural.h"

namespace cz {

// kHashEngine is this predictor. kTreeEngine (tree_engine.h) is the 2020 design:
// a context tree with CTW, a match tree and a word dictionary.
enum Engine : int { kHashEngine, kTreeEngine };

struct Config {
  int engine = kHashEngine;
  int mem_bits = 22;      // log2 of 64-byte buckets per hashed context table
  int mode_mix = 0;       // mixer weights selected by parser mode: 0 off, 1 mode x bit, 2 mode x partial byte
  bool mode_apm = false;  // extra APM keyed by (mode, partial byte)
  bool mode_ctx = false;  // extra context models keyed by mode
  bool ref = false;       // field-reference model: previous value of the same field
  bool numeric = false;   // computed predictions for derivable numbers
  bool mode_null = false; // control: mode features see a constant mode (same capacity, no information)
  bool hist = false;      // bit-history states mapped through adaptive StateMaps (indirect modelling)
  bool sparse = false;    // sparse (skip) contexts
  bool nn_gate = false;   // neural gate mixer: network features set the mixing weights (needs nn)
  bool nn_lsh = false;    // context models keyed by hashed signs of the network's hidden state (needs nn)
  bool tree = false;      // context tree inputs: CTW, deepest context and its counts
  bool bst_match = false; // match tree input: longest repeat from a binary search tree of positions
  NeuralConfig nn;        // online-trained neural predictor (off by default)
  float lr = 0.02f;       // mixer learning rates (tuned on the first 10 MB of enwik8)
  float lr2 = 0.0005f;
  TreeConfig tree_cfg;    // context tree, match tree and tree engine mixer
  DictConfig dict;        // tree engine word dictionary

  u32 pack_flags() const;
  void unpack_flags(u32 flags);
  bool extended() const { return engine == kTreeEngine || tree || bst_match; }  // header carries tree settings
  std::string describe() const;
};

class Predictor {
 public:
  Predictor(const Config& cfg, u64 size);  // size of the input, for the tree components
  ~Predictor();
  Predictor(const Predictor&) = delete;
  Predictor& operator=(const Predictor&) = delete;

  u32 p();               // P(next bit is 1) as 16-bit fixed point, in [16, 65520]
  void update(int bit);  // learn the bit that was coded
  std::string diagnostics() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cz
