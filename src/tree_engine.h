#pragma once
// The tree engine: a first pass builds the word dictionary, then the word list
// and the text, with dictionary words replaced by their codes, are coded with
// the TreePredictor.
#include <string>
#include <vector>

#include "predictor.h"

namespace cz {

// Optional accounting: the bits of each coded token are shared equally among
// the input bytes it stands for.
struct TreeCosts {
  const u8* labels = nullptr;    // class of each input byte
  double* class_bits = nullptr;  // per class
  u64* class_bytes = nullptr;
  float* costs = nullptr;        // per input byte, or nullptr
  double list_bits = 0;          // bits spent on the word list
};

struct TreeCoded {
  std::vector<u8> coded;
  u64 stream_size = 0, list_size = 0;  // coded stream, and the word list at its start
  std::size_t words = 0;
  std::string stats;
};

TreeCoded tree_encode(const std::vector<u8>& in, const Config& cfg, TreeCosts* acct);
// False if the stream is corrupt or does not decode to `size` bytes.
bool tree_decode(const u8* p, const u8* end, u64 size, u64 stream_size, u64 list_size, const Config& cfg,
                 std::vector<u8>& out);

}  // namespace cz
