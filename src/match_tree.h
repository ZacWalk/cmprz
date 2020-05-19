#pragma once
// Match model on a binary search tree of earlier positions, ordered by the
// bytes before each position read backwards. The current position's
// neighbours in that order share its longest context, so one walk down the
// tree both inserts the position and finds the longest match, like the binary
// tree match finder of LZ77 coders. The byte that followed the match is
// predicted, with a confidence learned per match length.
#include <vector>

#include "core.h"

namespace cz {

class MatchTree {
 public:
  MatchTree(const std::vector<u8>& hist, int window_bits, u64 stream_len);

  void byte_update();  // inserts the position after the byte just appended
  float input(u32 c0, int bitpos);
  int state() const { return expected_ < 0 ? 0 : 1 + idx_; }  // mixer context, 0 without a prediction
  static constexpr int kStates = 49;
  void update(int bit) {
    if (expected_ >= 0) slot_update(slots_[idx_], bit, 1023);
  }
  u32 length() const { return len_; }

 private:
  static constexpr u32 kMinLen = 5;    // bytes hashed to choose a tree; shortest match used
  static constexpr u32 kMaxLen = 400;  // longest comparison
  static constexpr int kCut = 32;      // tree nodes visited per position

  const std::vector<u8>& hist_;
  u32 window_ = 0, wmask_ = 0, hmask_ = 0;
  std::vector<u32> head_;          // root of each tree
  std::vector<u32> left_, right_;  // children by position modulo the window
  u32 ptr_ = 0, len_ = 0;          // predicted byte is hist_[ptr_]
  int expected_ = -1, idx_ = 0;
  u32 slots_[48];
};

}  // namespace cz
