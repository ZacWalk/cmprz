#include "match_tree.h"

#include <iterator>

namespace cz {

MatchTree::MatchTree(const std::vector<u8>& hist, int window_bits, u64 stream_len) : hist_(hist) {
  int bits = window_bits;
  while (bits > 12 && (u64(1) << (bits - 1)) > stream_len) --bits;
  window_ = 1u << bits;
  wmask_ = window_ - 1;
  const int hbits = std::min(bits, 22);
  hmask_ = (1u << hbits) - 1;
  head_.assign(std::size_t(1) << hbits, 0);
  left_.assign(window_, 0);
  right_.assign(window_, 0);
  std::fill(std::begin(slots_), std::end(slots_), kSlotInit);
}

void MatchTree::byte_update() {
  const u32 n = u32(hist_.size());  // the new position; its context is hist_[0, n)
  if (len_ > 0 && hist_[ptr_] == hist_[n - 1]) {
    ++ptr_;
    if (len_ < kMaxLen) ++len_;
  } else {
    len_ = 0;
  }
  if (n < kMinLen) return;
  u32 h = 0;
  for (u32 k = 1; k <= kMinLen; ++k) h = (h + hist_[n - k] + 1) * 0x2f0f3c55u;
  h = (h ^ (h >> 15)) & hmask_;
  u32 cur = head_[h];
  head_[h] = n;
  // Walk down from the root, attaching smaller positions on the new node's
  // left and larger ones on its right.
  u32* pl = &left_[n & wmask_];
  u32* pr = &right_[n & wmask_];
  u32 len_l = 0, len_r = 0, best_len = 0, best = 0;
  for (int steps = 0;; ++steps) {
    if (cur == 0 || n - cur >= window_ || steps == kCut) {
      *pl = *pr = 0;
      break;
    }
    u32 len = std::min(len_l, len_r);
    while (len < kMaxLen && len < cur && hist_[cur - 1 - len] == hist_[n - 1 - len]) ++len;
    if (len > best_len) {
      best_len = len;
      best = cur;
    }
    if (len == kMaxLen) {  // same context as far as we look: the new position replaces it
      *pl = left_[cur & wmask_];
      *pr = right_[cur & wmask_];
      break;
    }
    if (len == cur || hist_[cur - 1 - len] < hist_[n - 1 - len]) {
      *pl = cur;
      pl = &right_[cur & wmask_];
      cur = *pl;
      len_l = len;
    } else {
      *pr = cur;
      pr = &left_[cur & wmask_];
      cur = *pr;
      len_r = len;
    }
  }
  if (best_len >= kMinLen && best_len > len_) {
    len_ = best_len;
    ptr_ = best;
  }
}

float MatchTree::input(u32 c0, int bitpos) {
  expected_ = -1;
  if (len_ == 0) return 0.0f;
  const u32 pb = hist_[ptr_];
  if (((pb | 256u) >> (8 - bitpos)) != c0) return 0.0f;
  expected_ = int((pb >> (7 - bitpos)) & 1u);
  int bucket = int(len_);
  if (len_ >= 16) {
    int lg = 0;
    for (u32 v = len_; v > 1; v >>= 1) ++lg;
    bucket = 16 + std::min(7, lg - 4);
  }
  idx_ = bucket * 2 + expected_;
  return stretch16(slot_p16(slots_[idx_]));
}

}  // namespace cz
