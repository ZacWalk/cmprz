#pragma once
// Secondary predictors that propose an expected next byte: the classic match
// model (longest earlier repeat) and the field-reference model (earlier value
// of the same structural field, chosen by the parser).
#include <string>
#include <vector>

#include "core.h"
#include "wiki_parser.h"

namespace cz {

// Predicts the byte that followed the most recent occurrence of the last
// `min_len` bytes, with confidence learned per match length.
class MatchModel {
 public:
  MatchModel(const std::vector<u8>& hist, int min_len, int table_bits)
      : hist_(hist), min_len_(min_len), mask_((1u << table_bits) - 1), table_(std::size_t(1) << table_bits, 0) {
    std::fill(std::begin(slots_), std::end(slots_), kSlotInit);
  }

  void byte_update() {
    const u32 n = u32(hist_.size());
    if (len_ > 0 && hist_[ptr_] == hist_[n - 1]) {
      ++len_;
      ++ptr_;
    } else {
      len_ = 0;
    }
    if (n < u32(min_len_)) return;
    u64 h = 0;
    for (u32 i = n - min_len_; i < n; ++i) h = (h + hist_[i] + 1) * 0x2f0f3c55u;
    u32& entry = table_[mix64(h) & mask_];
    if (len_ == 0 && entry > 0) {
      u32 l = 0;
      while (l < 400 && l < entry && hist_[entry - 1 - l] == hist_[n - 1 - l]) ++l;
      if (l >= u32(min_len_)) {
        len_ = l;
        ptr_ = entry;
      }
    }
    entry = n;
  }

  float input(u32 c0, int bitpos) {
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
  // Mixer context: 0 when there is no usable prediction for this bit.
  int state() const { return expected_ < 0 ? 0 : 1 + idx_; }
  static constexpr int kStates = 49;
  void update(int bit) {
    if (expected_ >= 0) slot_update(slots_[idx_], bit, 1023);
  }

 private:
  const std::vector<u8>& hist_;
  int min_len_;
  u32 mask_;
  std::vector<u32> table_;
  u32 ptr_ = 0, len_ = 0;
  int expected_ = -1, idx_ = 0;
  u32 slots_[48];
};

// Field-reference model. The parser announces structural fields (XML metadata,
// interlanguage link targets, template parameter values); the model predicts
// each byte from the previous value of the same field, or from the article
// title for interlanguage links, until the first mismatch.
class RefModel {
 public:
  RefModel() : tpl_(std::size_t(1) << 16) {
    for (auto& a : slots_)
      for (auto& b : a)
        for (auto& s : b) s = kSlotInit;
  }

  // Called after each byte with the parser state for the next byte.
  void byte_update(u8 c, RefKind kind, u32 id, u64 key) {
    if (kind_ != kRefNone) {
      if (kind == kind_ && id == id_) {
        const std::size_t k = cur_.size();
        ok_ = ok_ && int(k) < ref_len_ && u8(ref_[k]) == c;
        if (k < 255) cur_.push_back(char(c));
        return;
      }
      if (cur_.size() < 256) cur_.push_back(char(c));  // keep the terminator so it can be predicted
      finish();
      kind_ = kRefNone;
    }
    if (kind != kRefNone && id != id_) start(kind, id, key);
  }

  float input(u32 c0, int bitpos) {
    expected_ = -1;
    if (kind_ == kRefNone || !ok_) return 0.0f;
    const int k = int(cur_.size());
    if (k >= ref_len_) return 0.0f;
    const u32 pb = u8(ref_[k]);
    if (((pb | 256u) >> (8 - bitpos)) != c0) return 0.0f;
    expected_ = int((pb >> (7 - bitpos)) & 1u);
    slot_ = &slots_[kind_][std::min(k, 15)][expected_];
    return stretch16(slot_p16(*slot_));
  }
  int state() const { return expected_ < 0 ? 0 : 1 + kind_ * 2 + expected_; }
  static constexpr int kStates = 1 + kNumRefKinds * 2;
  void update(int bit) {
    if (expected_ >= 0) slot_update(*slot_, bit, 255);
  }

 private:
  struct TplEntry {
    u32 check = 0;
    u8 len = 0;
    char v[59] = {};
  };

  void start(RefKind kind, u32 id, u64 key) {
    kind_ = kind;
    id_ = id;
    key_ = key;
    cur_.clear();
    ok_ = true;
    ref_ = nullptr;
    ref_len_ = 0;
    if (kind == kRefInterlang) {
      ref_ = title_.data();
      ref_len_ = int(title_.size());
    } else if (kind == kRefTemplateValue) {
      const TplEntry& e = tpl_[key & 0xffff];
      if (e.check == u32(key >> 32)) {
        ref_ = e.v;
        ref_len_ = e.len;
      }
    } else {
      ref_ = last_[kind].data();
      ref_len_ = int(last_[kind].size());
    }
  }

  void finish() {
    if (kind_ == kRefTemplateValue) {
      TplEntry& e = tpl_[key_ & 0xffff];
      e.check = u32(key_ >> 32);
      e.len = u8(std::min<std::size_t>(cur_.size(), sizeof(e.v)));
      std::memcpy(e.v, cur_.data(), e.len);
    } else if (kind_ != kRefInterlang) {
      last_[kind_] = cur_;
      if (kind_ == kRefTitle) {  // interlanguage targets end with "]"
        title_ = cur_;
        if (!title_.empty()) title_.back() = ']';
      }
    }
  }

  std::string last_[kNumRefKinds];
  std::string title_;
  std::vector<TplEntry> tpl_;
  RefKind kind_ = kRefNone;
  u32 id_ = 0;
  u64 key_ = 0;
  std::string cur_;
  const char* ref_ = nullptr;
  int ref_len_ = 0;
  bool ok_ = false;
  int expected_ = -1;
  u32* slot_ = nullptr;
  u32 slots_[kNumRefKinds][16][2];
};

}  // namespace cz
