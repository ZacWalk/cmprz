#pragma once
// Building blocks for bitwise context-mixing compression.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cz {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// Probabilities are P(bit == 1); logits are natural-log odds ln(p / (1 - p)).
struct LogisticTables {
  float stretch[4096];  // logit of the 12-bit probability bin centres
  float squash[4097];   // probability for logits -16 .. 16 in steps of 1/128
  LogisticTables() {
    for (int i = 0; i < 4096; ++i) {
      const double p = (i + 0.5) / 4096.0;
      stretch[i] = float(std::log(p / (1.0 - p)));
    }
    for (int i = 0; i <= 4096; ++i) squash[i] = float(1.0 / (1.0 + std::exp(16.0 - i / 128.0)));
  }
};
inline const LogisticTables kLogistic;

inline float stretch16(u32 p16) { return kLogistic.stretch[p16 >> 4]; }
inline float squash(float x) {
  x = std::clamp(x, -15.99f, 15.99f);
  const float f = (x + 16.0f) * 128.0f;
  const int i = int(f);
  return kLogistic.squash[i] + (kLogistic.squash[i + 1] - kLogistic.squash[i]) * (f - float(i));
}

// Adaptive probability packed in 32 bits: 20-bit probability, 8-bit hit count
// and the last 4 bits seen. The probability adapts at 1/(n + 1.5), so young
// contexts learn fast and old ones settle.
struct RateTable {
  int dt[1024];
  RateTable() {
    for (int i = 0; i < 1024; ++i) dt[i] = int(65536.0 / (i + 1.5));
  }
};
inline const RateTable kRate;
constexpr u32 kSlotInit = 0x80000000u;
inline u32 slot_p16(u32 s) { return s >> 16; }
inline u32 slot_count(u32 s) { return (s >> 4) & 255u; }
inline void slot_update(u32& s, int bit, int limit) {
  int n = int(slot_count(s));
  int p = int(s >> 12);
  const int target = bit ? (1 << 20) - 1 : 0;
  p += int((std::int64_t(target - p) * kRate.dt[n]) >> 16);
  if (n < std::min(limit, 255)) ++n;
  s = (u32(p) << 12) | (u32(n) << 4) | (((s << 1) | u32(bit)) & 15u);
}

// Maps a small state (for example quantised counts) to an adaptive probability.
class StateMap {
 public:
  explicit StateMap(int contexts = 256) : t_(std::size_t(contexts), 1u << 31) {}
  float p(u32 ctx) {
    idx_ = ctx;
    return stretch16(t_[ctx] >> 16);
  }
  void update(int bit) {
    u32& s = t_[idx_];
    const u32 n = s & 1023u;
    const int p = int(s >> 10);
    const int target = bit ? (1 << 22) - 1 : 0;
    const int q = p + int((std::int64_t(target - p) * kRate.dt[n]) >> 16);
    s = (u32(q) << 10) | std::min(n + 1, 1023u);
  }

 private:
  std::vector<u32> t_;
  u32 idx_ = 0;
};

// Gated logistic mixer: each selector picks a weight vector by context, and a
// final layer mixes the selector outputs.
class Mixer {
 public:
  void init(int inputs, const std::vector<int>& selector_sizes, int final_sizes, float lr, float lr2) {
    n_ = inputs;
    k_ = int(selector_sizes.size());
    w_.resize(k_);
    for (int k = 0; k < k_; ++k) w_[k].assign(std::size_t(selector_sizes[k]) * n_, 0.2f);
    w2_.assign(std::size_t(final_sizes) * (k_ + 1), 1.0f / float(k_));
    for (int f = 0; f < final_sizes; ++f) w2_[std::size_t(f) * (k_ + 1) + k_] = 0.0f;
    x_.assign(n_, 0.0f);
    sel_.assign(k_, 0);
    st_.assign(k_, 0.0f);
    pr_.assign(k_, 0.5f);
    lr_ = lr;
    lr2_ = lr2;
  }
  float* inputs() { return x_.data(); }
  int size() const { return n_; }
  void select(int k, int ctx) { sel_[k] = ctx; }
  void select_final(int ctx) { fsel_ = ctx; }
  // An extra logit from outside the mixer, mixed by the final layer.
  void set_extra(float st) { extra_ = st; }
  float mix() {
    for (int k = 0; k < k_; ++k) {
      const float* w = &w_[k][std::size_t(sel_[k]) * n_];
      float dot = 0.0f;
      for (int i = 0; i < n_; ++i) dot += w[i] * x_[i];
      st_[k] = std::clamp(dot, -15.0f, 15.0f);
      pr_[k] = squash(st_[k]);
    }
    const float* w2 = &w2_[std::size_t(fsel_) * (k_ + 1)];
    float dot = w2[k_] * extra_;
    for (int k = 0; k < k_; ++k) dot += w2[k] * st_[k];
    st_final_ = std::clamp(dot, -15.0f, 15.0f);
    p_final_ = squash(st_final_);
    return st_final_;
  }
  float p() const { return p_final_; }
  void update(int bit) {
    const float y = float(bit);
    for (int k = 0; k < k_; ++k) {
      const float err = (y - pr_[k]) * lr_;
      float* w = &w_[k][std::size_t(sel_[k]) * n_];
      for (int i = 0; i < n_; ++i) w[i] += err * x_[i];
    }
    const float err2 = (y - p_final_) * lr2_;
    float* w2 = &w2_[std::size_t(fsel_) * (k_ + 1)];
    for (int k = 0; k < k_; ++k) w2[k] += err2 * st_[k];
    w2[k_] += err2 * extra_;
  }

 private:
  int n_ = 0, k_ = 0, fsel_ = 0;
  std::vector<std::vector<float>> w_;
  std::vector<float> w2_, x_, st_, pr_;
  std::vector<int> sel_;
  float lr_ = 0.0f, lr2_ = 0.0f, st_final_ = 0.0f, p_final_ = 0.5f, extra_ = 0.0f;
};

// Adaptive probability map (secondary estimation): refines a probability given
// a context by interpolating between 33 buckets over the logit range -8 .. 8.
class APM {
 public:
  APM(int contexts, float rate) : t_(std::size_t(contexts) * 33), rate_(rate) {
    for (int c = 0; c < contexts; ++c)
      for (int j = 0; j < 33; ++j) t_[std::size_t(c) * 33 + j] = squash((j - 16) * 0.5f);
  }
  float p(float st, int ctx) {
    const float f = (std::clamp(st, -7.999f, 7.999f) + 8.0f) * 2.0f;
    const int j = int(f);
    w_ = f - float(j);
    idx_ = std::size_t(ctx) * 33 + j;
    return t_[idx_] * (1.0f - w_) + t_[idx_ + 1] * w_;
  }
  void update(int bit) {
    const float y = float(bit);
    t_[idx_] += (y - t_[idx_]) * rate_ * (1.0f - w_);
    t_[idx_ + 1] += (y - t_[idx_ + 1]) * rate_ * w_;
  }

 private:
  std::vector<float> t_;
  float rate_, w_ = 0.0f;
  std::size_t idx_ = 0;
};

// Carry-less binary arithmetic coder with 16-bit probabilities.
class Encoder {
 public:
  explicit Encoder(std::vector<u8>& out) : out_(out) {}
  void encode(int bit, u32 p16) {
    const u32 xmid = x1_ + u32((u64(x2_ - x1_) * p16) >> 16);
    if (bit) x2_ = xmid; else x1_ = xmid + 1;
    while (((x1_ ^ x2_) & 0xff000000u) == 0) {
      out_.push_back(u8(x2_ >> 24));
      x1_ <<= 8;
      x2_ = (x2_ << 8) | 255u;
    }
  }
  void flush() { out_.push_back(u8(x1_ >> 24)); }

 private:
  std::vector<u8>& out_;
  u32 x1_ = 0, x2_ = 0xffffffffu;
};

class Decoder {
 public:
  Decoder(const u8* p, const u8* end) : p_(p), end_(end) {
    for (int i = 0; i < 4; ++i) x_ = (x_ << 8) | next();
  }
  int decode(u32 p16) {
    const u32 xmid = x1_ + u32((u64(x2_ - x1_) * p16) >> 16);
    const int bit = x_ <= xmid;
    if (bit) x2_ = xmid; else x1_ = xmid + 1;
    while (((x1_ ^ x2_) & 0xff000000u) == 0) {
      x1_ <<= 8;
      x2_ = (x2_ << 8) | 255u;
      x_ = (x_ << 8) | next();
    }
    return bit;
  }

 private:
  u32 next() { return p_ < end_ ? *p_++ : 255u; }
  const u8* p_;
  const u8* end_;
  u32 x1_ = 0, x2_ = 0xffffffffu, x_ = 0;
};

}  // namespace cz
