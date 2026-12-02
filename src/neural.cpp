#include "neural.h"

#include <cmath>
#include <cstdio>

namespace cz {
namespace {

constexpr float kBeta1 = 0.9f, kBeta2 = 0.999f;
constexpr int kHashBits = 18;

u64 next_random(u64& s) {
  s += 0x9e3779b97f4a7c15ULL;
  return mix64(s);
}
float uniform(u64& s) { return float(next_random(s) >> 40) / float(1 << 24); }  // [0, 1)
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float clip(float x, float m) { return std::clamp(x, -m, m); }

}  // namespace

NeuralModel::NeuralModel(const NeuralConfig& cfg)
    : cfg_(cfg),
      recurrent_(cfg.kind >= 2),
      hashed_(cfg.kind == 1 || cfg.kind >= 3),
      H_(cfg.hidden),
      L_(cfg.kind >= 2 ? cfg.layers : 1),
      T_(cfg.chunk),
      hash_mask_((1u << kHashBits) - 1) {
  u64 seed = 12345;
  K_ = hashed_ ? std::clamp(cfg.contexts, 1, kMaxContexts) : 0;
  topic_ = std::max(cfg.topic, 0);
  in_dim_ = (recurrent_ ? Db_ : 0) + K_ * D_ + 2 * topic_;
  Dd_ = cfg.kind >= 4 ? cfg.delta : 0;
  F_ = recurrent_ ? H_ * L_ + Dd_ : H_;
  topic_fast_.assign(topic_, 0.0f);
  topic_slow_.assign(topic_, 0.0f);
  if (Dd_) delta_.init(H_, cfg.kind == 5 ? Db_ : H_, H_, Dd_, T_, seed);
  if (recurrent_) {
    byte_emb_.resize(256 * std::size_t(Db_));
    for (float& v : byte_emb_) v = (uniform(seed) * 2 - 1) * 0.5f;
    wz_.resize(L_);
    wh_.resize(L_);
    for (int l = 0; l < L_; ++l) {
      const int in = l == 0 ? in_dim_ : H_;
      wz_[l].init(in, H_, seed);
      wh_[l].init(in, H_, seed);
      // Chrono initialisation: update rates from 1/2 down to 1/100 per byte.
      if (cfg.chrono)
        for (float& b : wz_[l].b) b = -std::log(1.0f + 99.0f * uniform(seed));
    }
    h_.assign(std::size_t(L_) * H_, 0.0f);
    z_.resize(std::size_t(T_) * L_ * H_);
    ht_.resize(z_.size());
    hp_.resize(z_.size());
  } else {
    l1_.init(in_dim_, H_, seed);
    a_.resize(std::size_t(T_) * H_);
  }
  if (hashed_) {
    hash_emb_.assign(K_, std::vector<float>((std::size_t(1) << kHashBits) * D_));
    for (auto& table : hash_emb_)
      for (float& v : table) v = (uniform(seed) * 2 - 1) * 0.2f;
  }
  wout_.assign(256 * std::size_t(F_), 0.0f);
  bout_.assign(256, 0.0f);
  x_.assign(std::size_t(T_) * in_dim_, 0.0f);
  f_.assign(std::size_t(T_) * F_, 0.0f);
  df_.assign(f_.size(), 0.0f);
  rows_.assign(std::size_t(T_) * std::max(K_, 1), 0);
  c1_.assign(T_, 0);
  forward();
}

float NeuralModel::input(u32 c0) {
  node_ = c0;
  const float* __restrict w = &wout_[std::size_t(c0) * F_];
  const float* __restrict f = &f_[std::size_t(t_) * F_];
  float s = bout_[c0];
  for (int i = 0; i < F_; ++i) s += w[i] * f[i];
  logit_ = std::clamp(s, -15.0f, 15.0f);
  p_ = sigmoid(logit_);
  return logit_;
}

void NeuralModel::bit_update(int bit) {
  loss_bits_ -= std::log2(std::max(bit ? p_ : 1.0f - p_, 1e-9f));
  const float err = float(bit) - p_;
  float* __restrict w = &wout_[std::size_t(node_) * F_];
  const float* __restrict f = &f_[std::size_t(t_) * F_];
  float* __restrict df = &df_[std::size_t(t_) * F_];
  const float step = cfg_.lr_out * err;
  for (int i = 0; i < F_; ++i) {
    df[i] -= err * w[i];
    w[i] += step * f[i];
  }
  bout_[node_] += step;
}

void NeuralModel::byte_update(u8 c, const u64* ctx) {
  ++bytes_;
  if (++t_ == T_) {
    backward();
    t_ = 0;
  }
  c1_[t_] = c;
  float* x = &x_[std::size_t(t_) * in_dim_];
  int off = 0;
  if (recurrent_) {
    std::copy_n(&byte_emb_[std::size_t(c) * Db_], Db_, x);
    off = Db_;
  }
  for (int k = 0; k < K_; ++k) {
    const u32 row = u32(mix64(ctx[k] + u64(k) * 0x9e3779b97f4a7c15ULL)) & hash_mask_;
    rows_[std::size_t(t_) * K_ + k] = row;
    std::copy_n(&hash_emb_[k][std::size_t(row) * D_], D_, x + off + k * D_);
  }
  off += K_ * D_;
  if (topic_) {
    // Topic state: fast and slow averages of a fixed pseudo-random vector per word.
    const bool letter = ((c | 32) >= 'a' && (c | 32) <= 'z') || c >= 128;
    if (letter) {
      word_ = hcombine(word_, (c >= 'A' && c <= 'Z') ? c + 32u : c);
    } else if (word_) {
      for (int i = 0; i < topic_; ++i) {
        const float v = float(mix64(word_ + u64(i) * 0x9e3779b97f4a7c15ULL) >> 40) / float(1 << 23) - 1.0f;
        topic_fast_[i] += 0.2f * (v - topic_fast_[i]);
        topic_slow_[i] += 0.03f * (v - topic_slow_[i]);
      }
      word_ = 0;
    }
    std::copy_n(topic_fast_.data(), topic_, x + off);
    std::copy_n(topic_slow_.data(), topic_, x + off + topic_);
  }
  std::fill_n(&df_[std::size_t(t_) * F_], F_, 0.0f);
  forward();
}

void NeuralModel::forward() {
  const float* x = &x_[std::size_t(t_) * in_dim_];
  float* f = &f_[std::size_t(t_) * F_];
  if (recurrent_) {
    const float* in = x;
    for (int l = 0; l < L_; ++l) {
      const std::size_t base = (std::size_t(t_) * L_ + l) * H_;
      float* z = &z_[base];
      float* ht = &ht_[base];
      float* hp = &hp_[base];
      wz_[l].forward(in, z);
      wh_[l].forward(in, ht);
      float* h = &h_[std::size_t(l) * H_];
      float* fl = f + std::size_t(l) * H_;
      for (int i = 0; i < H_; ++i) {
        const float zi = sigmoid(z[i]);
        const float hi = std::tanh(ht[i]);
        z[i] = zi;
        ht[i] = hi;
        hp[i] = h[i];
        h[i] += zi * (hi - h[i]);
        fl[i] = h[i];
      }
      in = fl;
    }
    if (Dd_) {
      const float* top = f + std::size_t(L_ - 1) * H_;
      float* out = f + std::size_t(L_) * H_;
      if (cfg_.kind == 4) {
        delta_.forward(t_, top, top, top, out);
      } else {
        const float* prev_top = &hp_[(std::size_t(t_) * L_ + L_ - 1) * H_];
        delta_.forward(t_, prev_top, x, top, out);  // x starts with the last byte's embedding
      }
    }
  } else {
    float* a = &a_[std::size_t(t_) * H_];
    l1_.forward(x, a);
    for (int i = 0; i < H_; ++i) f[i] = std::max(a[i], 0.0f);
  }
}

void NeuralModel::learn_embeddings(int t, const float* dx) {
  int off = 0;
  if (recurrent_) {
    float* e = &byte_emb_[std::size_t(c1_[t]) * Db_];
    for (int i = 0; i < Db_; ++i) e[i] -= cfg_.lr_emb * clip(dx[i], 1.0f);
    off = Db_;
  }
  for (int k = 0; k < K_; ++k) {
    float* e = &hash_emb_[k][std::size_t(rows_[std::size_t(t) * K_ + k]) * D_];
    const float* g = dx + off + k * D_;
    for (int i = 0; i < D_; ++i) e[i] -= cfg_.lr_emb * clip(g[i], 1.0f);
  }
}

void NeuralModel::backward() {
  std::vector<float> dx(std::max(in_dim_, H_));
  if (recurrent_) {
    if (Dd_) {  // the memory reads the top layer, so its gradient joins that layer's first
      std::vector<float> dout(std::size_t(T_) * Dd_), dq(std::size_t(T_) * H_, 0.0f), dk(dq.size(), 0.0f);
      for (int t = 0; t < T_; ++t)
        std::copy_n(&df_[std::size_t(t) * F_ + std::size_t(L_) * H_], Dd_, &dout[std::size_t(t) * Dd_]);
      if (cfg_.kind == 4) delta_.backward(dout.data(), dq.data(), dq.data(), dq.data());
      else delta_.backward(dout.data(), dk.data(), nullptr, dq.data());
      for (int t = 0; t < T_; ++t) {
        float* dtop = &df_[std::size_t(t) * F_ + std::size_t(L_ - 1) * H_];
        for (int i = 0; i < H_; ++i) dtop[i] += dq[std::size_t(t) * H_ + i];
        if (t > 0) {  // kind 5 keys are the previous step's state; truncated at the chunk start
          float* dprev = &df_[std::size_t(t - 1) * F_ + std::size_t(L_ - 1) * H_];
          for (int i = 0; i < H_; ++i) dprev[i] += dk[std::size_t(t) * H_ + i];
        }
      }
    }
    std::vector<float> carry(std::size_t(L_) * H_, 0.0f), down(H_, 0.0f), dz(H_), dht(H_);
    for (int t = T_ - 1; t >= 0; --t) {
      for (int l = L_ - 1; l >= 0; --l) {
        const std::size_t base = (std::size_t(t) * L_ + l) * H_;
        const float* z = &z_[base];
        const float* ht = &ht_[base];
        const float* hp = &hp_[base];
        const float* dfl = &df_[std::size_t(t) * F_ + std::size_t(l) * H_];
        float* cr = &carry[std::size_t(l) * H_];
        const bool from_above = l < L_ - 1;
        for (int i = 0; i < H_; ++i) {
          const float dh = clip(dfl[i] + cr[i] + (from_above ? down[i] : 0.0f), 5.0f);
          dz[i] = dh * (ht[i] - hp[i]) * z[i] * (1 - z[i]);
          dht[i] = dh * z[i] * (1 - ht[i] * ht[i]);
          cr[i] = dh * (1 - z[i]);
        }
        const float* in = l == 0 ? &x_[std::size_t(t) * in_dim_] : &f_[std::size_t(t) * F_ + std::size_t(l - 1) * H_];
        wz_[l].accumulate(dz.data(), in);
        wh_[l].accumulate(dht.data(), in);
        const int n_in = l == 0 ? in_dim_ : H_;
        std::fill(dx.begin(), dx.begin() + n_in, 0.0f);
        wz_[l].backward_input(dz.data(), dx.data());
        wh_[l].backward_input(dht.data(), dx.data());
        if (l > 0) std::copy_n(dx.data(), H_, down.data());
        else learn_embeddings(t, dx.data());
      }
    }
  } else {
    std::vector<float> dh(H_);
    for (int t = 0; t < T_; ++t) {
      const float* a = &a_[std::size_t(t) * H_];
      const float* dfl = &df_[std::size_t(t) * F_];
      for (int i = 0; i < H_; ++i) dh[i] = a[i] > 0 ? dfl[i] : 0.0f;
      l1_.accumulate(dh.data(), &x_[std::size_t(t) * in_dim_]);
      std::fill(dx.begin(), dx.begin() + in_dim_, 0.0f);
      l1_.backward_input(dh.data(), dx.data());
      learn_embeddings(t, dx.data());
    }
  }
  ++updates_;
  const float c1 = 1.0f - std::pow(kBeta1, float(updates_));
  const float c2 = 1.0f - std::pow(kBeta2, float(updates_));
  if (recurrent_) {
    for (int l = 0; l < L_; ++l) {
      wz_[l].adam(cfg_.lr, c1, c2);
      wh_[l].adam(cfg_.lr, c1, c2);
    }
    if (Dd_) delta_.adam(cfg_.lr, c1, c2);
  } else {
    l1_.adam(cfg_.lr, c1, c2);
  }
}

std::string NeuralModel::diagnostics() const {
  static const char* kNames[] = {"off", "mlp", "mingru", "mingru+hash", "mingru+hash+delta", "mingru+hash+induction"};
  char buf[160];
  std::snprintf(buf, sizeof(buf), "%s h%d x%d k%d t%d, alone %.4f bits/byte", kNames[cfg_.kind], H_, L_, K_, topic_,
                bytes_ ? loss_bits_ / double(bytes_) : 0.0);
  return buf;
}

}  // namespace cz
