#include "nn_layers.h"

#include <cmath>

namespace cz {
namespace {

constexpr float kBeta1 = 0.9f, kBeta2 = 0.999f, kEps = 1e-8f;

u64 next_random(u64& s) {
  s += 0x9e3779b97f4a7c15ULL;
  return mix64(s);
}
float uniform(u64& s) { return float(next_random(s) >> 40) / float(1 << 24); }  // [0, 1)

}  // namespace

void Dense::init(int in, int out, u64& seed) {
  n_in = in;
  n_out = out;
  const std::size_t n = std::size_t(in) * out;
  w.resize(n);
  const float limit = std::sqrt(6.0f / float(in + out));
  for (float& v : w) v = (uniform(seed) * 2 - 1) * limit;
  b.assign(out, 0.0f);
  gw.assign(n, 0.0f);
  mw.assign(n, 0.0f);
  vw.assign(n, 0.0f);
  gb.assign(out, 0.0f);
  mb.assign(out, 0.0f);
  vb.assign(out, 0.0f);
}

void Dense::forward(const float* __restrict x, float* __restrict y) const {
  for (int o = 0; o < n_out; ++o) {
    const float* __restrict row = &w[std::size_t(o) * n_in];
    float s = 0.0f;
    for (int i = 0; i < n_in; ++i) s += row[i] * x[i];
    y[o] = s + b[o];
  }
}

void Dense::accumulate(const float* __restrict dy, const float* __restrict x) {
  for (int o = 0; o < n_out; ++o) {
    const float d = dy[o];
    float* __restrict row = &gw[std::size_t(o) * n_in];
    for (int i = 0; i < n_in; ++i) row[i] += d * x[i];
    gb[o] += d;
  }
}

void Dense::backward_input(const float* __restrict dy, float* __restrict dx) const {
  for (int o = 0; o < n_out; ++o) {
    const float d = dy[o];
    const float* __restrict row = &w[std::size_t(o) * n_in];
    for (int i = 0; i < n_in; ++i) dx[i] += d * row[i];
  }
}

void Dense::adam(float lr, float c1, float c2) {
  const float step = lr * std::sqrt(c2) / c1;
  auto apply = [step](float* __restrict p, float* __restrict g, float* __restrict m, float* __restrict v,
                      std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
      const float gi = g[i];
      m[i] = kBeta1 * m[i] + (1 - kBeta1) * gi;
      v[i] = kBeta2 * v[i] + (1 - kBeta2) * gi * gi;
      p[i] -= step * m[i] / (std::sqrt(v[i]) + kEps);
      g[i] = 0.0f;
    }
  };
  apply(w.data(), gw.data(), mw.data(), vw.data(), w.size());
  apply(b.data(), gb.data(), mb.data(), vb.data(), b.size());
}

void DeltaLayer::init(int key_in, int value_in, int query_in, int dim, int chunk, u64& seed) {
  nk = key_in;
  nv = value_in;
  nq = query_in;
  d = dim;
  T = chunk;
  wk.init(nk, d, seed);
  wq.init(nq, d, seed);
  wv.init(nv, d, seed);
  wb.init(nk, 1, seed);
  S.assign(std::size_t(d) * d, 0.0f);
  uk_.assign(std::size_t(T) * nk, 0.0f);
  uv_.assign(std::size_t(T) * nv, 0.0f);
  uq_.assign(std::size_t(T) * nq, 0.0f);
  k_.assign(std::size_t(T) * d, 0.0f);
  q_.assign(k_.size(), 0.0f);
  v_.assign(k_.size(), 0.0f);
  r_.assign(k_.size(), 0.0f);
  kn_.assign(T, 1.0f);
  qn_.assign(T, 1.0f);
  beta_.assign(T, 0.0f);
  sprev_.assign(std::size_t(T) * d * d, 0.0f);
}

void DeltaLayer::forward(int t, const float* key, const float* value, const float* query, float* out) {
  float* uk = &uk_[std::size_t(t) * nk];
  float* uv = &uv_[std::size_t(t) * nv];
  float* uq = &uq_[std::size_t(t) * nq];
  std::copy_n(key, nk, uk);
  std::copy_n(value, nv, uv);
  std::copy_n(query, nq, uq);
  float* k = &k_[std::size_t(t) * d];
  float* q = &q_[std::size_t(t) * d];
  float* v = &v_[std::size_t(t) * d];
  float* r = &r_[std::size_t(t) * d];
  wk.forward(uk, k);
  wq.forward(uq, q);
  wv.forward(uv, v);
  float a = 0.0f;
  wb.forward(uk, &a);
  const float beta = 1.0f / (1.0f + std::exp(-a));
  beta_[t] = beta;
  auto normalise = [this](float* x) {
    float s = 0.0f;
    for (int i = 0; i < d; ++i) s += x[i] * x[i];
    const float norm = std::sqrt(s) + 1e-6f;
    for (int i = 0; i < d; ++i) x[i] /= norm;
    return norm;
  };
  kn_[t] = normalise(k);
  qn_[t] = normalise(q);
  std::copy(S.begin(), S.end(), sprev_.begin() + std::ptrdiff_t(std::size_t(t) * d * d));
  for (int i = 0; i < d; ++i) {
    const float* row = &S[std::size_t(i) * d];
    float s = 0.0f;
    for (int j = 0; j < d; ++j) s += row[j] * k[j];
    r[i] = s;
  }
  for (int i = 0; i < d; ++i) {
    float* row = &S[std::size_t(i) * d];
    const float e = beta * (v[i] - r[i]);
    for (int j = 0; j < d; ++j) row[j] += e * k[j];
  }
  for (int i = 0; i < d; ++i) {
    const float* row = &S[std::size_t(i) * d];
    float s = 0.0f;
    for (int j = 0; j < d; ++j) s += row[j] * q[j];
    out[i] = s;
  }
}

void DeltaLayer::backward(const float* dout, float* dkey, float* dvalue, float* dquery) {
  const std::size_t dd = std::size_t(d) * d;
  std::vector<float> dS(dd, 0.0f), St(dd), g(d), dk(d), dq(d), dv(d), dkt(d), dqt(d), du(std::max({nk, nv, nq}));
  for (int t = T - 1; t >= 0; --t) {
    const float* Sp = &sprev_[std::size_t(t) * dd];
    const float* k = &k_[std::size_t(t) * d];
    const float* q = &q_[std::size_t(t) * d];
    const float* v = &v_[std::size_t(t) * d];
    const float* r = &r_[std::size_t(t) * d];
    const float* uk = &uk_[std::size_t(t) * nk];
    const float* uv = &uv_[std::size_t(t) * nv];
    const float* uq = &uq_[std::size_t(t) * nq];
    const float* dout_t = dout + std::size_t(t) * d;
    const float beta = beta_[t];
    for (int i = 0; i < d; ++i) {
      const float e = beta * (v[i] - r[i]);
      for (int j = 0; j < d; ++j) St[std::size_t(i) * d + j] = Sp[std::size_t(i) * d + j] + e * k[j];
    }
    // o = S_t q
    std::fill(dq.begin(), dq.end(), 0.0f);
    for (int i = 0; i < d; ++i) {
      const float doi = dout_t[i];
      float* dSrow = &dS[std::size_t(i) * d];
      const float* Strow = &St[std::size_t(i) * d];
      for (int j = 0; j < d; ++j) {
        dSrow[j] += doi * q[j];
        dq[j] += Strow[j] * doi;
      }
    }
    // S_t = S_{t-1} + beta (v - S_{t-1} k) k^T
    float dbeta = 0.0f;
    std::fill(dk.begin(), dk.end(), 0.0f);
    for (int i = 0; i < d; ++i) {
      const float* dSrow = &dS[std::size_t(i) * d];
      float s = 0.0f;
      for (int j = 0; j < d; ++j) s += dSrow[j] * k[j];
      g[i] = s;
      dv[i] = beta * s;
      const float e = v[i] - r[i];
      dbeta += s * e;
      for (int j = 0; j < d; ++j) dk[j] += beta * dSrow[j] * e;
    }
    for (int i = 0; i < d; ++i) {
      const float* Sprow = &Sp[std::size_t(i) * d];
      for (int j = 0; j < d; ++j) dk[j] -= beta * Sprow[j] * g[i];
    }
    for (int i = 0; i < d; ++i) {
      float* dSrow = &dS[std::size_t(i) * d];
      for (int j = 0; j < d; ++j) dSrow[j] -= beta * g[i] * k[j];
    }
    // Back through the normalisations and the projections.
    float kdk = 0.0f, qdq = 0.0f;
    for (int j = 0; j < d; ++j) {
      kdk += k[j] * dk[j];
      qdq += q[j] * dq[j];
    }
    for (int j = 0; j < d; ++j) {
      dkt[j] = (dk[j] - k[j] * kdk) / kn_[t];
      dqt[j] = (dq[j] - q[j] * qdq) / qn_[t];
    }
    float da = dbeta * beta * (1.0f - beta);
    wk.accumulate(dkt.data(), uk);
    wq.accumulate(dqt.data(), uq);
    wv.accumulate(dv.data(), uv);
    wb.accumulate(&da, uk);
    if (dkey) {
      std::fill(du.begin(), du.begin() + nk, 0.0f);
      wk.backward_input(dkt.data(), du.data());
      wb.backward_input(&da, du.data());
      for (int i = 0; i < nk; ++i) dkey[std::size_t(t) * nk + i] += du[i];
    }
    if (dvalue) {
      std::fill(du.begin(), du.begin() + nv, 0.0f);
      wv.backward_input(dv.data(), du.data());
      for (int i = 0; i < nv; ++i) dvalue[std::size_t(t) * nv + i] += du[i];
    }
    if (dquery) {
      std::fill(du.begin(), du.begin() + nq, 0.0f);
      wq.backward_input(dqt.data(), du.data());
      for (int i = 0; i < nq; ++i) dquery[std::size_t(t) * nq + i] += du[i];
    }
  }
}

void DeltaLayer::adam(float lr, float c1, float c2) {
  wk.adam(lr, c1, c2);
  wq.adam(lr, c1, c2);
  wv.adam(lr, c1, c2);
  wb.adam(lr, c1, c2);
}

}  // namespace cz
