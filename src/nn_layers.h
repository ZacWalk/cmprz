#pragma once
// Trainable layers for the online neural predictors.
#include <vector>

#include "core.h"

namespace cz {

// y = W x + b, with gradient accumulation and Adam.
struct Dense {
  int n_in = 0, n_out = 0;
  std::vector<float> w, b, gw, gb, mw, vw, mb, vb;
  void init(int in, int out, u64& seed);
  void forward(const float* x, float* y) const;
  void accumulate(const float* dy, const float* x);    // gw += dy x^T, gb += dy
  void backward_input(const float* dy, float* dx) const;  // dx += W^T dy
  void adam(float lr, float c1, float c2);             // c1, c2: Adam bias corrections
};

// Delta-rule associative memory (the core of DeltaNet and Kimi Linear):
//   S_t = S_{t-1} + b_t (v_t - S_{t-1} k_t) k_t^T,   o_t = S_t q_t
// k and q are L2-normalised projections of the key and query inputs, v a
// projection of the value input and b a sigmoid gate on the key input. The
// state S maps keys to values; each write corrects the value currently stored
// for the key instead of piling up associations.
struct DeltaLayer {
  int nk = 0, nv = 0, nq = 0, d = 0, T = 0;
  Dense wk, wq, wv, wb;
  std::vector<float> S;  // d x d, S[i * d + j] maps key component j to value component i
  // Per-step storage for truncated backpropagation through time.
  std::vector<float> uk_, uv_, uq_, k_, q_, v_, r_, kn_, qn_, beta_, sprev_;

  void init(int key_in, int value_in, int query_in, int dim, int chunk, u64& seed);
  // Step t of the chunk: writes (key -> value), then reads with the query into `out` (d).
  void forward(int t, const float* key, const float* value, const float* query, float* out);
  // Backpropagates `dout` (T x d) through the chunk; adds input gradients to
  // dkey (T x nk), dvalue (T x nv) and dquery (T x nq) where not null, and
  // accumulates weight gradients. The state gradient is truncated at the chunk start.
  void backward(const float* dout, float* dkey, float* dvalue, float* dquery);
  void adam(float lr, float c1, float c2);
};

}  // namespace cz
