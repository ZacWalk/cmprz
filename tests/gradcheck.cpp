// Finite-difference check of DeltaLayer's backward pass through time, with
// separate key, value and query inputs.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../src/nn_layers.h"

using namespace cz;

int main() {
  const int nk = 5, nv = 4, nq = 6, d = 3, T = 4;
  u64 seed = 7;
  DeltaLayer layer;
  layer.init(nk, nv, nq, d, T, seed);
  auto rnd = [&seed] { return float(mix64(seed += 0x9e3779b97f4a7c15ULL) >> 40) / float(1 << 23) - 1.0f; };
  std::vector<float> key(T * nk), value(T * nv), query(T * nq), weight(T * d), s0(d * d);
  for (auto* v : {&key, &value, &query, &weight}) for (float& x : *v) x = rnd();
  for (float& x : s0) x = 0.3f * rnd();
  for (float& x : layer.wb.b) x = 0.5f;

  // Loss: weighted sum of the outputs over the chunk, from a fixed start state.
  auto loss = [&] {
    layer.S = s0;
    double s = 0;
    std::vector<float> out(d);
    for (int t = 0; t < T; ++t) {
      layer.forward(t, &key[std::size_t(t) * nk], &value[std::size_t(t) * nv], &query[std::size_t(t) * nq], out.data());
      for (int i = 0; i < d; ++i) s += double(weight[std::size_t(t) * d + i]) * out[i];
    }
    return s;
  };

  loss();
  std::vector<float> dkey(T * nk, 0.0f), dvalue(T * nv, 0.0f), dquery(T * nq, 0.0f);
  layer.backward(weight.data(), dkey.data(), dvalue.data(), dquery.data());

  double worst = 0;
  auto check = [&](const char* name, float& param, float analytic) {
    const float saved = param, h = 1e-3f;
    param = saved + h;
    const double up = loss();
    param = saved - h;
    const double down = loss();
    param = saved;
    const double numeric = (up - down) / (2 * h);
    const double err = std::fabs(numeric - analytic) / std::max(1e-3, std::fabs(numeric) + std::fabs(analytic));
    if (err > worst) worst = err;
    if (err > 2e-2) std::printf("%s: analytic %.6f numeric %.6f\n", name, analytic, numeric);
  };
  for (Dense* layer_w : {&layer.wk, &layer.wq, &layer.wv, &layer.wb}) {
    const std::vector<float> gw = layer_w->gw, gb = layer_w->gb;
    for (std::size_t i = 0; i < layer_w->w.size(); ++i) check("weight", layer_w->w[i], gw[i]);
    for (std::size_t i = 0; i < layer_w->b.size(); ++i) check("bias", layer_w->b[i], gb[i]);
  }
  for (std::size_t i = 0; i < key.size(); ++i) check("key", key[i], dkey[i]);
  for (std::size_t i = 0; i < value.size(); ++i) check("value", value[i], dvalue[i]);
  for (std::size_t i = 0; i < query.size(); ++i) check("query", query[i], dquery[i]);
  std::printf("delta layer gradient check: worst relative error %.2e\n", worst);
  return worst > 2e-2 ? 1 : 0;
}
