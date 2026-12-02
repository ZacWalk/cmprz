#pragma once
// Byte-level neural predictors trained online during (de)compression, as
// cheap alternatives to a transformer. A network turns the context into a
// feature vector once per byte; a binary tree of 255 logistic units (one per
// partial byte) turns the features into the probability of each bit, which
// feeds the context mixer.
//   kind 1: MLP over hashed n-gram embeddings (a neural n-gram model)
//   kind 2: minGRU - gated linear recurrence whose gates depend only on the
//           input, trained by truncated backpropagation through time
//   kind 3: minGRU whose input also carries the hashed n-gram embeddings
//   kind 4: kind 3 plus a delta-rule associative memory (DeltaNet-style
//           linear attention) reading the top recurrent layer
//   kind 5: kind 3 plus an induction-style delta memory: it writes (state
//           before the last byte -> that byte) and reads with the current
//           state, so it recalls what followed similar contexts before
#include <string>
#include <vector>

#include "core.h"
#include "nn_layers.h"

namespace cz {

struct NeuralConfig {
  int kind = 0;          // 0 off, see above
  int hidden = 128;      // units per layer
  int layers = 2;        // recurrent layers (kinds 2 to 4)
  int chunk = 16;        // bytes per update of the hidden layers (truncated BPTT window)
  int contexts = 12;     // hashed contexts used (kinds 1, 3, 4), up to NeuralModel::kMaxContexts
  int topic = 0;         // dims of each of two topic averages (fast, slow) of recent words; 0 off
  bool chrono = false;   // spread update-gate biases so some units keep long memories
  int delta = 32;        // key/value size of the delta-rule memory (kinds 4 and 5)
  float lr = 0.001f;     // Adam step for hidden layers
  float lr_emb = 0.1f;   // SGD step for embeddings
  float lr_out = 0.003f; // SGD step for the bit outputs, applied every bit
};

class NeuralModel {
 public:
  static constexpr int kMaxContexts = 12;
  explicit NeuralModel(const NeuralConfig& cfg);
  // After a byte: closes its training step, then computes features for the
  // next byte. `ctx` holds kMaxContexts hashes of the context of the next byte.
  void byte_update(u8 c, const u64* ctx);
  // Logit of P(next bit = 1) for the partial byte c0 (leading 1 bit).
  float input(u32 c0);
  void bit_update(int bit);
  const float* features() const { return &f_[std::size_t(t_) * F_]; }
  int feature_dim() const { return F_; }
  std::string diagnostics() const;

 private:
  void forward();
  void backward();
  void learn_embeddings(int t, const float* dx);

  NeuralConfig cfg_;
  bool recurrent_, hashed_;
  int H_, L_, T_, D_ = 16, Db_ = 16, K_, topic_, in_dim_, F_;
  std::vector<float> byte_emb_;
  std::vector<std::vector<float>> hash_emb_;
  u32 hash_mask_;
  std::vector<float> topic_fast_, topic_slow_;  // averages of pseudo-random word vectors
  u64 word_ = 0;
  Dense l1_;
  std::vector<Dense> wz_, wh_;
  std::vector<float> h_;            // recurrent state, L x H
  DeltaLayer delta_;                // kind 4
  int Dd_ = 0;                      // delta memory output size (0 when unused)
  std::vector<float> wout_, bout_;  // bit outputs: 256 nodes x F
  // Per-step storage for the current chunk.
  std::vector<float> x_, z_, ht_, hp_, a_, f_, df_;
  std::vector<u32> rows_;
  std::vector<u8> c1_;
  int t_ = 0;
  u64 updates_ = 0;
  u32 node_ = 1;
  float logit_ = 0.0f, p_ = 0.5f;
  double loss_bits_ = 0;
  u64 bytes_ = 0;
};

}  // namespace cz
