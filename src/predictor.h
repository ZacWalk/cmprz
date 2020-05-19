#pragma once
// Predicts each bit from the context tree and the match tree, combined by a
// gated mixer and refined by an APM.
#include <memory>
#include <string>

#include "context_tree.h"

namespace cz {

class Predictor {
 public:
  Predictor(const TreeConfig& cfg, u64 stream_len);
  ~Predictor();
  Predictor(const Predictor&) = delete;
  Predictor& operator=(const Predictor&) = delete;

  u32 p();               // P(next bit is 1) as 16-bit fixed point, in [16, 65520]
  void update(int bit);  // learn the bit that was coded
  std::string stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cz
