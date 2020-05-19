#include "predictor.h"

#include "match_tree.h"

namespace cz {

struct Predictor::Impl {
  static constexpr int kInputs = 11;

  std::vector<u8> hist;
  ContextTree tree;
  MatchTree match;
  StateMap deep;  // the deepest context's counts, mapped to what they turned out to mean
  Mixer mixer;
  APM apm;
  u32 c0 = 1, c1 = 0;
  int bitpos = 0;

  Impl(const TreeConfig& cfg, u64 len)
      : tree(hist, cfg, len), match(hist, cfg.window_bits, len), deep(16 * 256), apm(1 << 16, 0.02f) {
    hist.reserve(std::size_t(len) + 1);
    mixer.init(kInputs, {256, MatchTree::kStates, 49 * 3}, 256, cfg.lr, cfg.lr2);
  }

  static float st12(int p) { return stretch16(u32(p) << 4); }

  u32 predict() {
    tree.predict(bitpos);
    const int top = tree.depth();
    float* x = mixer.inputs();
    int k = 0;
    x[k++] = 0.5f;
    x[k++] = st12(tree.p_ctw());
    x[k++] = deep.p(u32(tree.deep_state()));
    for (const int d : {1, 2, 3, 4, 6}) x[k++] = st12(tree.p_at(d));
    x[k++] = st12(tree.p_at(std::max(top - 1, 0)));
    x[k++] = st12(tree.p_at(top));
    x[k++] = match.input(c0, bitpos);
    mixer.select(0, int(c0));
    mixer.select(1, match.state());
    mixer.select(2, top * 3 + std::min(tree.candidates(), 2));
    mixer.select_final(int(c0));
    const float st = mixer.mix();
    const float pa = apm.p(st, int(c0 | (c1 << 8)));
    const float pr = (mixer.p() + 3.0f * pa) * 0.25f;
    return u32(std::clamp(int(pr * 65536.0f), 16, 65520));
  }

  void learn(int bit) {
    tree.update(bit);
    deep.update(bit);
    mixer.update(bit);
    apm.update(bit);
    match.update(bit);
    c0 = (c0 << 1) | u32(bit);
    if (++bitpos == 8) {
      hist.push_back(u8(c0));
      c1 = c0 & 255u;
      c0 = 1;
      bitpos = 0;
      tree.byte_update();
      match.byte_update();
    }
  }
};

Predictor::Predictor(const TreeConfig& cfg, u64 stream_len) : impl_(std::make_unique<Impl>(cfg, stream_len)) {}
Predictor::~Predictor() = default;
u32 Predictor::p() { return impl_->predict(); }
void Predictor::update(int bit) { impl_->learn(bit); }
std::string Predictor::stats() const {
  const ContextTree& t = impl_->tree;
  return "tree " + std::to_string(t.nodes()) + " nodes, " + std::to_string(t.count_entries()) + " counts" +
         (t.full() ? " (full)" : "");
}

}  // namespace cz
