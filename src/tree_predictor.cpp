#include "tree_predictor.h"

#include "match_tree.h"
#include "wiki_parser.h"

namespace cz {

struct TreePredictor::Impl {
  static constexpr int kInputs = 11;

  std::vector<u8> hist;
  ContextTree tree;
  MatchTree match;
  StateMap deep;  // the deepest context's counts, mapped to what they turned out to mean
  Mixer mixer;
  APM apm;
  u32 c0 = 1, c1 = 0;
  int bitpos = 0;

  // Parser modes: the parser reads the original text, one token behind.
  int mode_mix;
  bool mode_apm;
  std::unique_ptr<APM> apm_mode;
  WikiParser parser;
  const Dictionary* dict = nullptr;
  bool text = false, cap = false;
  int token = 0;  // 0 at a token start, 1 after kEscape, 2 after kCapital, 3 after a first code byte
  u32 code_hi = 0;

  Impl(const TreeConfig& cfg, int mix, bool apm_by_mode, u64 len)
      : tree(hist, cfg, len), match(hist, cfg.window_bits, len), deep(16 * 256), apm(1 << 16, 0.02f),
        mode_mix(mix), mode_apm(apm_by_mode) {
    hist.reserve(std::size_t(len) + 1);
    std::vector<int> sel = {256, MatchTree::kStates, 49 * 3};
    if (mode_mix == 1) sel.push_back(kNumModes * 8);
    if (mode_mix == 2) sel.push_back(kNumModes * 256);
    mixer.init(kInputs, sel, 256, cfg.lr, cfg.lr2);
    if (mode_apm) apm_mode = std::make_unique<APM>(kNumModes * 256, 0.02f);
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
    const int mode = parser.mode();
    if (mode_mix == 1) mixer.select(3, mode * 8 + bitpos);
    if (mode_mix == 2) mixer.select(3, mode * 256 + int(c0));
    mixer.select_final(int(c0));
    const float st = mixer.mix();
    const float pa = apm.p(st, int(c0 | (c1 << 8)));
    float pr = (mixer.p() + 3.0f * pa) * 0.25f;
    if (apm_mode) pr = (3.0f * pr + apm_mode->p(st, mode * 256 + int(c0))) * 0.25f;
    return u32(std::clamp(int(pr * 65536.0f), 16, 65520));
  }

  void learn(int bit) {
    tree.update(bit);
    deep.update(bit);
    mixer.update(bit);
    apm.update(bit);
    if (apm_mode) apm_mode->update(bit);
    match.update(bit);
    c0 = (c0 << 1) | u32(bit);
    if (++bitpos == 8) {
      const u8 c = u8(c0);
      hist.push_back(c);
      c1 = c;
      c0 = 1;
      bitpos = 0;
      tree.byte_update();
      match.byte_update();
      if (text && (mode_mix || mode_apm)) read_text(c);
    }
  }

  // Feeds the parser the original text of each completed token.
  void read_text(u8 c) {
    if (!dict || dict->empty()) {
      parser.update(c);
      return;
    }
    switch (token) {
      case 0:
        if (c == kEscape) {
          token = 1;
        } else if (c == kCapital) {
          cap = true;
          token = 2;
        } else if (c >= 0x80) {
          code_hi = c;
          token = 3;
        } else {
          parser.update(c);
        }
        break;
      case 1:
        parser.update(c);
        token = 0;
        break;
      case 2:
        code_hi = c;
        token = 3;
        break;
      default:
        if (const std::string* w = dict->find(((code_hi & 127u) << 7) | (c & 127u)))
          for (std::size_t i = 0; i < w->size(); ++i) parser.update(i == 0 && cap ? u8((*w)[0] - 32) : u8((*w)[i]));
        cap = false;
        token = 0;
        break;
    }
  }
};

TreePredictor::TreePredictor(const TreeConfig& cfg, int mode_mix, bool mode_apm, u64 stream_len)
    : impl_(std::make_unique<Impl>(cfg, mode_mix, mode_apm, stream_len)) {}
TreePredictor::~TreePredictor() = default;
u32 TreePredictor::p() { return impl_->predict(); }
void TreePredictor::update(int bit) { impl_->learn(bit); }
void TreePredictor::begin_text(const Dictionary* dict) {
  impl_->text = true;
  impl_->dict = dict;
}
std::string TreePredictor::stats() const {
  const ContextTree& t = impl_->tree;
  return "tree " + std::to_string(t.nodes()) + " nodes, " + std::to_string(t.count_entries()) + " counts" +
         (t.full() ? " (full)" : "");
}

}  // namespace cz
