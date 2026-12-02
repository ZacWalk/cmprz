#include "predictor.h"

#include "match_tree.h"
#include "models.h"
#include "numeric.h"
#include "wiki_parser.h"

namespace cz {

u32 Config::pack_flags() const {
  return u32(mode_mix & 3) | (mode_apm ? 4u : 0u) | (mode_ctx ? 8u : 0u) | (ref ? 16u : 0u) | (numeric ? 32u : 0u) |
         (mode_null ? 64u : 0u) | (hist ? 128u : 0u) | (sparse ? 256u : 0u) | (nn_gate ? 512u : 0u) |
         (nn_lsh ? 1024u : 0u) | (tree ? 2048u : 0u) | (bst_match ? 4096u : 0u) |
         (engine == kTreeEngine ? 8192u : 0u);
}

void Config::unpack_flags(u32 f) {
  mode_mix = int(f & 3u);
  mode_apm = (f & 4u) != 0;
  mode_ctx = (f & 8u) != 0;
  ref = (f & 16u) != 0;
  numeric = (f & 32u) != 0;
  mode_null = (f & 64u) != 0;
  hist = (f & 128u) != 0;
  sparse = (f & 256u) != 0;
  nn_gate = (f & 512u) != 0;
  nn_lsh = (f & 1024u) != 0;
  tree = (f & 2048u) != 0;
  bst_match = (f & 4096u) != 0;
  engine = (f & 8192u) ? kTreeEngine : kHashEngine;
}

std::string Config::describe() const {
  std::string s = engine == kTreeEngine ? "tree" : "base";
  if (engine == kTreeEngine && dict.order != WordOrder::kAgglomerative)
    s += std::string("+dict-") + word_order_name(dict.order);
  if (hist) s += "+hist";
  if (sparse) s += "+sparse";
  if (mode_mix) s += mode_mix == 1 ? "+mode-mix" : "+mode-mix2";
  if (mode_apm) s += "+mode-apm";
  if (mode_ctx) s += "+mode-ctx";
  if (ref) s += "+ref";
  if (numeric) s += "+numeric";
  if (nn.kind) {
    static const char* kKinds[] = {"", "mlp", "mingru", "mingru-hash", "delta", "induction"};
    s += std::string("+") + kKinds[std::clamp(nn.kind, 0, 5)];
  }
  if (nn_gate) s += "+gate";
  if (nn_lsh) s += "+lsh";
  if (tree) s += "+tree";
  if (bst_match) s += "+bst-match";
  if (mode_null) s += "(null-mode)";
  return s;
}

struct Predictor::Impl {
  struct Hashed {
    HashTable table;
    int limit;
    u64 h = 0;
    u32* bucket = nullptr;
    Hashed(int bits, int lim) : table(bits), limit(lim) {}
  };
  static constexpr int kMaxSlots = 16;

  Config cfg;
  std::vector<u8> hist;
  WikiParser parser;
  std::vector<u32> t0, t1, t2;  // direct order-0, order-1, order-2 tables
  std::vector<Hashed> hashed;   // order-3, 4, 6, 8, word, word pair (+ sparse, mode contexts)
  std::vector<StateMap> sms;    // one bit-history map per context model
  MatchModel m_short, m_long;
  RefModel ref;
  NumericModel num;
  std::unique_ptr<NeuralModel> nn;
  std::unique_ptr<ContextTree> ctree;
  std::unique_ptr<StateMap> tree_sm;
  std::unique_ptr<MatchTree> bst;
  Mixer mixer;
  APM a1, a2, a3;

  u32 c0 = 1, c4 = 0, c8 = 0;
  int bitpos = 0, nib_bits = 0;
  u32 nib_val = 0;
  u64 word0 = 0, word1 = 0, word2 = 0;
  u32* slots[kMaxSlots] = {};
  int limits[kMaxSlots] = {};
  int nslots = 0;
  // Neural gate mixer: per-byte weights from network features, plus live biases.
  bool gate = false;
  std::vector<float> gate_w, gate_dyn, gate_b, gate_g;
  float gate_p = 0.5f;
  // Neural hash contexts: signs of fixed random projections of the hidden state.
  bool lsh = false;
  std::vector<float> lsh_proj;
  u32 lsh_code = 0;
  static constexpr int kLshBits = 24;

  explicit Impl(const Config& c, u64 size)
      : cfg(c),
        t0(256, kSlotInit),
        t1(std::size_t(1) << 16, kSlotInit),
        t2(std::size_t(1) << 24, kSlotInit),
        m_short(hist, 6, 22),
        m_long(hist, 24, 22),
        a1(256, 0.02f),
        a2(1 << 16, 0.02f),
        a3(kNumModes * 256, 0.02f) {
    hist.reserve(std::size_t(1) << 24);
    if (cfg.tree) {
      ctree = std::make_unique<ContextTree>(hist, cfg.tree_cfg, size);
      tree_sm = std::make_unique<StateMap>(16 * 256);
    }
    if (cfg.bst_match) bst = std::make_unique<MatchTree>(hist, cfg.tree_cfg.window_bits, size);
    hashed.reserve(kMaxSlots);
    for (int lim : {255, 255, 127, 127, 255, 255}) hashed.emplace_back(cfg.mem_bits, lim);
    if (cfg.sparse) {
      hashed.emplace_back(cfg.mem_bits, 255);
      hashed.emplace_back(cfg.mem_bits, 255);
    }
    if (cfg.mode_ctx) {
      hashed.emplace_back(cfg.mem_bits, 255);
      hashed.emplace_back(cfg.mem_bits, 255);
    }
    if (cfg.nn_lsh && cfg.nn.kind) {
      hashed.emplace_back(cfg.mem_bits, 255);
      hashed.emplace_back(cfg.mem_bits, 255);
    }
    sms.resize(3 + hashed.size());
    if (cfg.nn.kind) nn = std::make_unique<NeuralModel>(cfg.nn);
    lsh = cfg.nn_lsh && nn;
    if (lsh) {
      u64 seed = 777;
      lsh_proj.resize(std::size_t(kLshBits) * nn->feature_dim());
      for (float& v : lsh_proj) v = (mix64(seed += 0x9e3779b97f4a7c15ULL) & 1) ? 1.0f : -1.0f;
    }
    const int per_slot = cfg.hist ? 2 : 1;
    const int inputs = 1 + per_slot * (3 + int(hashed.size())) + 2 + (cfg.ref ? 1 : 0) + (cfg.numeric ? 2 : 0) +
                       (nn ? 1 : 0) + (ctree ? 3 : 0) + (bst ? 1 : 0);
    std::vector<int> sel = {256, 2 * MatchModel::kStates, 256, (int(hashed.size()) + 1) * 8};
    if (cfg.mode_mix == 1) sel.push_back(kNumModes * 8);
    if (cfg.mode_mix == 2) sel.push_back(kNumModes * 256);
    if (cfg.ref) sel.push_back(RefModel::kStates);
    if (cfg.numeric) {
      sel.push_back(NumericModel::kStates);
      sel.push_back(NumericModel::kSetStates);
    }
    if (nn) sel.push_back(16 * 8);
    if (ctree) sel.push_back(49 * 3);
    if (bst) sel.push_back(MatchTree::kStates);
    mixer.init(inputs, sel, 256, cfg.lr, cfg.lr2);
    gate = cfg.nn_gate && nn;
    if (gate) {
      gate_w.assign(std::size_t(inputs) * nn->feature_dim(), 0.0f);
      gate_dyn.assign(inputs, 0.0f);
      gate_b.assign(inputs, 0.15f);
      gate_g.assign(inputs, 0.0f);
    }
    compute_contexts(0);
  }

  void add_slot(u32* s, int limit) {
    slots[nslots] = s;
    limits[nslots++] = limit;
  }

  u32 predict() {
    float* x = mixer.inputs();
    int k = 0, conf = 0;
    nslots = 0;
    const u32 c1 = c4 & 0xffu;
    x[k++] = 0.5f;
    add_slot(&t0[c0], 255);
    add_slot(&t1[(c1 << 8) | c0], 255);
    add_slot(&t2[((c4 & 0xffffu) << 8) | c0], 255);
    const int node = (1 << nib_bits) - 1 + int(nib_val);
    for (Hashed& m : hashed) {
      u32* s = m.bucket + node;
      add_slot(s, m.limit);
      if (slot_count(*s)) ++conf;
    }
    for (int i = 0; i < nslots; ++i) {
      x[k++] = stretch16(slot_p16(*slots[i]));
      if (cfg.hist) x[k++] = sms[i].p(slot_state(*slots[i]));
    }
    x[k++] = m_short.input(c0, bitpos);
    x[k++] = m_long.input(c0, bitpos);
    if (cfg.ref) x[k++] = ref.input(c0, bitpos);
    if (cfg.numeric) {
      x[k++] = num.input(c0, bitpos);
      x[k++] = num.set_input(c0, bitpos);
    }
    float st_nn = 0.0f;
    if (nn) x[k++] = st_nn = std::clamp(nn->input(c0), -12.0f, 12.0f);
    if (ctree) {
      ctree->predict(bitpos);
      x[k++] = stretch16(u32(ctree->p_ctw()) << 4);
      x[k++] = stretch16(u32(ctree->p_at(ctree->depth())) << 4);
      x[k++] = tree_sm->p(u32(ctree->deep_state()));
    }
    if (bst) x[k++] = bst->input(c0, bitpos);

    int s = 0;
    mixer.select(s++, int(c0));
    const int ml = m_long.state(), ms = m_short.state();
    mixer.select(s++, ml ? ml : (ms ? MatchModel::kStates + ms : 0));
    mixer.select(s++, int(c1));
    mixer.select(s++, conf * 8 + bitpos);
    const int mode = cfg.mode_null ? 0 : parser.mode();
    if (cfg.mode_mix == 1) mixer.select(s++, mode * 8 + bitpos);
    if (cfg.mode_mix == 2) mixer.select(s++, mode * 256 + int(c0));
    if (cfg.ref) mixer.select(s++, ref.state());
    if (cfg.numeric) {
      mixer.select(s++, num.state());
      mixer.select(s++, num.set_state());
    }
    if (nn) mixer.select(s++, (std::min(7, int(std::fabs(st_nn))) * 2 + (st_nn > 0)) * 8 + bitpos);
    if (ctree) mixer.select(s++, ctree->depth() * 3 + std::min(ctree->candidates(), 2));
    if (bst) mixer.select(s++, bst->state());
    mixer.select_final(int(c0));
    if (gate) {
      float s = 0.0f;
      for (int i = 0; i < k; ++i) s += (gate_dyn[i] + gate_b[i]) * x[i];
      s = std::clamp(s, -15.0f, 15.0f);
      gate_p = squash(s);
      mixer.set_extra(s);
    }

    const float st = mixer.mix();
    const float p1 = a1.p(st, int(c0));
    const float p2 = a2.p(st, int(c0 | (c1 << 8)));
    float pr = (mixer.p() + p1 + 2.0f * p2) * 0.25f;
    if (cfg.mode_apm) pr = (3.0f * pr + a3.p(st, mode * 256 + int(c0))) * 0.25f;
    return u32(std::clamp(int(pr * 65536.0f), 16, 65520));
  }

  void learn(int bit) {
    if (gate) {
      const float err = float(bit) - gate_p;
      const float* x = mixer.inputs();
      for (int i = 0; i < mixer.size(); ++i) {
        gate_g[i] += err * x[i];
        gate_b[i] += 0.01f * err * x[i];
      }
    }
    for (int i = 0; i < nslots; ++i) {
      if (cfg.hist) sms[i].update(bit);
      slot_update(*slots[i], bit, limits[i]);
    }
    mixer.update(bit);
    a1.update(bit);
    a2.update(bit);
    if (cfg.mode_apm) a3.update(bit);
    m_short.update(bit);
    m_long.update(bit);
    if (cfg.ref) ref.update(bit);
    if (cfg.numeric) {
      num.update(bit);
      num.set_update(bit);
    }
    if (nn) nn->bit_update(bit);
    if (ctree) {
      ctree->update(bit);
      tree_sm->update(bit);
    }
    if (bst) bst->update(bit);

    c0 = (c0 << 1) | u32(bit);
    nib_val = (nib_val << 1) | u32(bit);
    ++bitpos;
    ++nib_bits;
    if (bitpos == 8) {
      byte_update(u8(c0));
      c0 = 1;
      bitpos = nib_bits = 0;
      nib_val = 0;
    } else if (nib_bits == 4) {
      nib_bits = 0;
      nib_val = 0;
      for (Hashed& m : hashed) m.bucket = m.table.find(hcombine(m.h, c0));
    }
  }

  void byte_update(u8 c) {
    hist.push_back(c);
    if (ctree) ctree->byte_update();
    if (bst) bst->byte_update();
    c8 = (c8 << 8) | (c4 >> 24);
    c4 = (c4 << 8) | c;
    parser.update(c);
    const bool letter = ((c | 32) >= 'a' && (c | 32) <= 'z') || c >= 128;
    if (letter) {
      word0 = hcombine(word0, (c >= 'A' && c <= 'Z') ? c + 32u : c);
    } else if (word0) {
      word2 = word1;
      word1 = word0;
      word0 = 0;
    }
    m_short.byte_update();
    m_long.byte_update();
    if (cfg.ref) ref.byte_update(c, parser.ref_kind(), parser.ref_id(), parser.ref_key());
    if (cfg.numeric) num.byte_update(c, parser.mode());
    if (nn) {
      const int nf = nn->feature_dim(), ni = mixer.size();
      if (gate) {  // learn the gate weights from this byte's features, before they change
        const float* f = nn->features();
        for (int i = 0; i < ni; ++i) {
          const float g = 0.001f * gate_g[i];
          gate_g[i] = 0.0f;
          float* w = &gate_w[std::size_t(i) * nf];
          for (int j = 0; j < nf; ++j) w[j] += g * f[j];
        }
      }
      const u64 nctx[NeuralModel::kMaxContexts] = {
          c4 & 0xffu, c4 & 0xffffu, c4 & 0xffffffu, c4, c4 | (u64(c8 & 0xffffu) << 32),
          hcombine(word0, 1), hcombine(word0, word1), u64(parser.mode()) + 0x1000,
          c4 | (u64(c8 & 0xffu) << 32), c4 | (u64(c8) << 32), hcombine(hcombine(word0, word1), word2),
          hcombine(word1, 2)};
      nn->byte_update(c, nctx);
      if (lsh) {
        const float* f = nn->features();
        lsh_code = 0;
        for (int b = 0; b < kLshBits; ++b) {
          const float* r = &lsh_proj[std::size_t(b) * nf];
          float s = 0.0f;
          for (int j = 0; j < nf; ++j) s += r[j] * f[j];
          lsh_code = (lsh_code << 1) | (s > 0 ? 1u : 0u);
        }
      }
      if (gate) {
        const float* f = nn->features();
        for (int i = 0; i < ni; ++i) {
          const float* w = &gate_w[std::size_t(i) * nf];
          float s = 0.0f;
          for (int j = 0; j < nf; ++j) s += w[j] * f[j];
          gate_dyn[i] = s;
        }
      }
    }
    compute_contexts(c);
  }

  void compute_contexts(u8 c) {
    u64 ctx[kMaxSlots];
    int n = 0;
    ctx[n++] = c4 & 0xffffffu;
    ctx[n++] = c4;
    ctx[n++] = c4 | (u64(c8 & 0xffffu) << 32);
    ctx[n++] = c4 | (u64(c8) << 32);
    ctx[n++] = hcombine(word0, word0 ? 0 : c);
    ctx[n++] = hcombine(word0, word1);
    if (cfg.sparse) {
      ctx[n++] = (c4 >> 8) & 0xffffu;  // bytes 2-3, skipping the last byte
      ctx[n++] = c4 >> 8;              // bytes 2-4
    }
    if (cfg.mode_ctx) {
      const u64 m = cfg.mode_null ? 0 : parser.mode();
      ctx[n++] = hcombine(m, c4 & 0xffffu);
      ctx[n++] = hcombine(m + 64, c4);
    }
    if (lsh) {
      ctx[n++] = hcombine(lsh_code >> 8, 0x15a);              // 16-bit neural cluster
      ctx[n++] = hcombine(lsh_code, c4 & 0xffu);              // 24-bit cluster with the last byte
    }
    for (int i = 0; i < n; ++i) {
      Hashed& m = hashed[i];
      m.h = hcombine(u64(i + 1) << 56, ctx[i]);
      m.bucket = m.table.find(m.h);
    }
  }
};

Predictor::Predictor(const Config& cfg, u64 size) : impl_(std::make_unique<Impl>(cfg, size)) {}
Predictor::~Predictor() = default;
u32 Predictor::p() { return impl_->predict(); }
void Predictor::update(int bit) { impl_->learn(bit); }
std::string Predictor::diagnostics() const {
  std::string s;
  if (impl_->cfg.numeric) s += "numeric model: " + impl_->num.diagnostics();
  if (impl_->nn) s += std::string(s.empty() ? "" : "\n") + "neural model: " + impl_->nn->diagnostics();
  if (impl_->ctree)
    s += std::string(s.empty() ? "" : "\n") + "context tree: " + std::to_string(impl_->ctree->nodes()) + " nodes" +
         (impl_->ctree->full() ? " (full)" : "");
  return s;
}

}  // namespace cz
