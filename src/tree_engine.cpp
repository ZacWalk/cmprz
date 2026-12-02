#include "tree_engine.h"

#include <cmath>

#include "tree_predictor.h"

namespace cz {
namespace {

struct CostTable {
  float bits[65537];  // -log2(p16 / 65536)
  CostTable() {
    bits[0] = 16.0f;
    for (int i = 1; i <= 65536; ++i) bits[i] = float(-std::log2(i / 65536.0));
  }
};
const CostTable kCost;

// Coded and original length of the token starting at t[i].
void token_size(const std::vector<u8>& t, std::size_t i, const Dictionary& dict, std::size_t& coded,
                std::size_t& original) {
  coded = original = 1;
  if (dict.empty()) return;
  if (t[i] == kEscape) {
    coded = 2;
  } else if (t[i] == kCapital || t[i] >= 0x80) {
    const std::size_t j = t[i] == kCapital ? i + 1 : i;
    coded = j - i + 2;
    original = dict.word(((t[j] & 127u) << 7) | (t[j + 1] & 127u)).size();
  }
}

}  // namespace

TreeCoded tree_encode(const std::vector<u8>& in, const Config& cfg, TreeCosts* acct) {
  TreeCoded r;
  const Dictionary dict = cfg.dict.order == WordOrder::kNone ? Dictionary() : build_dictionary(in, cfg.dict);
  std::vector<u8> stream = dict.serialize();
  r.list_size = stream.size();
  r.words = dict.size();
  if (dict.empty()) {
    stream.insert(stream.end(), in.begin(), in.end());
  } else {
    const std::vector<u8> text = dict.transform(in);
    stream.insert(stream.end(), text.begin(), text.end());
  }
  r.stream_size = stream.size();
  r.coded.reserve(stream.size() / 3 + 64);
  Encoder enc(r.coded);
  TreePredictor pr(cfg.tree_cfg, cfg.mode_mix, cfg.mode_apm, stream.size());
  std::size_t token_end = std::size_t(r.list_size), original = 0, original_len = 0;
  double token_bits = 0;
  for (std::size_t i = 0; i < stream.size(); ++i) {
    if (i == r.list_size) pr.begin_text(&dict);
    const u32 c = stream[i];
    float cb = 0.0f;
    for (int j = 7; j >= 0; --j) {
      const int bit = int((c >> j) & 1u);
      const u32 p16 = pr.p();
      enc.encode(bit, p16);
      cb += kCost.bits[bit ? p16 : 65536 - p16];
      pr.update(bit);
    }
    if (!acct) continue;
    if (i < r.list_size) {
      acct->list_bits += cb;
      continue;
    }
    if (i == token_end) {
      std::size_t coded_len = 1;
      token_size(stream, i, dict, coded_len, original_len);
      token_end = i + coded_len;
      token_bits = 0;
    }
    token_bits += cb;
    if (i + 1 == token_end) {
      const float share = float(token_bits / double(original_len));
      for (std::size_t k = original; k < original + original_len; ++k) {
        if (acct->costs) acct->costs[k] = share;
        if (acct->class_bits) {
          acct->class_bits[acct->labels[k]] += share;
          ++acct->class_bytes[acct->labels[k]];
        }
      }
      original += original_len;
    }
  }
  enc.flush();
  r.stats = pr.stats();
  return r;
}

bool tree_decode(const u8* p, const u8* end, u64 size, u64 stream_size, u64 list_size, const Config& cfg,
                 std::vector<u8>& out) {
  if (list_size > stream_size) return false;
  Decoder dec(p, end);
  TreePredictor pr(cfg.tree_cfg, cfg.mode_mix, cfg.mode_apm, stream_size);
  std::vector<u8> stream;
  stream.reserve(std::size_t(stream_size));
  Dictionary dict;
  for (u64 i = 0; i < stream_size; ++i) {
    if (i == list_size) {
      if (!Dictionary::parse(stream.data(), std::size_t(list_size), dict)) return false;
      pr.begin_text(&dict);
    }
    u32 c = 0;
    for (int j = 0; j < 8; ++j) {
      const int bit = dec.decode(pr.p());
      pr.update(bit);
      c = (c << 1) | u32(bit);
    }
    stream.push_back(u8(c));
  }
  if (list_size == stream_size && !Dictionary::parse(stream.data(), std::size_t(list_size), dict)) return false;
  out.clear();
  out.reserve(std::size_t(size));
  const u8* text = stream.data() + list_size;
  const std::size_t n = stream.size() - std::size_t(list_size);
  if (dict.empty()) out.assign(text, text + n);
  else if (!dict.restore(text, n, out)) return false;
  return out.size() == size;
}

}  // namespace cz
