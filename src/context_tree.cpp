#include "context_tree.h"

namespace cz {
namespace {

// Integer logistic and log tables for the weighting, in 1/256 nat units.
struct WeightTables {
  int squash[4096];  // [x + 2048]: 4096 / (1 + e^(-x/256)), within 1 .. 4095
  int ln[4096];      // [p]: 256 ln(p / 4096)
  WeightTables() {
    for (int i = 0; i < 4096; ++i) {
      squash[i] = std::clamp(int(std::lround(4096.0 / (1.0 + std::exp(-(i - 2048) / 256.0)))), 1, 4095);
      ln[i] = int(std::lround(256.0 * std::log(std::max(i, 1) / 4096.0)));
    }
  }
};
const WeightTables kWeight;

// KT estimate of P(1) from the counts of the two branches, 12 bits.
inline int kt(u32 n0, u32 n1, int a) {
  const u64 num = (u64(n1) * 16 + u64(a)) << 12;
  const u64 den = u64(n0 + n1) * 16 + 2 * u64(a);
  return std::clamp(int(num / den), 1, 4095);
}

// Mixes a node's own estimate with its deeper estimate; beta is ln of the ratio
// of how well each has predicted this node's bits so far.
inline int weigh(int beta, int own, int deeper) {
  const int w = kWeight.squash[beta + 2048];
  return (w * own + (4096 - w) * deeper) >> 12;
}

}  // namespace

ContextTree::ContextTree(const std::vector<u8>& hist, const TreeConfig& cfg, u64 stream_len)
    : hist_(hist), cfg_(cfg), d1_(256, 0), d2_(65536, 0) {
  cfg_.max_depth = std::clamp(cfg_.max_depth, 2, kMaxDepth);
  cfg_.beta_limit = std::clamp(cfg_.beta_limit, 0, 2047);
  cfg_.count_limit = std::clamp(cfg_.count_limit, 2, 65000);
  cfg_.kt = std::clamp(cfg_.kt, 1, 64);
  const u64 budget = u64(std::max(cfg_.mem_mb, 1)) << 20;
  max_nodes_ = std::min<u64>(budget * 7 / 10 / sizeof(Node), 0xffffffffu);
  max_syms_ = std::min<u64>(budget * 3 / 10 / sizeof(u32), 0xffffffffu);
  nodes_.reserve(std::size_t(std::min<u64>(max_nodes_, stream_len + 2)));
  syms_.reserve(std::size_t(std::min<u64>(max_syms_, 2 * stream_len + 1024)));
  nodes_.resize(2);
  syms_.resize(1);
  find_path();
}

u32 ContextTree::find_child(u32 parent, u8 key) {
  u32 prev = 0, c = nodes_[parent].child;
  while (c && nodes_[c].key != key) {
    prev = c;
    c = nodes_[c].next;
  }
  if (c && prev) {  // move to front
    nodes_[prev].next = nodes_[c].next;
    nodes_[c].next = nodes_[parent].child;
    nodes_[parent].child = c;
  }
  return c;
}

void ContextTree::find_path() {
  const std::size_t n = hist_.size();
  int d = 0;
  path_[0] = 1;
  if (n >= 1 && d1_[hist_[n - 1]]) {
    path_[++d] = d1_[hist_[n - 1]];
    if (n >= 2 && d2_[hist_[n - 1] | (hist_[n - 2] << 8)]) {
      path_[++d] = d2_[hist_[n - 1] | (hist_[n - 2] << 8)];
      while (d < cfg_.max_depth && n > std::size_t(d)) {
        const u32 c = find_child(path_[d], hist_[n - 1 - d]);
        if (!c) break;
        path_[++d] = c;
      }
    }
  }
  depth_ = d;
  for (int k = 0; k <= d; ++k) {
    const Node& nd = nodes_[path_[k]];
    const u32* b = &syms_[nd.syms];
    for (int i = 0; i < nd.nsym; ++i) {
      sym_[k][i] = u8(b[i]);
      cnt_[k][i] = b[i] >> 8;
    }
    n_[k] = nd.nsym;
    beta_[k] = nd.beta;
  }
  deep_total_ = nodes_[path_[d]].total;
  shift_ = 7;
}

void ContextTree::predict(int bitpos) {
  shift_ = 7 - bitpos;
  const int top = depth_;
  for (int d = 0; d <= top; ++d) {
    u32 a = 0, b = 0;
    const u8* s = sym_[d];
    const u32* c = cnt_[d];
    for (int i = 0; i < n_[d]; ++i) {
      if ((s[i] >> shift_) & 1) b += c[i];
      else a += c[i];
    }
    pe_[d] = kt(a, b, cfg_.kt);
    if (d == top) {
      n0_ = a;
      n1_ = b;
    }
  }
  // Below the deepest node lies a context that has not occurred yet: it predicts 1/2.
  pw_[top + 1] = 2048;
  int pw = top == cfg_.max_depth ? pe_[top] : weigh(beta_[top], pe_[top], 2048);
  pw_[top] = pw;
  for (int d = top - 1; d >= 0; --d) pw_[d] = pw = weigh(beta_[d], pe_[d], pw);
}

void ContextTree::update(int bit) {
  const int top = depth_;
  for (int d = 0; d <= top; ++d) {
    if (d < cfg_.max_depth) {
      const int own = bit ? pe_[d] : 4096 - pe_[d];
      const int deeper = bit ? pw_[d + 1] : 4096 - pw_[d + 1];
      beta_[d] = std::clamp(beta_[d] + kWeight.ln[own] - kWeight.ln[deeper], -cfg_.beta_limit, cfg_.beta_limit);
    }
    u8* s = sym_[d];
    u32* c = cnt_[d];
    int k = 0;
    for (int i = 0; i < n_[d]; ++i)
      if (((s[i] >> shift_) & 1) == bit) {
        s[k] = s[i];
        c[k++] = c[i];
      }
    n_[d] = k;
  }
}

int ContextTree::deep_state() const {
  auto q = [](u32 v) {
    return v < 8 ? int(v) : v < 16 ? 8 + int((v - 8) >> 2) : v < 64 ? 10 + int((v - 16) >> 4)
         : v < 256 ? 13 + int((v - 64) >> 7) : 15;
  };
  return (std::min(depth_, 15) << 8) | (q(n0_) << 4) | q(n1_);
}

u32 ContextTree::alloc(int cap) {
  if (free_[cap]) {
    const u32 b = free_[cap];
    free_[cap] = syms_[b];
    return b;
  }
  const u64 size = u64(1) << cap;
  if (syms_.size() + size > max_syms_) {
    full_ = true;
    return 0;
  }
  const u32 b = u32(syms_.size());
  syms_.resize(syms_.size() + std::size_t(size));
  return b;
}

void ContextTree::add(u32 node, u8 c) {
  Node& nd = nodes_[node];
  int i = 0;
  while (i < nd.nsym && u8(syms_[nd.syms + i]) != c) ++i;
  if (i == nd.nsym) {
    if (nd.syms == 0 || nd.nsym == (1u << nd.cap)) {
      const int cap = nd.syms ? nd.cap + 1 : 0;
      const u32 b = alloc(cap);
      if (!b) return;  // storage is full: no new bytes in this context
      if (nd.syms) {
        std::copy(syms_.begin() + nd.syms, syms_.begin() + nd.syms + nd.nsym, syms_.begin() + b);
        syms_[nd.syms] = free_[nd.cap];
        free_[nd.cap] = nd.syms;
      }
      nd.syms = b;
      nd.cap = u8(cap);
    }
    syms_[nd.syms + nd.nsym++] = c;
  }
  syms_[nd.syms + i] += 256;
  if (++nd.total > cfg_.count_limit) {
    u32 t = 0;
    for (int k = 0; k < nd.nsym; ++k) {
      u32& e = syms_[nd.syms + k];
      const u32 n = ((e >> 8) + 1) >> 1;
      e = (n << 8) | (e & 255u);
      t += n;
    }
    nd.total = u16(t);
  }
}

void ContextTree::grow(u32 parent, int depth, std::size_t n, u8 c) {
  if (nodes_.size() >= max_nodes_) {
    full_ = true;
    return;
  }
  const u32 b = alloc(0);
  if (!b) return;
  syms_[b] = c | 256u;
  Node nd;
  nd.syms = b;
  nd.nsym = 1;
  nd.total = 1;
  nd.key = hist_[n - 1 - depth];
  const u32 idx = u32(nodes_.size());
  if (depth == 0) {
    d1_[hist_[n - 1]] = idx;
  } else if (depth == 1) {
    d2_[hist_[n - 1] | (hist_[n - 2] << 8)] = idx;
  } else {
    nd.next = nodes_[parent].child;
    nodes_[parent].child = idx;
  }
  nodes_.push_back(nd);
}

void ContextTree::byte_update() {
  const std::size_t n = hist_.size() - 1;  // bytes before the one just coded
  const u8 c = hist_[n];
  for (int d = 0; d <= depth_; ++d) {
    nodes_[path_[d]].beta = std::int16_t(beta_[d]);
    add(path_[d], c);
  }
  if (depth_ < cfg_.max_depth && n > std::size_t(depth_) && deep_total_ >= u32(cfg_.grow))
    grow(path_[depth_], depth_, n, c);
  find_path();
}

}  // namespace cz
