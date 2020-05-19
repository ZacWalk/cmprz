#pragma once
// Context tree. Every context that has occurred is a node, found by walking
// back from the last byte through the bytes before it, so statistics are exact
// (no hash collisions) and a context grows one byte deeper each time it
// repeats. Each node counts the bytes that followed it. For every bit the
// counts give a KT estimate at each node on the current path, and context tree
// weighting (CTW) combines those estimates from the deepest node up.
#include <vector>

#include "core.h"

namespace cz {

struct TreeConfig {
  int max_depth = 32;     // longest context in bytes (2 .. 48)
  int mem_mb = 4096;      // node and count storage; the tree stops growing when it is full
  int count_limit = 255;  // a node's counts are halved when their total passes this
  int kt = 4;             // KT estimator (n1 + a) / (n + 2a), with a = kt / 16
  int beta_limit = 1024;  // CTW log weight ratios saturate here (1/256 nat units)
  int grow = 1;           // visits a node needs before it gets a deeper child
  int window_bits = 24;   // match tree: positions kept
  float lr = 0.01f, lr2 = 0.0005f;  // mixer learning rates
};

class ContextTree {
 public:
  ContextTree(const std::vector<u8>& hist, const TreeConfig& cfg, u64 stream_len);

  void predict(int bitpos);  // estimates for the next bit
  void update(int bit);
  void byte_update();  // after the coded byte has been appended to hist

  int p_ctw() const { return pw_[0]; }  // 12-bit P(1): CTW over the path
  int p_at(int d) const { return pe_[d < depth_ ? d : depth_]; }  // KT estimate at depth d
  int depth() const { return depth_; }  // deepest context that has occurred
  int candidates() const { return n_[depth_]; }  // bytes seen there that fit the bits so far
  int deep_state() const;  // depth and counts of the deepest context, for a StateMap
  u64 nodes() const { return nodes_.size() - 2; }
  u64 count_entries() const { return syms_.size() - 1; }
  bool full() const { return full_; }

 private:
  struct Node {
    u32 child = 0;  // first deeper context (contexts of 3 bytes and more)
    u32 next = 0;   // next sibling
    u32 syms = 0;   // count block in syms_: entries byte | count << 8
    u16 total = 0;  // sum of the counts
    u16 nsym = 0;   // entries used
    std::int16_t beta = 0;  // CTW: ln(own estimate / deeper estimates) of the bits seen so far
    u8 key = 0;     // byte that extends the parent's context
    u8 cap = 0;     // log2 of the block size
  };
  static constexpr int kMaxDepth = 48;

  void find_path();
  u32 find_child(u32 parent, u8 key);
  void add(u32 node, u8 c);
  void grow(u32 parent, int depth, std::size_t n, u8 c);
  u32 alloc(int cap);

  const std::vector<u8>& hist_;
  TreeConfig cfg_;
  std::vector<Node> nodes_;  // [0] unused, [1] root
  std::vector<u32> syms_;    // [0] unused
  u32 free_[9] = {};         // released count blocks by log2 size
  u64 max_nodes_ = 0, max_syms_ = 0;
  bool full_ = false;
  std::vector<u32> d1_, d2_;  // nodes of the 1- and 2-byte contexts

  // The current path, with each node's counts narrowed to the bytes that fit
  // the bits coded so far.
  u32 path_[kMaxDepth + 1] = {};
  int depth_ = 0;
  u32 deep_total_ = 0;
  int shift_ = 7;
  u8 sym_[kMaxDepth + 1][256];
  u32 cnt_[kMaxDepth + 1][256];
  int n_[kMaxDepth + 1] = {};
  int pe_[kMaxDepth + 1] = {};
  int pw_[kMaxDepth + 2] = {};
  int beta_[kMaxDepth + 1] = {};
  u32 n0_ = 0, n1_ = 0;
};

}  // namespace cz
