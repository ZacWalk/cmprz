#pragma once
// Computed-number model. Numbers in an article often follow from earlier ones:
// repeats, unit conversions, densities, percentages, complements to 100%,
// degrees-minutes-seconds. For each textual context in front of a number the
// model learns online which rule reproduces the numbers written there:
//   copy   - the number last written in another learned context
//   exact  - a formula that matches after rounding
//   approx - a formula within 1%, which still predicts the leading digits
// Formula operands are referenced by the context they were written in, not
// by position, so optional sentences between them do not break the rule.
#include <string>
#include <vector>

#include "core.h"
#include "wiki_parser.h"

namespace cz {

class NumericModel {
 public:
  NumericModel();
  // After each byte: the byte and the parser mode of the next byte.
  void byte_update(u8 c, Mode next_mode);
  float input(u32 c0, int bitpos);
  int state() const { return expected_ < 0 ? 0 : 1 + (source_ * 8 + std::min(pos_, 7)) * 2 + expected_; }
  static constexpr int kStates = 1 + 3 * 8 * 2;
  void update(int bit) {
    if (expected_ >= 0) slot_update(*slot_, bit, 255);
  }
  // Constraint-set prediction: percentages written as round(100 k / N) for a
  // count N stated earlier. The input is the share of the still-possible
  // values whose next bit is 1, calibrated by an adaptive map.
  float set_input(u32 c0, int bitpos);
  int set_state() const { return set_ctx_ < 0 ? 0 : 1 + set_ctx_; }
  static constexpr int kSetStates = 1 + 4 * 18;
  void set_update(int bit) {
    if (set_ctx_ >= 0) set_map_.update(bit);
  }
  std::string diagnostics() const;

 private:
  struct Number {
    double value;
    u64 key;   // 20-character context: selects the rule that predicts the next number
    u64 okey;  // 12-character context: identifies the number as an operand
    std::string text;
  };
  struct Operand {
    u64 key = 0;
    u8 occurrence = 0;  // 0 = latest number written with this key
    u8 index = 0;       // relative position, used when the key is absent
  };
  struct Rule {
    u8 type = 0, arg = 0, count = 0;
    Operand op[3];
  };
  struct Entry {
    u32 check = 0;
    u8 decimals = 0;
    bool commas = false;
    Rule exact, approx, denom;
    Operand copy;
    u8 copy_count = 0;
  };
  enum Source { kSourceCopy, kSourceExact, kSourceApprox };

  template <class Ok> bool search(Rule& r, double value, const Ok& ok) const;
  double eval(const Rule& r) const;
  int find(const Operand& op) const;
  Operand operand_at(int index) const;
  void finish_number();
  void plan_prediction();
  void plan_set(const Entry& e);
  void filter_set(u8 c);
  u64 context_key(int chars) const;

  std::vector<std::string> cands_;  // values still possible for the number being written
  bool set_active_ = false;
  int set_pos_ = 0, set_ctx_ = -1;
  u32 set_tree_[512] = {};
  StateMap set_map_{4 * 18};
  u64 set_numbers_ = 0;

  std::vector<Entry> table_;
  std::vector<Number> nums_;  // this article's numbers, most recent first
  char norm_[24] = {};        // recent text with digit runs collapsed to '#'
  int norm_len_ = 0;
  Mode prev_mode_ = kXml;
  u8 prev_ = 0;
  bool in_num_ = false;
  std::string num_;
  u64 num_key_ = 0, num_okey_ = 0, cur_key_ = 0, cur_okey_ = 0;
  int num_source_ = -1;  // source of the prediction made when the current number started
  std::string num_exp_;
  std::string exp_;  // expected text of the coming number
  bool active_ = false, planned_ = false;
  int pos_ = 0, expected_ = -1, source_ = 0;
  u8 conf_ = 0;
  u32* slot_ = nullptr;
  u32 slots_[3][4][8][2];
  u64 numbers_ = 0, predicted_[3] = {}, exact_[3] = {};
};

}  // namespace cz
