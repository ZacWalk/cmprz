#include "numeric.h"

#include <cmath>
#include <cstdio>

namespace cz {
namespace {

enum Type : u8 { kNone, kScale, kDms2, kDms3, kPct, kDiv, kDiff, kPctDiff, kSum, kMulDiv, kCompl };

// Unit conversion factors; -1 and -2 mark Celsius->Fahrenheit and back.
constexpr double kFactors[] = {0.386102, 2.589988, 0.621371, 1.609344, 3.28084, 0.3048,
                               2.204623, 0.453592, -1.0,     -2.0,     0.001,   1000.0};
constexpr int kNumFactors = int(sizeof(kFactors) / sizeof(kFactors[0]));
constexpr int kTableBits = 18;
constexpr int kKeyChars = 20;
constexpr std::size_t kMaxNumbers = 256;
constexpr double kApprox = 0.01;

bool is_letter(u8 c) { return ((c | 32) >= 'a' && (c | 32) <= 'z') || c >= 128; }
bool is_digit(u8 c) { return c >= '0' && c <= '9'; }

double scale(double x, int f) {
  const double k = kFactors[f];
  if (k == -1.0) return x * 1.8 + 32.0;
  if (k == -2.0) return (x - 32.0) / 1.8;
  return x * k;
}

int arity(u8 type) {
  switch (type) {
    case kScale: return 1;
    case kDms3:
    case kMulDiv: return 3;
    case kCompl:
    case kNone: return 0;
    default: return 2;
  }
}

double apply(u8 type, u8 arg, double a, double b, double c) {
  const double nan = std::nan("");
  switch (type) {
    case kScale: return scale(a, arg);
    case kDms2: return a + b / 60.0;
    case kDms3: return a + b / 60.0 + c / 3600.0;
    case kPct: return b != 0 ? 100.0 * a / b : nan;
    case kDiv: return b != 0 ? a / b : nan;
    case kDiff: return a - b;
    case kPctDiff: return a != 0 ? 100.0 * (a - b) / a : nan;
    case kSum: return a + b;
    case kMulDiv: return c != 0 ? a * b / c : nan;
    default: return nan;
  }
}

// Formats like Wikipedia prose: fixed decimals, optional thousands separators.
std::string format_number(double v, int decimals, bool commas) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*f", decimals, v);
  std::string s = buf;
  if (!commas) return s;
  const std::size_t dot = s.find('.');
  const int end = int(dot == std::string::npos ? s.size() : dot);
  for (int i = end - 3; i > 0; i -= 3) s.insert(std::size_t(i), 1, ',');
  return s;
}

}  // namespace

NumericModel::NumericModel() : table_(std::size_t(1) << kTableBits) {
  for (auto& a : slots_)
    for (auto& b : a)
      for (auto& c : b)
        for (auto& s : c) s = kSlotInit;
}

int NumericModel::find(const Operand& op) const {
  int seen = 0;
  for (std::size_t i = 0; i < nums_.size(); ++i)
    if (nums_[i].okey == op.key && seen++ == op.occurrence) return int(i);
  return op.index < nums_.size() ? int(op.index) : -1;
}

NumericModel::Operand NumericModel::operand_at(int index) const {
  Operand op;
  op.key = nums_[std::size_t(index)].okey;
  op.index = u8(std::min(index, 255));
  for (int i = 0; i < index; ++i)
    if (nums_[std::size_t(i)].okey == op.key && op.occurrence < 255) ++op.occurrence;
  return op;
}

double NumericModel::eval(const Rule& r) const {
  if (r.type == kCompl) {
    if (r.arg > nums_.size()) return std::nan("");
    double s = 100.0;
    for (int i = 0; i < r.arg; ++i) s -= nums_[std::size_t(i)].value;
    return s;
  }
  double v[3] = {0, 0, 0};
  for (int i = 0; i < arity(r.type); ++i) {
    const int idx = find(r.op[i]);
    if (idx < 0) return std::nan("");
    v[i] = nums_[std::size_t(idx)].value;
  }
  return apply(r.type, r.arg, v[0], v[1], v[2]);
}

// Finds the rule that reproduces the number just written from the article's
// earlier numbers with the smallest error; ties keep the earlier, simpler rule.
template <class Ok>
bool NumericModel::search(Rule& r, double value, const Ok& ok) const {
  const int n = int(nums_.size());
  auto v = [this](int i) { return nums_[std::size_t(i)].value; };
  double best = 1e300;
  Rule cand;
  auto consider = [&](double x, u8 type, u8 arg, int a, int b, int c) {
    if (!ok(x)) return;
    const double err = std::fabs(x - value);
    if (err >= best) return;
    best = err;
    cand.type = type;
    cand.arg = arg;
    cand.count = 1;
    const int idx[3] = {a, b, c};
    for (int i = 0; i < 3; ++i) cand.op[i] = idx[i] >= 0 ? operand_at(idx[i]) : Operand{};
  };
  for (int a = 0; a < std::min(n, 24); ++a)
    for (int f = 0; f < kNumFactors; ++f) consider(scale(v(a), f), kScale, u8(f), a, -1, -1);
  for (int a = 0; a + 2 < std::min(n, 12); ++a)
    consider(v(a + 2) + v(a + 1) / 60.0 + v(a) / 3600.0, kDms3, 0, a + 2, a + 1, a);
  for (int a = 0; a + 1 < std::min(n, 12); ++a) consider(v(a + 1) + v(a) / 60.0, kDms2, 0, a + 1, a, -1);
  const int w2 = std::min(n, 16);
  for (int a = 0; a < w2; ++a)
    for (int b = 0; b < w2; ++b) {
      if (a == b) continue;
      const double x = v(a), y = v(b);
      if (y != 0) consider(100.0 * x / y, kPct, 0, a, b, -1);
      if (y != 0) consider(x / y, kDiv, 0, a, b, -1);
      consider(x - y, kDiff, 0, a, b, -1);
      if (x != 0) consider(100.0 * (x - y) / x, kPctDiff, 0, a, b, -1);
      if (a < b) consider(x + y, kSum, 0, a, b, -1);
    }
  const int w3 = std::min(n, 10);
  for (int a = 0; a < w3; ++a)
    for (int b = a + 1; b < w3; ++b)
      for (int c = 0; c < w3; ++c)
        if (c != a && c != b && v(c) != 0) consider(v(a) * v(b) / v(c), kMulDiv, 0, a, b, c);
  double s = 100.0;
  for (int k = 1; k <= std::min(n, 8); ++k) {
    s -= v(k - 1);
    if (ok(s) && std::fabs(s - value) < best) {
      best = std::fabs(s - value);
      cand = Rule{};
      cand.type = kCompl;
      cand.arg = u8(k);
      cand.count = 1;
    }
  }
  if (best == 1e300) return false;
  r = cand;
  return true;
}

u64 NumericModel::context_key(int chars) const {
  u64 h = 0x51ed27 + u64(chars);
  for (int i = std::max(0, norm_len_ - chars); i < norm_len_; ++i) h = (h + u8(norm_[i]) + 1) * 0x100000001b3ULL;
  return mix64(h);
}

void NumericModel::byte_update(u8 c, Mode next_mode) {
  const Mode mode = prev_mode_;  // the mode this byte was coded in
  prev_mode_ = next_mode;
  if (active_) {
    if (pos_ < int(exp_.size()) && u8(exp_[std::size_t(pos_)]) == c) ++pos_;
    else active_ = false;
  }
  if (set_active_) {
    if (!in_num_ && is_digit(c)) ++set_numbers_;
    filter_set(c);
  }

  if (in_num_) {
    if (is_digit(c) || ((c == '.' || c == ',') && is_digit(prev_))) {
      num_.push_back(char(c));
    } else {
      if (!is_digit(u8(num_.back()))) num_.pop_back();  // a trailing separator is punctuation
      finish_number();
    }
  } else if (mode >= kProse && is_digit(c) && !is_letter(prev_)) {
    in_num_ = true;
    num_.assign(1, char(c));
    num_key_ = cur_key_;
    num_okey_ = cur_okey_;
    num_source_ = planned_ ? source_ : -1;
    num_exp_ = planned_ ? exp_ : std::string();
  }
  if (next_mode == kTitle && mode != kTitle) nums_.clear();  // a new article starts

  const char n = is_digit(c) ? '#' : char(c);
  if (!(n == '#' && norm_len_ > 0 && norm_[norm_len_ - 1] == '#')) {
    if (norm_len_ == kKeyChars) {
      std::memmove(norm_, norm_ + 1, kKeyChars - 1);
      --norm_len_;
    }
    norm_[norm_len_++] = n;
  }
  prev_ = c;
  plan_prediction();
}

void NumericModel::finish_number() {
  in_num_ = false;
  double v = 0;
  int decimals = -1;
  bool commas = false;
  for (char ch : num_) {
    if (ch == ',') {
      commas = true;
    } else if (ch == '.') {
      decimals = 0;
    } else {
      v = v * 10 + (ch - '0');
      if (decimals >= 0) ++decimals;
    }
  }
  decimals = std::max(decimals, 0);
  v /= std::pow(10.0, decimals);

  ++numbers_;
  if (num_source_ >= 0) {
    ++predicted_[num_source_];
    if (num_ == num_exp_) ++exact_[num_source_];
  }

  Entry& e = table_[num_key_ & ((u64(1) << kTableBits) - 1)];
  const u32 check = u32(num_key_ >> 32);
  if (e.check != check) {
    e = Entry{};
    e.check = check;
  }
  const double scale10 = std::pow(10.0, decimals);
  const double target = std::round(v * scale10);
  auto exact = [&](double r) { return std::isfinite(r) && std::round(r * scale10) == target; };
  auto approx = [&](double r) { return std::isfinite(r) && v != 0 && std::fabs(r - v) <= kApprox * std::fabs(v); };
  // Online rule selection per context: a majority vote with a counter.
  auto vote = [this, v](Rule& r, const auto& ok) {
    if (r.count > 0 && ok(eval(r))) {
      if (r.count < 30) ++r.count;
      return;
    }
    if (r.count > 0) --r.count;
    if (r.count == 0) search(r, v, ok);
  };
  vote(e.exact, exact);
  vote(e.approx, approx);

  const int ref = e.copy_count ? find(e.copy) : -1;
  if (ref >= 0 && nums_[std::size_t(ref)].text == num_) {
    if (e.copy_count < 30) ++e.copy_count;
  } else {
    if (e.copy_count > 0) --e.copy_count;
    if (e.copy_count == 0)
      for (std::size_t i = 0; i < nums_.size(); ++i)
        if (nums_[i].text == num_) {
          e.copy = operand_at(int(i));
          e.copy_count = 1;
          break;
        }
  }
  e.decimals = u8(decimals);
  e.commas = commas;

  // Denominator vote: an earlier count N such that the value is round(100 k / N).
  // Zero and 100 fit any N, so they teach nothing.
  if (decimals >= 1 && v > 0 && v < 100) {
    auto consistent = [&](double n) {
      if (!(n >= 1 && n <= 1e6) || n != std::floor(n)) return false;
      const double k0 = std::round(v * n / 100.0);
      for (double k = k0 - 1; k <= k0 + 1; k += 1)
        if (k >= 0 && k <= n && std::round(100.0 * k / n * scale10) == target) return true;
      return false;
    };
    Rule& d = e.denom;
    const int idx = d.count ? find(d.op[0]) : -1;
    if (idx >= 0 && consistent(nums_[std::size_t(idx)].value)) {
      if (d.count < 30) ++d.count;
    } else {
      if (d.count > 0) --d.count;
      if (d.count == 0) {
        int best = -1;
        for (std::size_t i = 0; i < nums_.size() && i < 64; ++i)
          if (consistent(nums_[i].value) && (best < 0 || nums_[i].value < nums_[std::size_t(best)].value))
            best = int(i);
        if (best >= 0) {
          d = Rule{};
          d.type = 1;
          d.count = 1;
          d.op[0] = operand_at(best);
        }
      }
    }
  }

  nums_.insert(nums_.begin(), Number{v, num_key_, num_okey_, num_});
  if (nums_.size() > kMaxNumbers) nums_.pop_back();
}

void NumericModel::plan_prediction() {
  expected_ = -1;
  set_ctx_ = -1;
  if (in_num_) return;  // keep following the current plan while it matches
  active_ = planned_ = false;
  set_active_ = false;
  pos_ = 0;
  cur_key_ = context_key(kKeyChars);
  cur_okey_ = context_key(12);
  if (prev_mode_ < kProse || is_letter(prev_)) return;
  const Entry& e = table_[cur_key_ & ((u64(1) << kTableBits) - 1)];
  if (e.check != u32(cur_key_ >> 32)) return;
  plan_set(e);
  const int ref = e.copy_count >= 2 ? find(e.copy) : -1;
  if (ref >= 0 && e.copy_count >= e.exact.count) {
    exp_ = nums_[std::size_t(ref)].text;
    source_ = kSourceCopy;
    conf_ = e.copy_count;
  } else {
    const Rule& r = e.exact.count >= 2 ? e.exact : e.approx;
    if (r.count < 2) return;
    const double x = eval(r);
    if (!std::isfinite(x) || x < 0 || x > 1e12) return;
    exp_ = format_number(x, e.decimals, e.commas && x >= 1000);
    source_ = e.exact.count >= 2 ? kSourceExact : kSourceApprox;
    conf_ = r.count;
  }
  active_ = planned_ = true;
}

void NumericModel::plan_set(const Entry& e) {
  if (e.denom.count < 2 || e.decimals < 1 || e.decimals > 3) return;
  const int idx = find(e.denom.op[0]);
  if (idx < 0) return;
  const double n = nums_[std::size_t(idx)].value;
  const int d = e.decimals;
  if (!(n >= 1 && n <= 20000) || n + 1 > 0.5 * std::pow(10.0, d + 2)) return;  // too fine to constrain
  const long long N = (long long)n, scale = (long long)std::pow(10.0, d);
  cands_.clear();
  long long prev = -1;
  for (long long k = 0; k <= N; ++k) {
    const long long q = (200 * k * scale + N) / (2 * N);  // round(100 k / N) in units of 10^-d
    if (q == prev) continue;
    prev = q;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%lld.%0*lld", q / scale, d, q % scale);
    cands_.emplace_back(buf);
  }
  set_active_ = true;
  set_pos_ = 0;
  filter_set(0);
}

// Keeps the candidates whose byte at the current position is `c` (c = 0 only
// rebuilds the counts), then counts their next bytes in a binary tree.
void NumericModel::filter_set(u8 c) {
  if (c) {
    std::size_t kept = 0;
    for (std::size_t i = 0; i < cands_.size(); ++i)
      if (int(cands_[i].size()) > set_pos_ && u8(cands_[i][std::size_t(set_pos_)]) == c)
        cands_[kept++] = std::move(cands_[i]);
    cands_.resize(kept);
    ++set_pos_;
  }
  std::fill(std::begin(set_tree_), std::end(set_tree_), 0u);
  for (const std::string& s : cands_)
    if (int(s.size()) > set_pos_) ++set_tree_[256 + u8(s[std::size_t(set_pos_)])];
  for (int i = 255; i >= 1; --i) set_tree_[i] = set_tree_[2 * i] + set_tree_[2 * i + 1];
  if (set_tree_[1] == 0) set_active_ = false;
}

float NumericModel::set_input(u32 c0, int bitpos) {
  (void)bitpos;
  set_ctx_ = -1;
  if (!set_active_) return 0.0f;
  const u32 total = set_tree_[c0];
  if (total == 0) return 0.0f;
  const u32 ones = set_tree_[2 * c0 + 1];
  const int q = ones == 0 ? 0 : ones == total ? 17 : std::clamp(1 + int(15.0 * ones / total), 1, 16);
  set_ctx_ = std::min(set_pos_, 3) * 18 + q;
  return set_map_.p(u32(set_ctx_));
}

float NumericModel::input(u32 c0, int bitpos) {
  expected_ = -1;
  if (!active_ || pos_ >= int(exp_.size())) return 0.0f;
  const u32 pb = u8(exp_[std::size_t(pos_)]);
  if (((pb | 256u) >> (8 - bitpos)) != c0) return 0.0f;
  expected_ = int((pb >> (7 - bitpos)) & 1u);
  slot_ = &slots_[source_][std::min(3, conf_ / 8)][std::min(pos_, 7)][expected_];
  return stretch16(slot_p16(*slot_));
}

std::string NumericModel::diagnostics() const {
  char buf[320];
  std::snprintf(buf, sizeof(buf),
                "numbers %llu; predicted/exact: copy %llu/%llu, formula %llu/%llu, approx %llu/%llu; constrained sets %llu",
                static_cast<unsigned long long>(numbers_), static_cast<unsigned long long>(predicted_[0]),
                static_cast<unsigned long long>(exact_[0]), static_cast<unsigned long long>(predicted_[1]),
                static_cast<unsigned long long>(exact_[1]), static_cast<unsigned long long>(predicted_[2]),
                static_cast<unsigned long long>(exact_[2]), static_cast<unsigned long long>(set_numbers_));
  return buf;
}

}  // namespace cz
