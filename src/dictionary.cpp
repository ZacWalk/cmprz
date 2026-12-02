#include "dictionary.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <unordered_map>

namespace cz {
namespace {

constexpr std::size_t kMaxWordLen = 32;

bool is_lower(u8 c) { return c >= 'a' && c <= 'z'; }
bool is_upper(u8 c) { return c >= 'A' && c <= 'Z'; }
bool is_letter(u8 c) { return is_lower(c) || is_upper(c); }

// 1 for a lower-case run of letters, 2 for a capitalised one, 0 if it can't be coded.
int word_case(const u8* p, std::size_t n) {
  if (n < 2 || n > kMaxWordLen) return 0;
  for (std::size_t i = 1; i < n; ++i)
    if (!is_lower(p[i])) return 0;
  return is_lower(p[0]) ? 1 : 2;
}

void lower_key(const u8* p, std::size_t n, std::string& key) {
  key.assign(reinterpret_cast<const char*>(p), n);
  key[0] = char(key[0] | 32);
}

void assign_codes(u32 first, u32 n, u32 code, int bits, std::vector<u32>& codes) {
  if (n == 0) return;
  if (n == 1) {
    codes[first] = code;
    return;
  }
  const u32 left = (n + 1) / 2;
  assign_codes(first, left, code, bits - 1, codes);
  assign_codes(first + left, n - left, code | (1u << (bits - 1)), bits - 1, codes);
}

// Where a word is used: the distribution of the token before it and of the
// token after it. Tokens are the most frequent words, each ASCII symbol, and
// buckets for other words, digits and non-ASCII bytes; spaces are skipped.
constexpr int kTopWords = 192;
constexpr int kOtherWord = kTopWords, kDigit = kTopWords + 1, kHigh = kTopWords + 2, kSymbol0 = kTopWords + 3;
constexpr int kVocab = kSymbol0 + 128;
constexpr int kDim = 2 * kVocab;

// Rows of Hellinger coordinates (square roots of smoothed probabilities), one
// per word in frequency order.
std::vector<float> usage_vectors(const std::vector<u8>& in, const std::vector<std::string>& words) {
  const std::size_t n = words.size();
  std::unordered_map<std::string, int> index;
  index.reserve(n * 2);
  for (std::size_t i = 0; i < n; ++i) index.emplace(words[i], int(i));
  std::vector<float> counts(n * kDim, 0.0f);
  int prev = kSymbol0 + '\n', pending = -1;
  auto token = [&](int id, int w) {
    if (pending >= 0) counts[std::size_t(pending) * kDim + kVocab + id] += 1.0f;
    if (w >= 0) counts[std::size_t(w) * kDim + prev] += 1.0f;
    pending = w;
    prev = id;
  };
  std::string key;
  for (std::size_t i = 0; i < in.size();) {
    const u8 c = in[i];
    if (is_letter(c)) {
      std::size_t j = i + 1;
      while (j < in.size() && is_letter(in[j])) ++j;
      int w = -1;
      if (word_case(&in[i], j - i)) {
        lower_key(&in[i], j - i, key);
        const auto it = index.find(key);
        if (it != index.end()) w = it->second;
      }
      token(w >= 0 && w < kTopWords ? w : kOtherWord, w);
      i = j;
      continue;
    }
    ++i;
    if (c != ' ') token(c >= '0' && c <= '9' ? kDigit : c >= 128 ? kHigh : kSymbol0 + c, -1);
  }
  std::vector<double> global(kDim, 0.0);
  for (std::size_t w = 0; w < n; ++w)
    for (int j = 0; j < kDim; ++j) global[j] += counts[w * kDim + j];
  for (int half = 0; half < 2; ++half) {
    double s = 0;
    for (int j = 0; j < kVocab; ++j) s += global[half * kVocab + j];
    for (int j = 0; j < kVocab; ++j) global[half * kVocab + j] /= std::max(s, 1.0);
  }
  constexpr double kPrior = 2.0;
  for (std::size_t w = 0; w < n; ++w) {
    float* row = &counts[w * kDim];
    for (int half = 0; half < 2; ++half) {
      float* r = row + half * kVocab;
      double s = 0;
      for (int j = 0; j < kVocab; ++j) s += r[j];
      for (int j = 0; j < kVocab; ++j) r[j] = float(std::sqrt((r[j] + kPrior * global[half * kVocab + j]) / (s + kPrior)));
    }
  }
  return counts;
}

// Top-down alternative: splits items[lo, lo + n) into halves of similar usage
// (the first half rounded up goes left), then each half the same way.
void bisect(std::vector<int>& items, std::size_t lo, std::size_t n, int bits, const std::vector<float>& x) {
  if (n <= 1 || bits == 0) return;
  const auto first = items.begin() + std::ptrdiff_t(lo), last = first + std::ptrdiff_t(n);
  std::vector<double> mean(kDim, 0.0), v(kDim), w(kDim);
  for (auto it = first; it != last; ++it)
    for (int j = 0; j < kDim; ++j) mean[j] += x[std::size_t(*it) * kDim + j];
  for (double& m : mean) m /= double(n);
  auto normalise = [](std::vector<double>& a) {
    double s = 0;
    for (double t : a) s += t * t;
    s = std::sqrt(s);
    if (s > 0)
      for (double& t : a) t /= s;
  };
  for (int j = 0; j < kDim; ++j) v[j] = double((j * 7919) % 31) - 15.0;
  normalise(v);
  for (int iter = 0; iter < 6; ++iter) {  // power iteration: the main direction of variation
    std::fill(w.begin(), w.end(), 0.0);
    for (auto it = first; it != last; ++it) {
      const float* r = &x[std::size_t(*it) * kDim];
      double d = 0;
      for (int j = 0; j < kDim; ++j) d += (r[j] - mean[j]) * v[j];
      for (int j = 0; j < kDim; ++j) w[j] += d * (r[j] - mean[j]);
    }
    v.swap(w);
    normalise(v);
  }
  std::vector<std::pair<double, int>> proj(n);
  auto split_along = [&](const std::vector<double>& dir) {
    std::size_t k = 0;
    for (auto it = first; it != last; ++it) {
      const float* r = &x[std::size_t(*it) * kDim];
      double d = 0;
      for (int j = 0; j < kDim; ++j) d += r[j] * dir[j];
      proj[k++] = {d, *it};
    }
    std::sort(proj.begin(), proj.end());
    k = 0;
    for (auto it = first; it != last; ++it) *it = proj[k++].second;
  };
  split_along(v);
  const std::size_t left = (n + 1) / 2;
  for (int round = 0; round < 2; ++round) {  // balanced 2-means
    std::fill(v.begin(), v.end(), 0.0);
    std::size_t k = 0;
    for (auto it = first; it != last; ++it, ++k) {
      const float* r = &x[std::size_t(*it) * kDim];
      const double s = k < left ? -1.0 / double(left) : 1.0 / double(n - left);
      for (int j = 0; j < kDim; ++j) v[j] += s * r[j];
    }
    split_along(v);
  }
  bisect(items, lo, left, bits - 1, x);
  bisect(items, lo + left, n - left, bits - 1, x);
}

// Builds the word tree bottom-up: Ward merging of usage vectors, with at most
// kWindow clusters active while words are added in frequency order. Returns
// the leaves in tree order.
std::vector<int> agglomerate(const std::vector<float>& x, int nwords) {
  constexpr int kWindow = 256;
  struct Cluster {
    std::vector<double> mean;
    int n = 0, node = 0;
  };
  std::vector<std::pair<int, int>> kids;  // internal node i is nwords + i
  std::vector<Cluster> act;
  std::vector<double> cost;  // (kWindow + 1)^2, by slot
  constexpr int kSlots = kWindow + 1;
  cost.assign(std::size_t(kSlots) * kSlots, 0.0);
  auto ward = [](const Cluster& a, const Cluster& b) {
    double d = 0;
    for (int j = 0; j < kDim; ++j) {
      const double t = a.mean[j] - b.mean[j];
      d += t * t;
    }
    return d * a.n * b.n / (a.n + b.n);
  };
  auto refresh = [&](int s) {
    for (int t = 0; t < int(act.size()); ++t)
      if (t != s) cost[std::size_t(s) * kSlots + t] = cost[std::size_t(t) * kSlots + s] = ward(act[s], act[t]);
  };
  int next = 0;
  while (next < nwords || act.size() > 1) {
    if (next < nwords && int(act.size()) < kSlots) {
      Cluster c;
      c.mean.assign(&x[std::size_t(next) * kDim], &x[std::size_t(next) * kDim] + kDim);
      c.n = 1;
      c.node = next++;
      act.push_back(std::move(c));
      refresh(int(act.size()) - 1);
      continue;
    }
    int ba = 0, bb = 1;
    double best = 1e300;
    for (int a = 0; a < int(act.size()); ++a)
      for (int b = a + 1; b < int(act.size()); ++b)
        if (cost[std::size_t(a) * kSlots + b] < best) {
          best = cost[std::size_t(a) * kSlots + b];
          ba = a;
          bb = b;
        }
    kids.emplace_back(act[ba].node, act[bb].node);
    const double fa = double(act[ba].n) / (act[ba].n + act[bb].n);
    for (int j = 0; j < kDim; ++j) act[ba].mean[j] = fa * act[ba].mean[j] + (1.0 - fa) * act[bb].mean[j];
    act[ba].n += act[bb].n;
    act[ba].node = nwords + int(kids.size()) - 1;
    const int last = int(act.size()) - 1;
    if (bb != last) {
      act[bb] = std::move(act[last]);
      for (int t = 0; t < last; ++t)
        cost[std::size_t(bb) * kSlots + t] = cost[std::size_t(t) * kSlots + bb] = cost[std::size_t(last) * kSlots + t];
    }
    act.pop_back();
    refresh(ba);
  }
  std::vector<int> order, stack = {act.empty() ? 0 : act[0].node};
  while (!stack.empty()) {
    const int v = stack.back();
    stack.pop_back();
    if (v < nwords) {
      order.push_back(v);
    } else {
      stack.push_back(kids[std::size_t(v - nwords)].second);
      stack.push_back(kids[std::size_t(v - nwords)].first);
    }
  }
  return order;
}

}  // namespace

Dictionary::Dictionary(std::vector<std::string> words) : words_(std::move(words)) {
  codes_.assign(words_.size(), 0);
  assign_codes(0, u32(words_.size()), 0, kCodeBits, codes_);
  by_code_.assign(std::size_t(1) << kCodeBits, -1);
  for (std::size_t i = 0; i < words_.size(); ++i) by_code_[codes_[i]] = int(i);
}

std::vector<u8> Dictionary::serialize() const {
  std::vector<u8> out;
  for (const std::string& w : words_) {
    out.insert(out.end(), w.begin(), w.end());
    out.push_back('\n');
  }
  return out;
}

bool Dictionary::parse(const u8* p, std::size_t n, Dictionary& d) {
  std::vector<std::string> words;
  std::string w;
  for (std::size_t i = 0; i < n; ++i) {
    if (p[i] != '\n') {
      if (!is_lower(p[i]) || w.size() >= kMaxWordLen) return false;
      w.push_back(char(p[i]));
      continue;
    }
    if (w.size() < 2 || words.size() >= (std::size_t(1) << kCodeBits)) return false;
    words.push_back(std::move(w));
    w.clear();
  }
  if (!w.empty()) return false;
  d = Dictionary(std::move(words));
  return true;
}

std::vector<u8> Dictionary::transform(const std::vector<u8>& in) const {
  std::unordered_map<std::string, u32> code_of;
  code_of.reserve(words_.size() * 2);
  for (std::size_t i = 0; i < words_.size(); ++i) code_of.emplace(words_[i], codes_[i]);
  std::vector<u8> out;
  out.reserve(in.size());
  std::string key;
  for (std::size_t i = 0; i < in.size();) {
    const u8 c = in[i];
    if (is_letter(c)) {
      std::size_t j = i + 1;
      while (j < in.size() && is_letter(in[j])) ++j;
      const int wc = word_case(&in[i], j - i);
      if (wc) {
        lower_key(&in[i], j - i, key);
        const auto it = code_of.find(key);
        if (it != code_of.end()) {
          if (wc == 2) out.push_back(kCapital);
          out.push_back(u8(0x80 | (it->second >> 7)));
          out.push_back(u8(0x80 | (it->second & 127)));
          i = j;
          continue;
        }
      }
      out.insert(out.end(), in.begin() + std::ptrdiff_t(i), in.begin() + std::ptrdiff_t(j));
      i = j;
      continue;
    }
    if (c == kEscape || c == kCapital || c >= 0x80) out.push_back(kEscape);
    out.push_back(c);
    ++i;
  }
  return out;
}

bool Dictionary::restore(const u8* t, std::size_t n, std::vector<u8>& out) const {
  for (std::size_t i = 0; i < n;) {
    if (t[i] == kEscape) {
      if (i + 1 >= n) return false;
      out.push_back(t[i + 1]);
      i += 2;
      continue;
    }
    const bool cap = t[i] == kCapital;
    if (cap && ++i >= n) return false;
    if (t[i] < 0x80) {
      if (cap) return false;
      out.push_back(t[i++]);
      continue;
    }
    if (i + 1 >= n || t[i + 1] < 0x80) return false;
    const u32 code = (u32(t[i] & 127) << 7) | u32(t[i + 1] & 127);
    if (by_code_.empty() || by_code_[code] < 0) return false;
    const std::string& w = word(code);
    out.insert(out.end(), w.begin(), w.end());
    if (cap) out[out.size() - w.size()] = u8(w[0] - 32);
    i += 2;
  }
  return true;
}

Dictionary build_dictionary(const std::vector<u8>& in, const DictConfig& cfg) {
  std::unordered_map<std::string, u32> counts;
  std::string key;
  for (std::size_t i = 0; i < in.size();) {
    if (!is_letter(in[i])) {
      ++i;
      continue;
    }
    std::size_t j = i + 1;
    while (j < in.size() && is_letter(in[j])) ++j;
    if (word_case(&in[i], j - i)) {
      lower_key(&in[i], j - i, key);
      ++counts[key];
    }
    i = j;
  }
  std::vector<std::pair<u32, std::string>> ranked;
  for (auto& [w, n] : counts)
    if (n >= u32(cfg.min_count)) ranked.emplace_back(n, w);
  std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  const std::size_t limit = std::min<std::size_t>(std::size_t(cfg.max_words), std::size_t(1) << kCodeBits);
  if (ranked.size() > limit) ranked.resize(limit);
  std::vector<std::string> words;
  for (auto& r : ranked) words.push_back(std::move(r.second));
  if (words.empty()) return Dictionary();

  std::vector<int> order(words.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = int(i);
  switch (cfg.order) {
    case WordOrder::kAgglomerative:
      order = agglomerate(usage_vectors(in, words), int(words.size()));
      break;
    case WordOrder::kBisect:
      bisect(order, 0, order.size(), kCodeBits, usage_vectors(in, words));
      break;
    case WordOrder::kAlphabet:
      std::sort(order.begin(), order.end(), [&](int a, int b) { return words[a] < words[b]; });
      break;
    case WordOrder::kSuffix:
      std::sort(order.begin(), order.end(), [&](int a, int b) {
        return std::lexicographical_compare(words[a].rbegin(), words[a].rend(), words[b].rbegin(), words[b].rend());
      });
      break;
    case WordOrder::kRandom:
      std::shuffle(order.begin(), order.end(), std::mt19937(1));
      break;
    default:  // kFrequency keeps the ranking
      break;
  }
  std::vector<std::string> sorted;
  sorted.reserve(words.size());
  for (const int i : order) sorted.push_back(std::move(words[std::size_t(i)]));
  return Dictionary(std::move(sorted));
}

const char* word_order_name(WordOrder order) {
  static const char* const kNames[] = {"agglo", "bisect", "freq", "alpha", "suffix", "random", "none"};
  return kNames[int(order)];
}

bool parse_word_order(const char* name, WordOrder& order) {
  for (int i = 0; i <= int(WordOrder::kNone); ++i)
    if (std::string(name) == word_order_name(WordOrder(i))) {
      order = WordOrder(i);
      return true;
    }
  return false;
}

}  // namespace cz
