// cmprz: experimental context-mixing compressor for enwik8/enwik9.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "predictor.h"
#include "reorder.h"
#include "split.h"
#include "tree_engine.h"
#include "wiki_parser.h"

using namespace cz;

namespace {

constexpr char kMagic[4] = {'C', 'Z', '0', '1'};

std::vector<u8> read_file(const std::string& path, u64 limit = ~0ULL) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(1);
  }
  f.seekg(0, std::ios::end);
  const u64 size = std::min<u64>(u64(f.tellg()), limit);
  f.seekg(0);
  std::vector<u8> data(size);
  f.read(reinterpret_cast<char*>(data.data()), std::streamsize(size));
  return data;
}

void write_file(const std::string& path, const u8* p, std::size_t n) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(p), std::streamsize(n));
  if (!f) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(1);
  }
}

struct Options {
  Config cfg;
  bool report = false, verify = false, single = false, dict_set = false;
  u64 limit = ~0ULL;
  std::string csv, costs, tag, key = "category";
};

bool parse_option(const std::string& a, Options& o) {
  auto value = [&a](const char* name) -> const char* {
    const std::size_t n = std::strlen(name);
    return a.compare(0, n, name) == 0 ? a.c_str() + n : nullptr;
  };
  const char* v = nullptr;
  if (a == "--mode-mix") o.cfg.mode_mix = 1;
  else if ((v = value("--mode-mix="))) o.cfg.mode_mix = std::atoi(v);
  else if (a == "--mode-apm") o.cfg.mode_apm = true;
  else if (a == "--mode-ctx") o.cfg.mode_ctx = true;
  else if (a == "--ref") o.cfg.ref = true;
  else if (a == "--numeric") o.cfg.numeric = true;
  else if (a == "--mode-null") o.cfg.mode_null = true;
  else if (a == "--hist") o.cfg.hist = true;
  else if (a == "--sparse") o.cfg.sparse = true;
  else if (a == "--nn-gate") o.cfg.nn_gate = true;
  else if (a == "--nn-lsh") o.cfg.nn_lsh = true;
  else if ((v = value("--nn="))) {
    const std::string k = v;
    o.cfg.nn.kind = k == "mlp" ? 1 : k == "gru" ? 2 : k == "hgru" ? 3 : k == "delta" ? 4 : k == "induct" ? 5 : 0;
  }
  else if ((v = value("--nn-delta="))) o.cfg.nn.delta = std::atoi(v);
  else if ((v = value("--nn-hidden="))) o.cfg.nn.hidden = std::atoi(v);
  else if ((v = value("--nn-layers="))) o.cfg.nn.layers = std::atoi(v);
  else if ((v = value("--nn-chunk="))) o.cfg.nn.chunk = std::atoi(v);
  else if ((v = value("--nn-lr="))) o.cfg.nn.lr = float(std::atof(v));
  else if ((v = value("--nn-lr-emb="))) o.cfg.nn.lr_emb = float(std::atof(v));
  else if ((v = value("--nn-lr-out="))) o.cfg.nn.lr_out = float(std::atof(v));
  else if ((v = value("--nn-contexts="))) o.cfg.nn.contexts = std::atoi(v);
  else if ((v = value("--nn-topic="))) o.cfg.nn.topic = std::atoi(v);
  else if (a == "--nn-chrono") o.cfg.nn.chrono = true;
  else if ((v = value("--mem="))) o.cfg.mem_bits = std::atoi(v);
  else if ((v = value("--lr="))) o.cfg.lr = float(std::atof(v));
  else if ((v = value("--lr2="))) o.cfg.lr2 = float(std::atof(v));
  else if ((v = value("--engine="))) {
    const std::string k = v;
    if (k != "tree" && k != "hash") return false;
    o.cfg.engine = k == "tree" ? kTreeEngine : kHashEngine;
  }
  else if (a == "--tree") o.cfg.tree = true;
  else if (a == "--bst-match") o.cfg.bst_match = true;
  else if ((v = value("--tree-depth="))) o.cfg.tree_cfg.max_depth = std::atoi(v);
  else if ((v = value("--tree-mem="))) o.cfg.tree_cfg.mem_mb = std::atoi(v);
  else if ((v = value("--tree-kt="))) o.cfg.tree_cfg.kt = std::atoi(v);
  else if ((v = value("--tree-beta="))) o.cfg.tree_cfg.beta_limit = std::atoi(v);
  else if ((v = value("--tree-limit="))) o.cfg.tree_cfg.count_limit = std::atoi(v);
  else if ((v = value("--tree-grow="))) o.cfg.tree_cfg.grow = std::atoi(v);
  else if ((v = value("--tree-window="))) o.cfg.tree_cfg.window_bits = std::atoi(v);
  else if ((v = value("--tree-lr="))) o.cfg.tree_cfg.lr = float(std::atof(v));
  else if ((v = value("--tree-lr2="))) o.cfg.tree_cfg.lr2 = float(std::atof(v));
  else if ((v = value("--dict="))) {
    if (!parse_word_order(v, o.cfg.dict.order)) return false;
    o.dict_set = true;
  }
  else if ((v = value("--dict-words="))) {
    o.cfg.dict.max_words = std::atoi(v);
    o.dict_set = true;
  }
  else if ((v = value("--dict-min="))) {
    o.cfg.dict.min_count = std::atoi(v);
    o.dict_set = true;
  }
  else if (a == "--report") o.report = true;
  else if (a == "--verify") o.verify = true;
  else if (a == "--single") o.single = true;
  else if ((v = value("--limit="))) o.limit = std::strtoull(v, nullptr, 10);
  else if ((v = value("--csv="))) o.csv = v;
  else if ((v = value("--costs="))) o.costs = v;
  else if ((v = value("--tag="))) o.tag = v;
  else if ((v = value("--key="))) o.key = v;
  else return false;
  return true;
}

// The header stores the tree settings in fixed fields, and each engine has its
// own flags; anything else is an error rather than silently ignored.
std::string check_options(const Options& o) {
  const Config& c = o.cfg;
  const TreeConfig& t = c.tree_cfg;
  if (t.max_depth < 2 || t.max_depth > 48 || t.kt < 1 || t.kt > 64 || t.beta_limit < 0 || t.beta_limit > 2047 ||
      t.count_limit < 2 || t.count_limit > 65000 || t.grow < 1 || t.grow > 255 || t.window_bits < 12 ||
      t.window_bits > 28 || t.mem_mb < 1 || c.dict.max_words < 1 || c.dict.max_words > (1 << kCodeBits) ||
      c.dict.min_count < 1 || c.dict.min_count > 0xffffff)
    return "a --tree-* or --dict-* value is out of range";
  if (c.engine == kTreeEngine) {
    if (c.hist || c.sparse || c.mode_ctx || c.ref || c.numeric || c.mode_null || c.nn.kind || c.nn_gate || c.nn_lsh ||
        c.tree || c.bst_match)
      return "--engine=tree takes only --mode-mix, --mode-apm, --tree-* and --dict* options";
  } else if (o.dict_set) {
    return "--dict options need --engine=tree";
  }
  return "";
}

// Accounting classes: parser modes, with digits in prose split out.
std::vector<u8> compute_labels(const std::vector<u8>& in) {
  std::vector<u8> labels(in.size());
  WikiParser parser(labels.data());
  for (u8 c : in) parser.update(c);
  for (std::size_t i = 0; i < in.size(); ++i)
    if (labels[i] == kProse && in[i] >= '0' && in[i] <= '9') labels[i] = u8(kDigits);
  return labels;
}

struct Stats {
  double class_bits[kNumClasses] = {};
  u64 class_bytes[kNumClasses] = {};
};

float g_cost[65537];  // -log2(p16 / 65536)

std::vector<u8> encode(const std::vector<u8>& in, const Config& cfg, const u8* labels, Stats* stats,
                       std::vector<float>* costs, std::string* diagnostics = nullptr) {
  for (int i = 1; i <= 65536; ++i) g_cost[i] = float(-std::log2(i / 65536.0));
  std::vector<u8> out;
  out.reserve(in.size() / 3 + 64);
  Encoder enc(out);
  Predictor pr(cfg, in.size());
  for (std::size_t i = 0; i < in.size(); ++i) {
    const u32 c = in[i];
    float cb = 0.0f;
    for (int j = 7; j >= 0; --j) {
      const int bit = int((c >> j) & 1u);
      const u32 p16 = pr.p();
      enc.encode(bit, p16);
      cb += g_cost[bit ? p16 : 65536 - p16];
      pr.update(bit);
    }
    if (stats) {
      stats->class_bits[labels[i]] += cb;
      ++stats->class_bytes[labels[i]];
    }
    if (costs) (*costs)[i] = cb;
  }
  enc.flush();
  if (diagnostics) *diagnostics = pr.diagnostics();
  return out;
}

std::vector<u8> decode(const u8* p, const u8* end, u64 size, const Config& cfg, const std::vector<u8>* expect) {
  Decoder dec(p, end);
  Predictor pr(cfg, size);
  std::vector<u8> out;
  out.reserve(size);
  for (u64 i = 0; i < size; ++i) {
    u32 c = 0;
    for (int j = 0; j < 8; ++j) {
      const int bit = dec.decode(pr.p());
      pr.update(bit);
      c = (c << 1) | u32(bit);
    }
    if (expect && (*expect)[i] != c) {
      std::fprintf(stderr, "verify: mismatch at byte %llu\n", static_cast<unsigned long long>(i));
      std::exit(2);
    }
    out.push_back(u8(c));
  }
  return out;
}

void put32(std::vector<u8>& v, u32 x) {
  for (int i = 0; i < 4; ++i) v.push_back(u8(x >> (8 * i)));
}
u32 get32(const u8* p) { return u32(p[0]) | u32(p[1]) << 8 | u32(p[2]) << 16 | u32(p[3]) << 24; }

std::vector<u8> make_header(u64 size, const Config& cfg, u64 stream_size = 0, u64 list_size = 0) {
  std::vector<u8> h(kMagic, kMagic + 4);
  auto putf = [&h](float f) {
    u32 x;
    std::memcpy(&x, &f, 4);
    put32(h, x);
  };
  put32(h, u32(size));
  put32(h, u32(size >> 32));
  put32(h, cfg.pack_flags());
  put32(h, u32(cfg.mem_bits));
  putf(cfg.lr);
  putf(cfg.lr2);
  put32(h, u32(cfg.nn.kind));
  put32(h, u32(cfg.nn.hidden));
  put32(h, u32(cfg.nn.layers) | u32(cfg.nn.contexts) << 8 | u32(cfg.nn.topic & 255) << 16 |
               u32(cfg.nn.chrono ? 1 : 0) << 24);
  put32(h, u32(cfg.nn.chunk) | u32(cfg.nn.delta) << 16);
  putf(cfg.nn.lr);
  putf(cfg.nn.lr_emb);
  putf(cfg.nn.lr_out);
  if (cfg.extended()) {
    const TreeConfig& t = cfg.tree_cfg;
    put32(h, u32(stream_size));
    put32(h, u32(stream_size >> 32));
    put32(h, u32(list_size));
    put32(h, u32(t.mem_mb));
    put32(h, u32(t.count_limit) | u32(t.beta_limit) << 16);
    put32(h, u32(t.max_depth) | u32(t.kt) << 8 | u32(t.grow) << 16 | u32(t.window_bits) << 24);
    put32(h, u32(cfg.dict.order) | u32(cfg.dict.min_count) << 8);
    put32(h, u32(cfg.dict.max_words));
    putf(t.lr);
    putf(t.lr2);
  }
  return h;
}
constexpr std::size_t kHeaderSize = 56;
constexpr std::size_t kTreeHeaderSize = 40;  // follows when the configuration uses tree components
std::size_t header_size(const Config& cfg) { return kHeaderSize + (cfg.extended() ? kTreeHeaderSize : 0); }

Config read_header(const u8* p) {
  auto getf = [](const u8* q) {
    const u32 x = get32(q);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
  };
  Config cfg;
  cfg.unpack_flags(get32(p + 12));
  cfg.mem_bits = int(get32(p + 16));
  cfg.lr = getf(p + 20);
  cfg.lr2 = getf(p + 24);
  cfg.nn.kind = int(get32(p + 28));
  cfg.nn.hidden = int(get32(p + 32));
  const u32 packed = get32(p + 36);
  cfg.nn.layers = int(packed & 255u);
  cfg.nn.contexts = int((packed >> 8) & 255u);
  cfg.nn.topic = int((packed >> 16) & 255u);
  cfg.nn.chrono = (packed >> 24) & 1u;
  const u32 chunk = get32(p + 40);
  cfg.nn.chunk = int(chunk & 0xffffu);
  cfg.nn.delta = int(chunk >> 16);
  cfg.nn.lr = getf(p + 44);
  cfg.nn.lr_emb = getf(p + 48);
  cfg.nn.lr_out = getf(p + 52);
  if (cfg.extended()) {
    const u8* q = p + kHeaderSize;
    TreeConfig& t = cfg.tree_cfg;
    t.mem_mb = int(get32(q + 12));
    const u32 limits = get32(q + 16), shape = get32(q + 20), dict = get32(q + 24);
    t.count_limit = int(limits & 0xffffu);
    t.beta_limit = int(limits >> 16);
    t.max_depth = int(shape & 255u);
    t.kt = int((shape >> 8) & 255u);
    t.grow = int((shape >> 16) & 255u);
    t.window_bits = int(shape >> 24);
    cfg.dict.order = WordOrder(std::min(dict & 255u, u32(WordOrder::kNone)));
    cfg.dict.min_count = int(dict >> 8);
    cfg.dict.max_words = int(get32(q + 28));
    t.lr = getf(q + 32);
    t.lr2 = getf(q + 36);
  }
  return cfg;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void print_report(const Stats& s, double total_bits, u64 total_bytes, double list_bits) {
  std::printf("%-16s %12s %7s %12s %7s %7s\n", "class", "bytes", "bytes%", "compressed", "comp%", "bpc");
  for (int c = 0; c < kNumClasses; ++c) {
    if (!s.class_bytes[c]) continue;
    std::printf("%-16s %12llu %6.2f%% %12.0f %6.2f%% %7.3f\n", class_name(c),
                static_cast<unsigned long long>(s.class_bytes[c]), 100.0 * s.class_bytes[c] / total_bytes,
                s.class_bits[c] / 8, 100.0 * s.class_bits[c] / total_bits, s.class_bits[c] / s.class_bytes[c]);
  }
  if (list_bits > 0)
    std::printf("%-16s %12s %7s %12.0f %6.2f%%\n", "word list", "-", "-", list_bits / 8, 100.0 * list_bits / total_bits);
}

int cmd_eval(const std::string& path, const Options& o) {
  const auto in = read_file(path, o.limit);
  const auto labels = compute_labels(in);
  Stats stats;
  std::vector<float> costs;
  if (!o.costs.empty()) costs.resize(in.size());
  const auto t0 = std::chrono::steady_clock::now();
  std::string diagnostics;
  TreeCoded tree;
  TreeCosts acct;
  if (o.cfg.engine == kTreeEngine) {
    acct.labels = labels.data();
    acct.class_bits = stats.class_bits;
    acct.class_bytes = stats.class_bytes;
    acct.costs = costs.empty() ? nullptr : costs.data();
    tree = tree_encode(in, o.cfg, &acct);
    diagnostics = "tree engine: " + std::to_string(tree.words) + " words, word list " +
                  std::to_string(tree.list_size) + " bytes, " + tree.stats;
  } else {
    tree.coded = encode(in, o.cfg, labels.data(), &stats, o.costs.empty() ? nullptr : &costs, &diagnostics);
  }
  const std::vector<u8>& coded = tree.coded;
  const double secs = seconds_since(t0);
  const std::size_t size = coded.size() + header_size(o.cfg);
  double total_bits = acct.list_bits;
  for (double b : stats.class_bits) total_bits += b;
  const std::string tag = o.tag.empty() ? o.cfg.describe() : o.tag;
  std::printf("%s | %s | %llu -> %zu bytes | %.4f bpc | %.1f s\n", tag.c_str(), path.c_str(),
              static_cast<unsigned long long>(in.size()), size, 8.0 * size / in.size(), secs);
  if (!diagnostics.empty()) std::printf("%s\n", diagnostics.c_str());
  if (o.report) print_report(stats, total_bits, in.size(), acct.list_bits);
  if (!o.csv.empty()) {
    std::FILE* f = std::fopen(o.csv.c_str(), "a");
    if (f) {
      for (int c = 0; c < kNumClasses; ++c)
        std::fprintf(f, "%s,%s,%s,%llu,%.1f\n", tag.c_str(), path.c_str(), class_name(c),
                     static_cast<unsigned long long>(stats.class_bytes[c]), stats.class_bits[c]);
      if (acct.list_bits > 0) std::fprintf(f, "%s,%s,word-list,0,%.1f\n", tag.c_str(), path.c_str(), acct.list_bits);
      std::fprintf(f, "%s,%s,total,%llu,%.1f\n", tag.c_str(), path.c_str(), static_cast<unsigned long long>(in.size()),
                   8.0 * size);
      std::fclose(f);
    }
  }
  if (!o.costs.empty()) write_file(o.costs, reinterpret_cast<const u8*>(costs.data()), costs.size() * sizeof(float));
  if (o.verify) {
    const auto t1 = std::chrono::steady_clock::now();
    if (o.cfg.engine == kTreeEngine) {
      std::vector<u8> back;
      if (!tree_decode(coded.data(), coded.data() + coded.size(), in.size(), tree.stream_size, tree.list_size, o.cfg,
                       back) ||
          back != in) {
        std::fprintf(stderr, "verify: the tree engine did not restore the input\n");
        std::exit(2);
      }
    } else {
      decode(coded.data(), coded.data() + coded.size(), in.size(), o.cfg, &in);
    }
    std::printf("verify: ok (%.1f s)\n", seconds_since(t1));
  }
  return 0;
}

int cmd_compress(const std::string& src, const std::string& dst, const Options& o) {
  const auto in = read_file(src, o.limit);
  std::vector<u8> out;
  if (o.cfg.engine == kTreeEngine) {
    const TreeCoded t = tree_encode(in, o.cfg, nullptr);
    out = make_header(in.size(), o.cfg, t.stream_size, t.list_size);
    out.insert(out.end(), t.coded.begin(), t.coded.end());
  } else {
    out = make_header(in.size(), o.cfg);
    const auto coded = encode(in, o.cfg, nullptr, nullptr, nullptr);
    out.insert(out.end(), coded.begin(), coded.end());
  }
  write_file(dst, out.data(), out.size());
  std::printf("%s: %zu -> %zu bytes (%.4f bpc)\n", o.cfg.describe().c_str(), in.size(), out.size(),
              8.0 * out.size() / std::max<std::size_t>(in.size(), 1));
  return 0;
}

int cmd_decompress(const std::string& src, const std::string& dst) {
  const auto in = read_file(src);
  Config probe;
  if (in.size() >= kHeaderSize) probe.unpack_flags(get32(&in[12]));
  const std::size_t hs = header_size(probe);
  if (in.size() < hs || std::memcmp(in.data(), kMagic, 4) != 0) {
    std::fprintf(stderr, "%s: not a cmprz archive\n", src.c_str());
    return 1;
  }
  const u64 size = u64(get32(&in[4])) | u64(get32(&in[8])) << 32;
  const Config cfg = read_header(in.data());
  std::vector<u8> out;
  if (cfg.engine == kTreeEngine) {
    const u8* q = in.data() + kHeaderSize;
    const u64 stream_size = u64(get32(q)) | u64(get32(q + 4)) << 32, list_size = get32(q + 8);
    if (!tree_decode(in.data() + hs, in.data() + in.size(), size, stream_size, list_size, cfg, out)) {
      std::fprintf(stderr, "%s: corrupt archive\n", src.c_str());
      return 1;
    }
  } else {
    out = decode(in.data() + hs, in.data() + in.size(), size, cfg, nullptr);
  }
  write_file(dst, out.data(), out.size());
  return 0;
}

// Copies the whole <page> elements that start inside [offset, offset + length).
int cmd_slice(const std::string& src, const std::string& dst, u64 offset, u64 length) {
  const auto in = read_file(src);
  const std::string pat = "\n  <page>";
  auto find = [&](u64 from) {
    auto it = std::search(in.begin() + std::ptrdiff_t(std::min<u64>(from, in.size())), in.end(), pat.begin(), pat.end());
    return u64(it - in.begin());
  };
  const u64 start = find(offset) + 1;
  u64 end = start, next = find(start);
  while (next < in.size() && next < offset + length) {
    end = next + 1;
    next = find(next + 1);
  }
  if (start >= in.size() || end <= start) {
    std::fprintf(stderr, "no complete pages in range\n");
    return 1;
  }
  write_file(dst, in.data() + start, end - start);
  std::printf("%s: bytes %llu..%llu (%llu bytes)\n", dst.c_str(), static_cast<unsigned long long>(start),
              static_cast<unsigned long long>(end), static_cast<unsigned long long>(end - start));
  return 0;
}

// Prints text with a class letter under each byte, to check the parser by eye.
int cmd_labels(const std::string& src, u64 offset, u64 length) {
  const auto in = read_file(src, offset + length);
  const auto labels = compute_labels(in);
  std::string text, marks;
  auto flush = [&] {
    std::printf("%s\n%s\n", text.c_str(), marks.c_str());
    text.clear();
    marks.clear();
  };
  for (u64 i = offset; i < in.size(); ++i) {
    const u8 c = in[i];
    if (c == '\n' || text.size() >= 100) flush();
    if (c == '\n') continue;
    text.push_back(c >= 32 && c < 127 ? char(c) : '.');
    marks.push_back(char('a' + labels[i]));
  }
  flush();
  for (int c = 0; c < kNumClasses; ++c) std::printf("%c=%s ", 'a' + c, class_name(c));
  std::printf("\n");
  return 0;
}

// Writes <prefix>.main plus one stream per metadata field (or <prefix>.meta
// with --single), after checking that joining them restores the input.
int cmd_split(const std::string& src, const std::string& prefix, const Options& o) {
  const auto in = read_file(src, o.limit);
  SplitStreams s;
  std::string error;
  if (!split_metadata(in, o.single, s, error)) {
    std::fprintf(stderr, "split failed: %s\n", error.c_str());
    return 1;
  }
  if (join_metadata(s, o.single) != in) {
    std::fprintf(stderr, "split failed: join does not restore the input\n");
    return 1;
  }
  write_file(prefix + ".main", s.main.data(), s.main.size());
  std::printf("%s.main: %zu bytes\n", prefix.c_str(), s.main.size());
  for (const auto& [name, data] : s.fields) {
    write_file(prefix + "." + name, data.data(), data.size());
    std::printf("%s.%s: %zu bytes\n", prefix.c_str(), name.c_str(), data.size());
  }
  std::printf("join verified\n");
  return 0;
}

// Groups similar pages; the original order is restored by sorting on page id,
// which is checked before writing.
int cmd_reorder(const std::string& src, const std::string& dst, const Options& o) {
  const auto in = read_file(src, o.limit);
  std::vector<u8> out, back;
  std::string error;
  if (!reorder_pages(in, o.key, out, error) || !restore_pages(out, back, error)) {
    std::fprintf(stderr, "reorder failed: %s\n", error.c_str());
    return 1;
  }
  if (back != in) {
    std::fprintf(stderr, "reorder failed: sorting by page id does not restore the input\n");
    return 1;
  }
  write_file(dst, out.data(), out.size());
  std::printf("%s: pages grouped by %s, restore verified\n", dst.c_str(), o.key.c_str());
  return 0;
}

void usage() {
  std::puts(
      "usage:\n"
      "  cmprz e <file> [options]             evaluate: size, speed, per-class cost\n"
      "  cmprz c <in> <out> [options]         compress\n"
      "  cmprz d <in> <out>                   decompress\n"
      "  cmprz slice <in> <out> <offset> <length>   whole pages from a byte range\n"
      "  cmprz split <in> <prefix> [--single]       metadata into side streams (join verified)\n"
      "  cmprz reorder <in> <out> [--key=category|template|title]  group similar pages (restore verified)\n"
      "  cmprz labels <file> <offset> <length>      show parser classes\n"
      "options:\n"
      "  --engine=hash|tree  hash: hashed contexts (default). tree: the 2020 engine, a context tree with\n"
      "                     CTW, a match tree and a word dictionary (--tree-depth --tree-mem --tree-kt\n"
      "                     --tree-beta --tree-limit --tree-grow --tree-window --tree-lr --tree-lr2\n"
      "                     --dict=agglo|bisect|freq|alpha|suffix|random|none --dict-words --dict-min)\n"
      "  --mode-mix[=1|2] --mode-apm --mode-ctx --ref --numeric   experiment flags (tree engine: the first two)\n"
      "  --tree --bst-match  hash engine: context tree (CTW) inputs; match tree input\n"
      "  --mode-null        control: mode features get a constant mode\n"
      "  --hist --sparse    bit-history state maps; sparse contexts\n"
      "  --nn=mlp|gru|hgru|delta|induct  online neural predictor (--nn-hidden --nn-layers --nn-chunk --nn-lr\n"
      "                     --nn-lr-emb --nn-lr-out --nn-contexts --nn-topic --nn-chrono --nn-delta)\n"
      "  --nn-gate --nn-lsh  neural gate mixer; contexts from hashed network state\n"
      "  --mem=N (log2 buckets, default 22) --lr=F --lr2=F\n"
      "  --report --verify --limit=N --csv=FILE --costs=FILE --tag=NAME");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    usage();
    return 1;
  }
  const std::string cmd = argv[1];
  std::vector<std::string> pos;
  Options o;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.rfind("--", 0) == 0) {
      if (!parse_option(a, o)) {
        std::fprintf(stderr, "unknown option %s\n", a.c_str());
        return 1;
      }
    } else {
      pos.push_back(a);
    }
  }
  if (const std::string err = check_options(o); !err.empty()) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  if (cmd == "e" && pos.size() == 1) return cmd_eval(pos[0], o);
  if (cmd == "c" && pos.size() == 2) return cmd_compress(pos[0], pos[1], o);
  if (cmd == "d" && pos.size() == 2) return cmd_decompress(pos[0], pos[1]);
  if (cmd == "slice" && pos.size() == 4)
    return cmd_slice(pos[0], pos[1], std::strtoull(pos[2].c_str(), nullptr, 10), std::strtoull(pos[3].c_str(), nullptr, 10));
  if (cmd == "split" && pos.size() == 2) return cmd_split(pos[0], pos[1], o);
  if (cmd == "reorder" && pos.size() == 2) return cmd_reorder(pos[0], pos[1], o);
  if (cmd == "labels" && pos.size() == 3)
    return cmd_labels(pos[0], std::strtoull(pos[1].c_str(), nullptr, 10), std::strtoull(pos[2].c_str(), nullptr, 10));
  usage();
  return 1;
}
