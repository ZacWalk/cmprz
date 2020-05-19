// cmprz: a small context-mixing compressor built on trees.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "dictionary.h"
#include "predictor.h"

using namespace cz;

namespace {

constexpr char kMagic[4] = {'C', 'Z', '0', '0'};
constexpr std::size_t kHeaderSize = 24;  // magic, input size, stream size, word list size

std::vector<u8> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(1);
  }
  f.seekg(0, std::ios::end);
  const u64 size = u64(f.tellg());
  f.seekg(0);
  std::vector<u8> data(static_cast<std::size_t>(size));
  f.read(reinterpret_cast<char*>(data.data()), std::streamsize(size));
  return data;
}

void write_file(const std::string& path, const std::vector<u8>& data) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
  if (!f) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(1);
  }
}

void put(std::vector<u8>& v, u64 x, int bytes) {
  for (int i = 0; i < bytes; ++i) v.push_back(u8(x >> (8 * i)));
}
u64 get(const u8* p, int bytes) {
  u64 x = 0;
  for (int i = bytes - 1; i >= 0; --i) x = (x << 8) | p[i];
  return x;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<u8> encode(const std::vector<u8>& stream, std::string& stats) {
  std::vector<u8> out;
  out.reserve(stream.size() / 3 + 64);
  Encoder enc(out);
  Predictor pr(TreeConfig(), stream.size());
  for (const u8 c : stream)
    for (int j = 7; j >= 0; --j) {
      const int bit = (c >> j) & 1;
      enc.encode(bit, pr.p());
      pr.update(bit);
    }
  enc.flush();
  stats = pr.stats();
  return out;
}

std::vector<u8> decode(const u8* p, const u8* end, u64 n) {
  Decoder dec(p, end);
  Predictor pr(TreeConfig(), n);
  std::vector<u8> out;
  out.reserve(std::size_t(n));
  for (u64 i = 0; i < n; ++i) {
    u32 c = 0;
    for (int j = 0; j < 8; ++j) {
      const int bit = dec.decode(pr.p());
      pr.update(bit);
      c = (c << 1) | u32(bit);
    }
    out.push_back(u8(c));
  }
  return out;
}

// The coded stream is the dictionary's word list followed by the input with
// dictionary words replaced by their codes.
int compress(const std::string& src, const std::string& dst) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<u8> in = read_file(src);
  const Dictionary dict = build_dictionary(in, DictConfig());
  std::vector<u8> stream = dict.serialize();
  const u64 list_size = stream.size();
  if (dict.empty()) {
    stream.insert(stream.end(), in.begin(), in.end());
  } else {
    const std::vector<u8> body = dict.transform(in);
    stream.insert(stream.end(), body.begin(), body.end());
  }
  std::vector<u8> out(kMagic, kMagic + 4);
  put(out, in.size(), 8);
  put(out, stream.size(), 8);
  put(out, list_size, 4);
  std::string stats;
  const std::vector<u8> coded = encode(stream, stats);
  out.insert(out.end(), coded.begin(), coded.end());
  write_file(dst, out);
  std::printf("%s: %zu -> %zu bytes (%.4f bpc), %zu words, %s, %.1f s\n", src.c_str(), in.size(), out.size(),
              8.0 * out.size() / std::max<std::size_t>(in.size(), 1), dict.size(), stats.c_str(), seconds_since(t0));
  return 0;
}

int decompress(const std::string& src, const std::string& dst) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<u8> in = read_file(src);
  if (in.size() < kHeaderSize || std::memcmp(in.data(), kMagic, 4) != 0) {
    std::fprintf(stderr, "%s: not a cmprz archive\n", src.c_str());
    return 1;
  }
  const u64 size = get(&in[4], 8), stream_size = get(&in[12], 8), list_size = get(&in[20], 4);
  const std::vector<u8> stream = decode(in.data() + kHeaderSize, in.data() + in.size(), stream_size);
  Dictionary dict;
  std::vector<u8> out;
  out.reserve(std::size_t(size));
  bool ok = list_size <= stream.size() && Dictionary::parse(stream.data(), std::size_t(list_size), dict);
  if (ok && dict.empty()) out.assign(stream.begin() + std::ptrdiff_t(list_size), stream.end());
  else if (ok) ok = dict.restore(stream.data() + list_size, stream.size() - std::size_t(list_size), out);
  if (!ok || out.size() != size) {
    std::fprintf(stderr, "%s: corrupt archive\n", src.c_str());
    return 1;
  }
  write_file(dst, out);
  std::printf("%s: %zu -> %zu bytes, %.1f s\n", src.c_str(), in.size(), out.size(), seconds_since(t0));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cmd = argc == 4 ? argv[1] : "";
  if (cmd == "c") return compress(argv[2], argv[3]);
  if (cmd == "d") return decompress(argv[2], argv[3]);
  std::puts("usage:\n  cmprz c <in> <out>   compress\n  cmprz d <in> <out>   decompress");
  return 1;
}
