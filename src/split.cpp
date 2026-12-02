#include "split.h"

#include <cstring>

namespace cz {
namespace {

constexpr const char* kFields[] = {"title", "id", "timestamp", "username", "ip", "comment"};
constexpr int kNumFields = int(sizeof(kFields) / sizeof(kFields[0]));

// If `data[pos]` starts a bare opening tag of a metadata field such as
// "<title>", returns the field index and sets `gt` to the position of '>'.
int field_at(const std::vector<u8>& data, std::size_t pos, std::size_t& gt) {
  const std::size_t start = pos + 1;
  std::size_t i = start;
  while (i < data.size() && data[i] != '>' && data[i] != ' ' && data[i] != '/' && i - start < 16) ++i;
  if (i >= data.size() || data[i] != '>') return -1;
  const std::size_t len = i - start;
  for (int f = 0; f < kNumFields; ++f)
    if (std::strlen(kFields[f]) == len && std::memcmp(&data[start], kFields[f], len) == 0) {
      gt = i;
      return f;
    }
  return -1;
}

}  // namespace

bool split_metadata(const std::vector<u8>& in, bool single, SplitStreams& out, std::string& error) {
  out.main.clear();
  out.main.reserve(in.size());
  out.fields.clear();
  if (single) {
    out.fields.push_back({"meta", {}});
  } else {
    for (const char* f : kFields) out.fields.push_back({f, {}});
  }
  std::size_t i = 0;
  while (i < in.size()) {
    std::size_t gt = 0;
    const int f = in[i] == '<' ? field_at(in, i, gt) : -1;
    if (f < 0) {
      out.main.push_back(in[i++]);
      continue;
    }
    out.main.insert(out.main.end(), in.begin() + std::ptrdiff_t(i), in.begin() + std::ptrdiff_t(gt + 1));
    std::size_t end = gt + 1;
    while (end < in.size() && in[end] != '<') ++end;  // raw '<' only starts tags
    auto& stream = out.fields[single ? 0 : std::size_t(f)].second;
    for (std::size_t k = gt + 1; k < end; ++k) {
      if (in[k] == 1) {
        error = "a metadata value contains byte 0x01, which is used to escape newlines";
        return false;
      }
      stream.push_back(in[k] == '\n' ? u8(1) : in[k]);
    }
    stream.push_back('\n');
    i = end;
  }
  return true;
}

std::vector<u8> join_metadata(const SplitStreams& s, bool single) {
  std::vector<u8> out;
  out.reserve(s.main.size() * 2);
  std::vector<std::size_t> pos(s.fields.size(), 0);
  const auto& m = s.main;
  std::size_t i = 0;
  while (i < m.size()) {
    std::size_t gt = 0;
    const int f = m[i] == '<' ? field_at(m, i, gt) : -1;
    if (f < 0) {
      out.push_back(m[i++]);
      continue;
    }
    out.insert(out.end(), m.begin() + std::ptrdiff_t(i), m.begin() + std::ptrdiff_t(gt + 1));
    const std::size_t which = single ? 0 : std::size_t(f);
    const auto& stream = s.fields[which].second;
    std::size_t& p = pos[which];
    while (p < stream.size() && stream[p] != '\n') {
      out.push_back(stream[p] == 1 ? u8('\n') : stream[p]);
      ++p;
    }
    ++p;
    i = gt + 1;
  }
  return out;
}

}  // namespace cz
