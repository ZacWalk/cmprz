#include "reorder.h"

#include <algorithm>
#include <cctype>
#include <cstring>

namespace cz {
namespace {

struct Span {
  std::size_t begin, end;
};

// Splits the dump into a header, whole pages, and a tail starting at the last
// page, which may be cut off by the fixed file size and so stays in place.
void split_pages(const std::vector<u8>& in, std::size_t& header_end, std::vector<Span>& pages, std::size_t& tail) {
  static const char kPat[] = "\n  <page>";
  std::vector<std::size_t> starts;
  if (in.size() >= 8 && std::memcmp(in.data(), "  <page>", 8) == 0) starts.push_back(0);
  for (auto it = in.begin();;) {
    it = std::search(it, in.end(), kPat, kPat + sizeof(kPat) - 1);
    if (it == in.end()) break;
    starts.push_back(std::size_t(it - in.begin()) + 1);
    ++it;
  }
  pages.clear();
  if (starts.empty()) {
    header_end = tail = in.size();
    return;
  }
  header_end = starts.front();
  for (std::size_t i = 0; i + 1 < starts.size(); ++i) pages.push_back({starts[i], starts[i + 1]});
  tail = starts.back();
}

// Lowercased text after the first `open` in the page, up to a stop character.
std::string find_after(const std::vector<u8>& in, Span s, const char* open, const char* stops, std::size_t max_len) {
  const auto b = in.begin() + std::ptrdiff_t(s.begin), e = in.begin() + std::ptrdiff_t(s.end);
  auto it = std::search(b, e, open, open + std::strlen(open));
  if (it == e) return {};
  it += std::ptrdiff_t(std::strlen(open));
  std::string out;
  for (; it != e && !std::strchr(stops, *it) && out.size() < max_len; ++it) out.push_back(char(std::tolower(*it)));
  return out;
}

bool is_redirect(const std::vector<u8>& in, Span s) {
  static const char kText[] = "<text xml:space=\"preserve\">";
  const auto b = in.begin() + std::ptrdiff_t(s.begin), e = in.begin() + std::ptrdiff_t(s.end);
  auto it = std::search(b, e, kText, kText + sizeof(kText) - 1);
  if (e - it < std::ptrdiff_t(sizeof(kText) - 1 + 9)) return false;
  it += sizeof(kText) - 1;
  static const char kRedirect[] = "#redirect";
  for (int i = 0; i < 9; ++i, ++it)
    if (std::tolower(*it) != kRedirect[i]) return false;
  return true;
}

}  // namespace

bool reorder_pages(const std::vector<u8>& in, const std::string& key, std::vector<u8>& out, std::string& error) {
  std::size_t header_end = 0, tail = 0;
  std::vector<Span> pages;
  split_pages(in, header_end, pages, tail);
  struct Item {
    int group;
    std::string key;
    std::size_t index;
  };
  std::vector<Item> items;
  items.reserve(pages.size());
  for (std::size_t i = 0; i < pages.size(); ++i) {
    const Span s = pages[i];
    if (is_redirect(in, s)) {
      items.push_back({0, find_after(in, s, "[[", "]|\n", 200), i});
      continue;
    }
    std::string k;
    if (key == "category") k = find_after(in, s, "[[Category:", "]|\n", 200);
    else if (key == "template") k = find_after(in, s, "{{", "}|\n", 100);
    else if (key == "title") k = find_after(in, s, "<title>", "<", 300);
    else {
      error = "unknown key " + key;
      return false;
    }
    items.push_back({k.empty() ? 2 : 1, std::move(k), i});
  }
  std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
    return a.group != b.group ? a.group < b.group : a.key < b.key;
  });
  out.assign(in.begin(), in.begin() + std::ptrdiff_t(header_end));
  for (const Item& it : items)
    out.insert(out.end(), in.begin() + std::ptrdiff_t(pages[it.index].begin), in.begin() + std::ptrdiff_t(pages[it.index].end));
  out.insert(out.end(), in.begin() + std::ptrdiff_t(tail), in.end());
  return true;
}

bool restore_pages(const std::vector<u8>& in, std::vector<u8>& out, std::string& error) {
  std::size_t header_end = 0, tail = 0;
  std::vector<Span> pages;
  split_pages(in, header_end, pages, tail);
  std::vector<std::pair<unsigned long long, std::size_t>> ids;
  ids.reserve(pages.size());
  for (std::size_t i = 0; i < pages.size(); ++i) {
    const std::string id = find_after(in, pages[i], "<id>", "<", 20);
    if (id.empty()) {
      error = "page without id";
      return false;
    }
    ids.push_back({std::strtoull(id.c_str(), nullptr, 10), i});
  }
  std::stable_sort(ids.begin(), ids.end());
  out.assign(in.begin(), in.begin() + std::ptrdiff_t(header_end));
  for (const auto& [id, index] : ids)
    out.insert(out.end(), in.begin() + std::ptrdiff_t(pages[index].begin), in.begin() + std::ptrdiff_t(pages[index].end));
  out.insert(out.end(), in.begin() + std::ptrdiff_t(tail), in.end());
  return true;
}

}  // namespace cz
