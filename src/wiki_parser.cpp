#include "wiki_parser.h"

#include <cstring>

#include "core.h"

namespace cz {
namespace {

constexpr const char* kClassNames[kNumClasses] = {
    "xml-markup",    "meta-title",     "meta-id",        "meta-timestamp", "meta-user",  "meta-comment",
    "prose",         "heading",        "redirect",       "ref-citation",
    "link-target",   "link-anchor",    "category",       "image",          "interlanguage",
    "template-name", "template-param", "template-value",
    "table",         "external-link",  "html-tag",       "html-comment",   "math",       "entity",
    "prose-digits"};

bool is_alpha(u8 c) { return (c | 32) >= 'a' && (c | 32) <= 'z'; }
bool is_digit(u8 c) { return c >= '0' && c <= '9'; }
u8 lower(u8 c) { return (c >= 'A' && c <= 'Z') ? u8(c + 32) : c; }

bool iequals(const char* a, const char* b) {
  for (; *a && *b; ++a, ++b)
    if (lower(u8(*a)) != lower(u8(*b))) return false;
  return *a == *b;
}

// Interlanguage prefixes look like "de", "sco" or "zh-min-nan".
bool is_lang_code(const char* s, int n) {
  int i = 0;
  while (i < n && s[i] >= 'a' && s[i] <= 'z') ++i;
  if (i < 2 || i > 3) return false;
  while (i < n) {
    if (s[i] != '-') return false;
    const int start = ++i;
    while (i < n && s[i] >= 'a' && s[i] <= 'z') ++i;
    if (i == start) return false;
  }
  return true;
}

}  // namespace

const char* class_name(int cls) { return kClassNames[cls]; }

void WikiParser::update(u8 c) {
  if (labels_) labels_[pos_] = mode_;
  if (in_text_) text_byte(c); else xml_byte(c);
  ++pos_;
  mode_ = compute_mode();
  compute_ref();
}

void WikiParser::relabel(int n, Mode m) {
  if (!labels_) return;
  for (int k = 0; k < n && u64(k) <= pos_; ++k) labels_[pos_ - k] = m;
}

void WikiParser::relabel_range(u64 start, u64 end, Mode m) {
  if (!labels_) return;
  for (u64 i = start; i < end && i <= pos_; ++i) labels_[i] = m;
}

bool WikiParser::ends_with(const char* s) const {
  const int n = int(std::strlen(s));
  for (int k = 0; k < n; ++k)
    if (back(k) != u8(s[n - 1 - k])) return false;
  return true;
}

// ---- XML level ----

void WikiParser::begin_tag() {
  in_tag_ = true;
  taglen_ = 0;
  tag_close_ = tag_named_ = false;
  prev_tag_char_ = 0;
}

void WikiParser::xml_byte(u8 c) {
  if (in_tag_) {
    if (c == '>') {
      in_tag_ = false;
      finish_tag(prev_tag_char_ == '/');
      return;
    }
    if (c == '/' && taglen_ == 0 && !tag_named_) tag_close_ = true;
    else if (c == ' ' || c == '/' || c == '\t' || c == '\n') tag_named_ = taglen_ > 0;
    else if (!tag_named_ && taglen_ < 15) tag_[taglen_++] = char(c);
    prev_tag_char_ = c;
    return;
  }
  if (c == '<') {
    if (field_ != kFieldNone) {
      field_ = kFieldNone;
      relabel(1, kXml);
    }
    begin_tag();
  }
}

void WikiParser::finish_tag(bool self_close) {
  tag_[taglen_] = 0;
  auto is = [this](const char* s) { return std::strcmp(tag_, s) == 0; };
  if (tag_close_) {
    if (is("revision")) in_rev_ = false;
    else if (is("contributor")) in_contrib_ = false;
    else if (is("page")) in_rev_ = in_contrib_ = false;
    return;
  }
  if (self_close) return;
  if (is("page")) {
    in_rev_ = in_contrib_ = false;
    return;
  }
  if (is("revision")) { in_rev_ = true; return; }
  if (is("contributor")) { in_contrib_ = true; return; }
  if (is("mediawiki") || is("siteinfo") || is("namespaces")) return;
  if (is("text")) {
    in_text_ = true;
    begin_text();
    return;
  }
  Field f = kFieldOther;
  if (is("title")) f = kFieldTitle;
  else if (is("id")) f = in_contrib_ ? kFieldContribId : (in_rev_ ? kFieldRevId : kFieldPageId);
  else if (is("timestamp")) f = kFieldTimestamp;
  else if (is("username") || is("ip")) f = kFieldUser;
  else if (is("comment")) f = kFieldComment;
  field_ = f;
  ++ref_id_;
}

// ---- wikitext level ----

void WikiParser::begin_text() {
  col_ = text_pos_ = 0;
  heading_ = redirect_ = false;
  depth_ = table_depth_ = 0;
  pend_open_ = pend_close_ = 0;
  ext_probe_ = ent_len_ = -1;
  ent_amp_ = in_htag_ = in_math_ = in_ref_ = in_hcomment_ = false;
  std::memset(ring_, '\n', sizeof(ring_));
}

void WikiParser::text_byte(u8 c) {
  if (c == '<') {  // a raw '<' never occurs in escaped text, so it starts </text>
    in_text_ = false;
    relabel(1, kXml);
    begin_tag();
    return;
  }
  rpos_ = (rpos_ + 1) & 7;
  ring_[rpos_] = c;
  const int col = col_;
  col_ = c == '\n' ? 0 : col_ + 1;
  if (text_pos_ < 9) {
    redir_[text_pos_] = char(lower(c));
    if (text_pos_ == 8 && std::memcmp(redir_, "#redirect", 9) == 0) {
      redirect_ = true;
      relabel(9, kRedirect);
    }
  }
  ++text_pos_;

  if (in_hcomment_) {
    if (ends_with("--&gt;")) in_hcomment_ = false;
    return;
  }
  if (ent_len_ >= 0) {
    if (c == ';' && ent_len_ > 0) {
      finish_entity();
      return;
    }
    if ((is_alpha(c) || is_digit(c) || c == '#') && ent_len_ < 10) {
      ent_[ent_len_++] = char(c);
      return;
    }
    ent_len_ = -1;
    ent_amp_ = false;
  }
  if (c == '&') {
    ent_len_ = 0;
    return;
  }
  if (in_htag_ && htag_byte(c)) return;
  if (in_math_) return;
  wiki_byte(c, col);
}

void WikiParser::finish_entity() {
  ent_[ent_len_] = 0;
  const bool second = ent_amp_;  // e.g. the "nbsp;" of "&amp;nbsp;"
  const int n = second ? ent_len_ + 1 : ent_len_ + 2;
  ent_len_ = -1;
  ent_amp_ = false;
  const bool plain = !in_math_ && !in_htag_;
  if (second) {
    if (plain) relabel(n, kEntity);
    return;
  }
  if (std::strcmp(ent_, "lt") == 0) {
    in_htag_ = true;
    htag_close_ = htag_named_ = false;
    htaglen_ = 0;
    htag_start_ = pos_ - 3;
    relabel(n, in_math_ ? kMath : kHtmlTag);
    return;
  }
  if (std::strcmp(ent_, "gt") == 0 && in_htag_) {
    finish_htag();
    relabel(n, kHtmlTag);
    return;
  }
  if (std::strcmp(ent_, "amp") == 0) {
    ent_amp_ = true;
    ent_len_ = 0;
  }
  if (plain) relabel(n, kEntity);
}

bool WikiParser::htag_byte(u8 c) {
  if (htaglen_ == 0 && !htag_named_) {
    if (c == '/' && !htag_close_) {
      htag_close_ = true;
      return true;
    }
    if (c == '!' && !htag_close_ && !in_math_) {
      in_htag_ = false;
      in_hcomment_ = true;
      relabel_range(htag_start_, pos_ + 1, kHtmlComment);
      return true;
    }
    if (!is_alpha(c) || (in_math_ && !htag_close_)) {  // a literal '<', not a tag
      in_htag_ = false;
      relabel_range(htag_start_, pos_, in_math_ ? kMath : kEntity);
      return false;
    }
  }
  if (!htag_named_) {
    if ((is_alpha(c) || is_digit(c)) && htaglen_ < 11) htag_[htaglen_++] = char(lower(c));
    else htag_named_ = true;
  }
  return true;
}

void WikiParser::finish_htag() {
  htag_[htaglen_] = 0;
  in_htag_ = false;
  const bool self_close = back(4) == '/';  // the byte before "&gt;"
  if (std::strcmp(htag_, "math") == 0) {
    in_math_ = !htag_close_;
  } else if (std::strcmp(htag_, "ref") == 0) {
    if (htag_close_) in_ref_ = false;
    else if (!self_close) in_ref_ = true;
  }
}

void WikiParser::push(FrameKind kind) {
  if (depth_ >= 12) return;
  Frame& f = st_[depth_++];
  f = Frame{};
  f.kind = kind;
  f.ns = kind == kFrameLink ? kNsPending : kNsNone;
}

void WikiParser::detect_namespace(Frame& f) {
  f.prefix[f.plen] = 0;
  if (iequals(f.prefix, "category")) f.ns = kNsCategory;
  else if (iequals(f.prefix, "image")) f.ns = kNsImage;
  else if (is_lang_code(f.prefix, f.plen)) f.ns = kNsInterlang;
  else {
    f.ns = kNsOther;
    return;
  }
  relabel(f.plen + 3, f.ns == kNsCategory ? kCategory : f.ns == kNsImage ? kImage : kInterlang);
  if (f.ns == kNsInterlang) ++ref_id_;
}

void WikiParser::wiki_byte(u8 c, int col) {
  const u8 prev = back(1);
  const u8 po = pend_open_, pc = pend_close_;
  pend_open_ = pend_close_ = 0;

  if (ext_probe_ >= 0) {  // "[http..." starts an external link
    if (c != '[' && ext_probe_ < 4) {
      ext_buf_[ext_probe_++] = char(lower(c));
      if (ext_probe_ == 4) {
        if (!std::memcmp(ext_buf_, "http", 4) || !std::memcmp(ext_buf_, "ftp:", 4) ||
            !std::memcmp(ext_buf_, "mail", 4) || !std::memcmp(ext_buf_, "news", 4)) {
          push(kFrameExt);
          relabel(5, kExtLink);
        }
        ext_probe_ = -1;
      }
    } else {
      ext_probe_ = -1;
    }
  }

  Frame* top = depth_ ? &st_[depth_ - 1] : nullptr;
  if (top && top->kind == kFrameLink && top->part == 0 && top->ns == kNsPending) {
    if (c == ':' && top->plen > 0) detect_namespace(*top);
    else if (c == '|' || c == ']' || c == ':' || top->plen >= 11) top->ns = kNsNone;
    else top->prefix[top->plen++] = char(c);
  }

  switch (c) {
    case '[':
      if (po == '[') {
        push(kFrameLink);
        relabel(2, kLinkTarget);
        ext_probe_ = -1;
      } else {
        pend_open_ = '[';
        ext_probe_ = 0;
      }
      break;
    case ']':
      if (top && top->kind == kFrameLink) {
        if (pc == ']') pop(); else pend_close_ = ']';
      } else if (top && top->kind == kFrameExt) {
        pop();
      }
      break;
    case '{':
      if (po == '{') {
        push(kFrameTemplate);
        relabel(2, kTemplateName);
      } else {
        pend_open_ = '{';
      }
      break;
    case '}':
      if (prev == '|' && col == 1 && table_depth_ > 0) {
        --table_depth_;
        relabel(2, kTable);
      } else if (top && top->kind == kFrameTemplate) {
        if (pc == '}') pop(); else pend_close_ = '}';
      }
      break;
    case '|':
      if (po == '{' && col == 1) {
        ++table_depth_;
        relabel(2, kTable);
      } else if (top && top->kind == kFrameLink) {
        top->part = 1;
      } else if (top && top->kind == kFrameTemplate) {
        top->part = 1;
        top->param_hash = 0;
      }
      break;
    case '=':
      if (col == 0) {
        heading_ = true;
        relabel(1, kHeading);
      } else if (top && top->kind == kFrameTemplate && top->part == 1) {
        top->part = 2;
        ++ref_id_;
      }
      break;
    case '\n':
      heading_ = false;
      while (depth_ > 0 && st_[depth_ - 1].kind != kFrameTemplate) pop();  // links end at line ends
      if (prev == '\n') depth_ = 0;  // a blank line ends runaway templates
      break;
    default:
      break;
  }

  top = depth_ ? &st_[depth_ - 1] : nullptr;
  if (top && top->kind == kFrameTemplate && c != ' ' && c != '\n' && c != '|' && c != '{' && c != '=') {
    if (top->part == 0) top->name_hash = hcombine(top->name_hash, lower(c));
    else if (top->part == 1) top->param_hash = hcombine(top->param_hash, lower(c));
  }
}

Mode WikiParser::compute_mode() const {
  if (!in_text_) {
    if (in_tag_) return kXml;
    switch (field_) {
      case kFieldTitle: return kTitle;
      case kFieldPageId:
      case kFieldRevId:
      case kFieldContribId: return kId;
      case kFieldTimestamp: return kTimestamp;
      case kFieldUser: return kUser;
      case kFieldComment: return kComment;
      default: return kXml;
    }
  }
  if (in_hcomment_) return kHtmlComment;
  if (in_htag_) return in_math_ ? kMath : kHtmlTag;
  if (in_math_) return kMath;
  if (ent_len_ >= 0) return kEntity;
  if (depth_ > 0) {
    const Frame& f = st_[depth_ - 1];
    if (f.kind == kFrameLink) {
      if (f.ns == kNsCategory) return kCategory;
      if (f.ns == kNsImage) return kImage;
      if (f.ns == kNsInterlang) return kInterlang;
      return f.part ? kLinkAnchor : kLinkTarget;
    }
    if (f.kind == kFrameTemplate) return f.part == 0 ? kTemplateName : f.part == 1 ? kTemplateParam : kTemplateValue;
    return kExtLink;
  }
  if (redirect_) return kRedirect;
  if (heading_) return kHeading;
  if (table_depth_ > 0) return kTable;
  if (in_ref_) return kRef;
  return kProse;
}

void WikiParser::compute_ref() {
  ref_kind_ = kRefNone;
  ref_key_ = 0;
  if (!in_text_) {
    if (in_tag_) return;
    switch (field_) {
      case kFieldTitle: ref_kind_ = kRefTitle; break;
      case kFieldPageId: ref_kind_ = kRefPageId; break;
      case kFieldRevId: ref_kind_ = kRefRevId; break;
      case kFieldTimestamp: ref_kind_ = kRefTimestamp; break;
      case kFieldUser: ref_kind_ = kRefUser; break;
      case kFieldContribId: ref_kind_ = kRefContribId; break;
      case kFieldComment: ref_kind_ = kRefComment; break;
      default: break;
    }
    return;
  }
  if (in_hcomment_ || in_htag_ || in_math_ || depth_ == 0) return;
  const Frame& f = st_[depth_ - 1];
  if (f.kind == kFrameLink && f.ns == kNsInterlang) {
    ref_kind_ = kRefInterlang;
  } else if (f.kind == kFrameTemplate && f.part == 2) {
    ref_kind_ = kRefTemplateValue;
    ref_key_ = hcombine(f.name_hash, f.param_hash);
  }
}

}  // namespace cz
