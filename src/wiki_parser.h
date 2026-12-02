#pragma once
// Causal parser for the MediaWiki XML dump. After each byte it reports the
// content mode of the next byte, using only bytes already seen, so the decoder
// can reproduce it exactly.
#include <cstdint>

namespace cz {

enum Mode : std::uint8_t {
  kXml, kTitle, kId, kTimestamp, kUser, kComment,
  kProse, kHeading, kRedirect, kRef,
  kLinkTarget, kLinkAnchor, kCategory, kImage, kInterlang,
  kTemplateName, kTemplateParam, kTemplateValue,
  kTable, kExtLink, kHtmlTag, kHtmlComment, kMath, kEntity,
  kNumModes
};
// Accounting-only class: digits in prose (needs the byte itself, so not causal).
constexpr int kDigits = kNumModes;
constexpr int kNumClasses = kNumModes + 1;
const char* class_name(int cls);

// Field whose earlier values can predict the current one.
enum RefKind : std::uint8_t {
  kRefNone, kRefTitle, kRefPageId, kRefRevId, kRefTimestamp, kRefUser, kRefContribId,
  kRefComment, kRefInterlang, kRefTemplateValue, kNumRefKinds
};

class WikiParser {
 public:
  // With `labels`, the parser also writes a non-causal accounting class per byte,
  // relabelling multi-byte tokens such as "&lt;" once they are recognised.
  explicit WikiParser(std::uint8_t* labels = nullptr) : labels_(labels) {}
  void update(std::uint8_t c);

  Mode mode() const { return mode_; }
  RefKind ref_kind() const { return ref_kind_; }
  std::uint32_t ref_id() const { return ref_id_; }   // changes whenever a new field starts
  std::uint64_t ref_key() const { return ref_key_; } // template name + parameter name

 private:
  enum Field : std::uint8_t { kFieldNone, kFieldTitle, kFieldPageId, kFieldRevId, kFieldTimestamp,
                              kFieldUser, kFieldContribId, kFieldComment, kFieldOther };
  enum FrameKind : std::uint8_t { kFrameLink, kFrameTemplate, kFrameExt };
  enum Ns : std::uint8_t { kNsPending, kNsNone, kNsCategory, kNsImage, kNsInterlang, kNsOther };
  struct Frame {
    std::uint8_t kind = 0, part = 0, ns = 0, plen = 0;
    char prefix[12] = {};
    std::uint64_t name_hash = 0, param_hash = 0;
  };

  void xml_byte(std::uint8_t c);
  void text_byte(std::uint8_t c);
  void wiki_byte(std::uint8_t c, int col);
  bool htag_byte(std::uint8_t c);
  void begin_tag();
  void finish_tag(bool self_close);
  void begin_text();
  void finish_entity();
  void finish_htag();
  void detect_namespace(Frame& f);
  void push(FrameKind kind);
  void pop() { if (depth_ > 0) --depth_; }
  void relabel(int n, Mode m);
  void relabel_range(std::uint64_t start, std::uint64_t end, Mode m);
  std::uint8_t back(int k) const { return ring_[(rpos_ - k) & 7]; }
  bool ends_with(const char* s) const;
  Mode compute_mode() const;
  void compute_ref();

  std::uint8_t* labels_;
  std::uint64_t pos_ = 0;
  Mode mode_ = kXml;
  RefKind ref_kind_ = kRefNone;
  std::uint32_t ref_id_ = 0;
  std::uint64_t ref_key_ = 0;

  // XML level
  bool in_text_ = false, in_tag_ = false, tag_close_ = false, tag_named_ = false;
  char tag_[16] = {};
  int taglen_ = 0;
  std::uint8_t prev_tag_char_ = 0;
  Field field_ = kFieldNone;
  bool in_rev_ = false, in_contrib_ = false;

  // wikitext level
  std::uint8_t ring_[8] = {};
  int rpos_ = 0;
  int col_ = 0, text_pos_ = 0;
  char redir_[9] = {};
  bool heading_ = false, redirect_ = false;
  Frame st_[12];
  int depth_ = 0, table_depth_ = 0;
  std::uint8_t pend_open_ = 0, pend_close_ = 0;
  int ext_probe_ = -1;
  char ext_buf_[4] = {};
  int ent_len_ = -1;  // >= 0 while capturing an entity name after '&'
  char ent_[12] = {};
  bool ent_amp_ = false;  // capturing the entity that follows "&amp;"
  bool in_htag_ = false, htag_close_ = false, htag_named_ = false;
  char htag_[12] = {};
  int htaglen_ = 0;
  std::uint64_t htag_start_ = 0;
  bool in_math_ = false, in_ref_ = false, in_hcomment_ = false;
};

}  // namespace cz
