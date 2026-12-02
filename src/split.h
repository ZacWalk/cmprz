#pragma once
// Lossless separation of the dump's XML metadata (titles, ids, timestamps,
// contributors, comments) into side streams, as the phda9-derived preprocessing
// of past Hutter Prize winners does. Used to compare stream separation with
// in-stream content modes.
#include <string>
#include <vector>

#include "core.h"

namespace cz {

struct SplitStreams {
  std::vector<u8> main;                              // the input with field contents removed
  std::vector<std::pair<std::string, std::vector<u8>>> fields;  // name -> newline-terminated values
};

// With `single`, all fields share one stream in document order.
bool split_metadata(const std::vector<u8>& in, bool single, SplitStreams& out, std::string& error);
std::vector<u8> join_metadata(const SplitStreams& s, bool single);

}  // namespace cz
