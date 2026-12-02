#pragma once
// Article reordering. Page ids in the dump increase strictly, so any order of
// whole pages can be undone by sorting on <id>: grouping similar articles
// costs nothing to transmit.
#include <string>
#include <vector>

#include "core.h"

namespace cz {

// Keys: "category" (first category link), "template" (first template name),
// "title". Redirects are grouped first; pages without a key keep their order
// after the keyed ones. The file header and the last (possibly truncated)
// page stay in place.
bool reorder_pages(const std::vector<u8>& in, const std::string& key, std::vector<u8>& out, std::string& error);
// Restores the original order by sorting pages on their id.
bool restore_pages(const std::vector<u8>& in, std::vector<u8>& out, std::string& error);

}  // namespace cz
