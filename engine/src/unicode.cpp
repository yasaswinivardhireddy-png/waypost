#include "waypost/unicode.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <vector>

namespace waypost {
namespace {

struct FlagRange {
  uint32_t first, last;
  uint16_t flags;
};
struct Fold {
  uint32_t cp;
  uint8_t n;
  uint32_t out[4];
};
struct Lower {
  uint32_t cp, lower;
};

#include "unicode_data.inc"

constexpr uint32_t kMaxCodePoint = 0x10FFFF;
constexpr uint32_t kHangulFirst = 0xAC00, kHangulLast = 0xD7A3;

// Two-stage table: a page index per 256 code points, then the flags. Identical pages are shared.
class FlagTable {
 public:
  FlagTable() {
    std::vector<uint16_t> flat(kMaxCodePoint + 1, 0);
    for (const FlagRange& r : kFlagRanges) std::fill(flat.begin() + r.first, flat.begin() + r.last + 1, r.flags);
    for (size_t page = 0; page < page_of_.size(); ++page) {
      const auto* begin = flat.data() + page * 256;
      size_t known = 0;
      while (known < cells_.size() / 256 && !std::equal(begin, begin + 256, cells_.data() + known * 256)) ++known;
      if (known == cells_.size() / 256) cells_.insert(cells_.end(), begin, begin + 256);
      page_of_[page] = static_cast<uint16_t>(known);
    }
  }
  uint16_t operator[](uint32_t cp) const { return cells_[size_t{page_of_[cp >> 8]} * 256 + (cp & 255)]; }

 private:
  std::array<uint16_t, (kMaxCodePoint >> 8) + 1> page_of_{};
  std::vector<uint16_t> cells_;
};

template <class Row, size_t N>
const Row& find_row(const Row (&rows)[N], uint32_t cp) {
  return *std::lower_bound(std::begin(rows), std::end(rows), cp, [](const Row& r, uint32_t c) { return r.cp < c; });
}

}  // namespace

uint32_t decode_utf8(std::string_view s, size_t& i) {
  const auto byte = [&](size_t at) { return static_cast<uint8_t>(s[at]); };
  const uint8_t lead = byte(i++);
  if (lead < 0x80) return lead;
  const int extra = lead >= 0xF0 ? 3 : lead >= 0xE0 ? 2 : 1;
  if (lead < 0xC2 || lead > 0xF4 || i + extra > s.size()) return kReplacement;
  uint32_t cp = lead & (0x3F >> extra);
  for (int j = 0; j < extra; ++j) {
    if ((byte(i + j) & 0xC0) != 0x80) return kReplacement;
    cp = cp << 6 | (byte(i + j) & 0x3F);
  }
  const bool overlong = (extra == 2 && cp < 0x800) || (extra == 3 && cp < 0x10000);
  if (overlong || cp > kMaxCodePoint || (cp >= 0xD800 && cp < 0xE000)) return kReplacement;
  i += extra;
  return cp;
}

void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += {static_cast<char>(0xC0 | cp >> 6), static_cast<char>(0x80 | (cp & 0x3F))};
  } else if (cp < 0x10000) {
    out += {static_cast<char>(0xE0 | cp >> 12), static_cast<char>(0x80 | (cp >> 6 & 0x3F)),
            static_cast<char>(0x80 | (cp & 0x3F))};
  } else {
    out += {static_cast<char>(0xF0 | cp >> 18), static_cast<char>(0x80 | (cp >> 12 & 0x3F)),
            static_cast<char>(0x80 | (cp >> 6 & 0x3F)), static_cast<char>(0x80 | (cp & 0x3F))};
  }
}

uint16_t char_flags(uint32_t cp) {
  static const FlagTable table;
  return cp <= kMaxCodePoint ? table[cp] : uint16_t{kDrop};
}

uint32_t to_lower(uint32_t cp) {
  if (cp < 0x80) return cp >= 'A' && cp <= 'Z' ? cp + 32 : cp;
  return char_flags(cp) & kLowers ? find_row(kLowerRows, cp).lower : cp;
}

int fold(uint32_t cp, uint32_t out[4]) {
  if (cp >= kHangulFirst && cp <= kHangulLast) {  // Unicode 3.12: syllables decompose arithmetically.
    const uint32_t s = cp - kHangulFirst, tail = s % 28;
    out[0] = 0x1100 + s / 588;
    out[1] = 0x1161 + s % 588 / 28;
    out[2] = 0x11A7 + tail;
    return tail ? 3 : 2;
  }
  if (!(char_flags(cp) & kFolds)) {
    out[0] = cp;
    return 1;
  }
  const Fold& row = find_row(kFoldRows, cp);
  std::copy_n(row.out, row.n, out);
  return row.n;
}

}  // namespace waypost
