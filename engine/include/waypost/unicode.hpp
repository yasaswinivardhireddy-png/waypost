#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace waypost {

enum CharFlag : uint16_t {
  // WordPiece classes, taken from Hugging Face's BERT tokenizer.
  kSpace = 1 << 0,
  kDrop = 1 << 1,   // control characters and nonspacing marks
  kPunct = 1 << 2,  // a word of its own
  kCjk = 1 << 3,    // a word of its own
  // Word-break classes for the search analyzer (UAX #29).
  kLetter = 1 << 4,
  kDigit = 1 << 5,
  kExtend = 1 << 6,
  kIdeograph = 1 << 7,
  kKatakana = 1 << 8,
  // Has an entry in the folding or lower-casing table.
  kFolds = 1 << 9,
  kLowers = 1 << 10,
};

inline constexpr uint32_t kReplacement = 0xFFFD;

// Reads one code point and advances i. Each malformed byte reads as U+FFFD.
uint32_t decode_utf8(std::string_view s, size_t& i);
void append_utf8(std::string& out, uint32_t cp);

uint16_t char_flags(uint32_t cp);
uint32_t to_lower(uint32_t cp);

// Lower-cases and strips accents ("É" -> "e"). Writes at most 4 code points and returns how many.
int fold(uint32_t cp, uint32_t out[4]);

}  // namespace waypost
