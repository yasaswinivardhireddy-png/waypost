#include "waypost/analyzer.hpp"

#include <algorithm>
#include <array>
#include <iterator>

#include "waypost/unicode.hpp"

namespace waypost {
namespace {

class Porter {
 public:
  explicit Porter(std::string& b) : b_(b), k_(static_cast<int>(b.size()) - 1) {}

  void run() {
    if (k_ <= 1) return;
    plurals_and_participles();
    if (k_ > 0) {
      if (ends("y") && vowel_in_stem()) b_[k_] = 'i';
      double_suffixes();
      ic_full_ness();
      ant_ence();
      final_e_and_l();
    }
    b_.resize(k_ + 1);
  }

 private:
  bool consonant(int i) const {
    switch (b_[i]) {
      case 'a': case 'e': case 'i': case 'o': case 'u': return false;
      case 'y': return i == 0 || !consonant(i - 1);
      default: return true;
    }
  }
  // Number of vowel-consonant sequences in b[0..j], called m in the paper.
  int measure() const {
    int n = 0, i = 0;
    while (i <= j_ && consonant(i)) ++i;
    while (true) {
      while (i <= j_ && !consonant(i)) ++i;
      if (i > j_) return n;
      ++n;
      while (i <= j_ && consonant(i)) ++i;
    }
  }
  bool vowel_in_stem() const {
    for (int i = 0; i <= j_; ++i)
      if (!consonant(i)) return true;
    return false;
  }
  bool double_consonant(int i) const { return i >= 1 && b_[i] == b_[i - 1] && consonant(i); }
  bool cvc(int i) const {
    if (i < 2 || !consonant(i) || consonant(i - 1) || !consonant(i - 2)) return false;
    return b_[i] != 'w' && b_[i] != 'x' && b_[i] != 'y';
  }
  bool ends(std::string_view s) {
    const int n = static_cast<int>(s.size());
    if (n > k_ + 1 || std::string_view(b_).substr(k_ - n + 1, n) != s) return false;
    j_ = k_ - n;
    return true;
  }
  void set_to(std::string_view s) {
    b_.resize(j_ + 1);
    b_ += s;
    k_ = j_ + static_cast<int>(s.size());
  }
  // Applies the first rule whose suffix matches. The replacement needs m > 0.
  template <size_t N>
  void apply(const std::pair<std::string_view, std::string_view> (&rules)[N]) {
    for (const auto& [suffix, replacement] : rules) {
      if (!ends(suffix)) continue;
      if (measure() > 0) set_to(replacement);
      return;
    }
  }

  void plurals_and_participles() {
    if (b_[k_] == 's') {
      if (ends("sses")) k_ -= 2;
      else if (ends("ies")) set_to("i");
      else if (b_[k_ - 1] != 's') --k_;
    }
    if (ends("eed")) {
      if (measure() > 0) --k_;
    } else if ((ends("ed") || ends("ing")) && vowel_in_stem()) {
      k_ = j_;
      if (ends("at")) set_to("ate");
      else if (ends("bl")) set_to("ble");
      else if (ends("iz")) set_to("ize");
      else if (double_consonant(k_)) {
        if (b_[k_] != 'l' && b_[k_] != 's' && b_[k_] != 'z') --k_;
      } else if (measure() == 1 && cvc(k_)) set_to("e");
    }
  }
  void double_suffixes() {
    static constexpr std::pair<std::string_view, std::string_view> kRules[] = {
        {"ational", "ate"}, {"tional", "tion"}, {"enci", "ence"},   {"anci", "ance"},   {"izer", "ize"},
        {"bli", "ble"},     {"alli", "al"},     {"entli", "ent"},   {"eli", "e"},       {"ousli", "ous"},
        {"ization", "ize"}, {"ation", "ate"},   {"ator", "ate"},    {"alism", "al"},    {"iveness", "ive"},
        {"fulness", "ful"}, {"ousness", "ous"}, {"aliti", "al"},    {"iviti", "ive"},   {"biliti", "ble"},
        {"logi", "log"}};
    apply(kRules);
  }
  void ic_full_ness() {
    static constexpr std::pair<std::string_view, std::string_view> kRules[] = {
        {"icate", "ic"}, {"ative", ""}, {"alize", "al"}, {"iciti", "ic"}, {"ical", "ic"}, {"ful", ""}, {"ness", ""}};
    apply(kRules);
  }
  void ant_ence() {
    static constexpr std::string_view kSuffixes[] = {"al",   "ance", "ence", "er",  "ic",  "able", "ible", "ant", "ement", "ment",
                                                     "ent",  "ion",  "ou",   "ism", "ate", "iti",  "ous",  "ive", "ize"};
    for (std::string_view s : kSuffixes) {
      if (!ends(s)) continue;
      if (s == "ion" && !(j_ >= 0 && (b_[j_] == 's' || b_[j_] == 't'))) return;
      if (measure() > 1) k_ = j_;
      return;
    }
  }
  void final_e_and_l() {
    j_ = k_;
    if (b_[k_] == 'e') {
      const int m = measure();
      if (m > 1 || (m == 1 && !cvc(k_ - 1))) --k_;
    }
    if (b_[k_] == 'l' && double_consonant(k_) && measure() > 1) --k_;
  }

  std::string& b_;
  int k_;      // Last byte of the word.
  int j_ = 0;  // Last byte of the stem, set by ends().
};

enum class Break : uint8_t { kOther, kLetter, kDigit, kKatakana, kUnderscore, kExtend, kIdeograph, kMidLetter, kMidNumber, kMidBoth };

Break break_class(uint32_t cp) {
  switch (cp) {
    case '\'': case '.': case 0x2018: case 0x2019: case 0x2024: case 0xFE52: case 0xFF07: case 0xFF0E: return Break::kMidBoth;
    case ':': case 0xB7: case 0x387: case 0x5F4: case 0x2027: case 0xFE13: case 0xFE55: case 0xFF1A: return Break::kMidLetter;
    case ',': case ';': case 0x37E: case 0x589: case 0x60C: case 0x60D: case 0x66C: case 0x7F8: case 0x2044: case 0xFE10:
    case 0xFE14: case 0xFE50: case 0xFE54: case 0xFF0C: case 0xFF1B: return Break::kMidNumber;
    case '_': case 0x203F: case 0x2040: case 0x2054: case 0xFE33: case 0xFE34: case 0xFE4D: case 0xFE4E: case 0xFE4F: case 0xFF3F:
      return Break::kUnderscore;
    default: break;
  }
  const uint16_t f = char_flags(cp);
  if (f & kLetter) return Break::kLetter;
  if (f & kDigit) return Break::kDigit;
  if (f & kExtend) return Break::kExtend;
  if (f & kIdeograph) return Break::kIdeograph;
  if (f & kKatakana) return Break::kKatakana;
  return Break::kOther;
}

bool joins(Break a, Break b) {
  const auto word = [](Break c) { return c == Break::kLetter || c == Break::kDigit; };
  if (word(a) && word(b)) return true;
  if (b == Break::kUnderscore) return word(a) || a == Break::kKatakana || a == Break::kUnderscore;
  if (a == Break::kUnderscore) return word(b) || b == Break::kKatakana;
  return a == Break::kKatakana && b == Break::kKatakana;
}

// Lucene's default English stopwords, sorted.
constexpr std::string_view kStopwords[] = {"a",    "an",   "and",  "are",  "as",    "at",   "be",    "but",   "by",   "for", "if",
                                           "in",   "into", "is",   "it",   "no",    "not",  "of",    "on",    "or",   "such", "that",
                                           "the",  "their", "then", "there", "these", "they", "this", "to",    "was",  "will", "with"};

constexpr int kMaxWordLength = 255;

}  // namespace

void porter_stem(std::string& word) { Porter(word).run(); }

bool Analyzer::next_word(std::string_view text, size_t& i) {
  while (i < text.size()) {
    const uint32_t first = decode_utf8(text, i);
    Break previous = break_class(first);
    if (previous == Break::kOther || previous == Break::kExtend || previous >= Break::kMidLetter) continue;
    word_.clear();
    append_utf8(word_, first);
    if (previous == Break::kIdeograph) return true;
    bool has_word_char = previous != Break::kUnderscore;
    for (int length = 1; i < text.size() && length < kMaxWordLength; ++length) {
      size_t next = i;
      const uint32_t cp = decode_utf8(text, next);
      const Break c = break_class(cp);
      if (c != Break::kExtend) {
        if (joins(previous, c)) {
          previous = c;
          has_word_char |= c != Break::kUnderscore;
        } else {
          // "3.14", "node.js" and "can't" stay whole: the mark joins when both sides are of the same kind.
          const bool letters = previous == Break::kLetter && (c == Break::kMidLetter || c == Break::kMidBoth);
          const bool digits = previous == Break::kDigit && (c == Break::kMidNumber || c == Break::kMidBoth);
          if (!letters && !digits) break;
          size_t after = next;
          Break following = Break::kOther;
          while (after < text.size() && (following = break_class(decode_utf8(text, after))) == Break::kExtend) {
          }
          if (following != previous) break;
        }
      }
      append_utf8(word_, cp);
      i = next;
    }
    if (has_word_char) return true;
  }
  return false;
}

bool Analyzer::normalize() {
  for (std::string_view possessive : {"'s", "'S", "\xE2\x80\x99s", "\xE2\x80\x99S", "\xEF\xBC\x87s", "\xEF\xBC\x87S"}) {
    if (word_.size() > possessive.size() && std::string_view(word_).ends_with(possessive)) {
      word_.resize(word_.size() - possessive.size());
      break;
    }
  }
  if (std::all_of(word_.begin(), word_.end(), [](char c) { return static_cast<uint8_t>(c) < 0x80; })) {
    for (char& c : word_) c = static_cast<char>(to_lower(static_cast<uint8_t>(c)));
  } else {
    std::string lower;
    for (size_t i = 0; i < word_.size();) append_utf8(lower, to_lower(decode_utf8(word_, i)));
    word_.swap(lower);
  }
  if (std::binary_search(std::begin(kStopwords), std::end(kStopwords), std::string_view(word_))) return false;
  porter_stem(word_);
  return true;
}

std::vector<std::string> Analyzer::terms(std::string_view text) {
  std::vector<std::string> out;
  analyze(text, [&](std::string_view term) { out.emplace_back(term); });
  return out;
}

}  // namespace waypost
