#include "waypost/wordpiece.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>

#include "waypost/unicode.hpp"

namespace waypost {
namespace {

constexpr int kMaxCharsPerWord = 100;  // Longer words become [UNK], as in BERT.

struct Node {
  std::map<uint8_t, int32_t> children;
  int32_t token = -1;
};

int32_t insert(std::vector<Node>& trie, std::string_view key, int32_t token) {
  int32_t at = 0;
  for (char c : key) {
    const auto [it, added] = trie[at].children.try_emplace(static_cast<uint8_t>(c), static_cast<int32_t>(trie.size()));
    at = it->second;
    if (added) trie.emplace_back();
  }
  if (token >= 0) trie[at].token = token;
  return at;
}

}  // namespace

WordPiece::WordPiece(std::string_view vocabulary) {
  std::vector<Node> trie(1);
  bool has_unknown = false;
  int32_t id = 0;
  for (size_t begin = 0; begin < vocabulary.size(); ++id) {
    size_t end = vocabulary.find('\n', begin);
    if (end == std::string_view::npos) end = vocabulary.size();
    std::string_view token = vocabulary.substr(begin, end - begin);
    if (!token.empty() && token.back() == '\r') token.remove_suffix(1);
    if (token == "[UNK]") {
      unknown_ = id;
      has_unknown = true;
    }
    if (!token.empty()) insert(trie, token, id);
    begin = end + 1;
  }
  vocabulary_size_ = static_cast<size_t>(id);
  if (!has_unknown) throw std::invalid_argument("the vocabulary has no [UNK] token");
  const int32_t suffix_root = insert(trie, "##", -1);

  // Places the trie in a double array, breadth first. Each node takes the first base where all its children fit.
  std::vector<int32_t> state_of(trie.size(), -1), order = {0};
  cells_.assign(512, {});
  state_of[0] = 0;
  cells_[0].parent = 0;
  int32_t first_free = 1;
  for (size_t head = 0; head < order.size(); ++head) {
    const Node& node = trie[order[head]];
    if (node.children.empty()) continue;
    const int32_t lowest = node.children.begin()->first;
    while (cells_[first_free].parent >= 0) {
      if (++first_free + 512 > static_cast<int32_t>(cells_.size())) cells_.resize(cells_.size() * 2);
    }
    for (int32_t base = std::max(1, first_free - lowest);; ++base) {
      if (base + 512 > static_cast<int32_t>(cells_.size())) cells_.resize(cells_.size() * 2);
      const bool fits = std::all_of(node.children.begin(), node.children.end(),
                                    [&](const auto& edge) { return cells_[base + edge.first].parent < 0; });
      if (!fits) continue;
      const int32_t state = state_of[order[head]];
      cells_[state].base = base;
      for (const auto& [byte, next] : node.children) {
        cells_[base + byte].parent = state;
        state_of[next] = base + byte;
        order.push_back(next);
      }
      break;
    }
  }
  suffix_root_ = state_of[suffix_root];

  // Failure links, breadth first from both roots. If "abc" is a dead end after the token "ab", its link leads to the
  // state for "##c" and its pops hold "ab".
  failures_.assign(cells_.size(), {});
  std::vector<int32_t> queue = {0, suffix_root};
  for (size_t head = 0; head < queue.size(); ++head) {
    const int32_t u = queue[head];
    for (const auto& [byte, v] : trie[u].children) {
      if (v == suffix_root) continue;
      Failure& f = failures_[state_of[v]];
      f.pops_begin = static_cast<uint32_t>(pops_.size());
      if (trie[v].token >= 0) {
        f.link = suffix_root_;
        pops_.push_back(trie[v].token);
      } else {
        const Failure& parent = failures_[state_of[u]];
        const auto copy = [&](const Failure& from) {
          for (uint32_t i = from.pops_begin; i < from.pops_end; ++i) pops_.push_back(int32_t{pops_[i]});
        };
        copy(parent);
        int32_t z = parent.link;
        while (z >= 0 && child(z, byte) < 0) {
          copy(failures_[z]);
          z = failures_[z].link;
        }
        if (z >= 0) f.link = child(z, byte);
        else pops_.resize(f.pops_begin);
      }
      f.pops_end = static_cast<uint32_t>(pops_.size());
      queue.push_back(v);
    }
  }
}

// Moves to the next state, emitting the pieces that can no longer grow. False when no segmentation exists.
bool WordPiece::step(int32_t& state, uint8_t byte, std::vector<int32_t>& out) const {
  int32_t next;
  while ((next = child(state, byte)) < 0) {
    const Failure& f = failures_[state];
    if (f.link < 0) return false;
    out.insert(out.end(), pops_.begin() + f.pops_begin, pops_.begin() + f.pops_end);
    state = f.link;
  }
  state = next;
  return true;
}

bool WordPiece::finish(int32_t state, std::vector<int32_t>& out) const {
  while (state != suffix_root_) {
    const Failure& f = failures_[state];
    if (f.link < 0) return false;
    out.insert(out.end(), pops_.begin() + f.pops_begin, pops_.begin() + f.pops_end);
    state = f.link;
  }
  return true;
}

void WordPiece::encode(std::string_view text, size_t max_tokens, std::vector<int32_t>& out) const {
  const size_t limit = out.size() + max_tokens;
  int32_t state = root_;
  size_t word_begin = out.size();
  int chars = 0;  // Characters in the current word.
  bool known = true;

  const auto end_word = [&] {
    if (chars == 0) return;
    if (!known || !finish(state, out)) {
      out.resize(word_begin);
      out.push_back(unknown_);
    }
    state = root_;
    word_begin = out.size();
    chars = 0;
    known = true;
  };
  const auto add_char = [&](uint32_t cp) {
    known = known && ++chars <= kMaxCharsPerWord;
    if (!known) return;
    if (cp < 0x80) {
      known = step(state, static_cast<uint8_t>(cp), out);
      return;
    }
    std::string bytes;
    append_utf8(bytes, cp);
    for (size_t i = 0; known && i < bytes.size(); ++i) known = step(state, static_cast<uint8_t>(bytes[i]), out);
  };

  for (size_t i = 0; i < text.size() && word_begin < limit;) {
    const uint8_t lead = static_cast<uint8_t>(text[i]);
    if (lead < 0x80 && (lead | 32) >= 'a' && (lead | 32) <= 'z') {  // The common case.
      ++i;
      add_char(lead | 32);
      continue;
    }
    const uint32_t cp = decode_utf8(text, i);
    if (cp == kReplacement || cp == 0) continue;
    const uint16_t flags = char_flags(cp);
    if (flags & kDrop) continue;
    if (flags & kSpace) {
      end_word();
      continue;
    }
    if (flags & kCjk) end_word();
    uint32_t folded[4];
    const int n = fold(cp, folded);
    for (int j = 0; j < n; ++j) {
      const bool alone = char_flags(folded[j]) & kPunct;
      if (alone) end_word();
      add_char(folded[j]);
      if (alone) end_word();
    }
    if (flags & kCjk) end_word();
  }
  end_word();
  if (out.size() > limit) out.resize(limit);
}

}  // namespace waypost
