#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace waypost {

// BERT's uncased WordPiece tokenizer in linear time.
//
// The usual greedy longest-match search restarts after every piece, so it can read a character many times. This one
// keeps a trie of the vocabulary with failure links, as in Aho-Corasick, and reads each byte once: LinMaxMatch, from
// Song et al., "Fast WordPiece Tokenization" (EMNLP 2021). The output is the same as Hugging Face's.
class WordPiece {
 public:
  explicit WordPiece(std::string_view vocabulary);  // One token per line; the line number is the id.

  // Appends the ids of text without [CLS] and [SEP], stopping once max_tokens have been added.
  void encode(std::string_view text, size_t max_tokens, std::vector<int32_t>& out) const;

  int32_t unknown_id() const { return unknown_; }
  size_t vocabulary_size() const { return vocabulary_size_; }

 private:
  struct Cell {  // Double-array trie: the child of state s on byte c is t = base[s] + c when parent[t] == s.
    int32_t base = 0;
    int32_t parent = -1;
  };
  struct Failure {
    int32_t link = -1;
    uint32_t pops_begin = 0, pops_end = 0;  // Tokens to emit when following the link.
  };

  int32_t child(int32_t state, uint8_t byte) const {
    const int32_t t = cells_[state].base + byte;
    return cells_[t].parent == state ? t : -1;
  }
  bool step(int32_t& state, uint8_t byte, std::vector<int32_t>& out) const;
  bool finish(int32_t state, std::vector<int32_t>& out) const;

  std::vector<Cell> cells_;
  std::vector<Failure> failures_;
  std::vector<int32_t> pops_;
  int32_t root_ = 0, suffix_root_ = -1, unknown_ = 0;
  size_t vocabulary_size_ = 0;
};

}  // namespace waypost
