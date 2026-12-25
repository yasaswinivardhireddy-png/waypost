#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "waypost/common.hpp"

namespace waypost {

struct Bm25 {
  float k1 = 0.9f, b = 0.4f;  // The values used for published BEIR results.
};

struct SearchStats {
  uint64_t matched = 0;  // Postings in the lists of the query's terms.
  uint64_t read = 0;     // Postings that were decoded.
};

struct TermScore {
  std::string term;
  float score = 0;
};

// An inverted index with BM25 ranking.
//
// Postings are cut into blocks of 128, delta-coded and bit-packed for SIMD decoding. Search works on windows of 2048
// documents. It first adds up, for every window, the highest score each query term can contribute there. It then scores
// the most promising windows first and stops at the first one that cannot reach the current top k, as in Block-Max
// Pruning (Mallia, Suel and Tonellotto, SIGIR 2024). The results are exactly those of scoring everything.
class InvertedIndex {
 public:
  static constexpr uint32_t kBlock = 128;
  static constexpr uint32_t kWindow = 2048;

  static InvertedIndex build(const TextBatch& documents, Bm25 parameters, unsigned threads);
  static InvertedIndex load(const std::string& path);
  void save(const std::string& path) const;

  // The k best documents with ids in [low, high), best first.
  std::vector<Hit> search(std::string_view query, size_t k, uint32_t low = 0, uint32_t high = UINT32_MAX,
                          SearchStats* stats = nullptr) const;
  // The same result by scoring every matching document. The reference for tests and benchmarks.
  std::vector<Hit> search_exhaustive(std::string_view query, size_t k, uint32_t low = 0, uint32_t high = UINT32_MAX,
                                     SearchStats* stats = nullptr) const;
  // Scores of the given documents, 0 for those without any query term.
  void score(std::string_view query, const uint32_t* documents, size_t n, float* out) const;
  // How much each query term contributes to a document's score.
  std::vector<TermScore> explain(std::string_view query, uint32_t document) const;

  uint32_t documents() const { return static_cast<uint32_t>(lengths_.size()); }
  size_t terms() const { return terms_.size(); }
  uint64_t postings() const { return postings_; }
  size_t bytes() const;

 private:
  struct Term {
    uint64_t data = 0;         // First byte of the postings.
    uint32_t first_block = 0;  // Index into blocks_.
    uint32_t documents = 0;
    float max_score = 0;      // Before the inverse document frequency.
    uint32_t window_row = 0;  // Long lists only: row in window_max_.
  };
  struct Block {
    uint32_t last = 0;    // Last document in the block.
    uint32_t offset = 0;  // Bytes from the start of the term's postings.
    uint8_t id_bits = 0, tf_bits = 0;
    uint8_t count = 0;  // Postings in the block; 0 stands for a full, bit-packed block.
    uint8_t unused = 0;
  };
  struct QueryTerm {
    uint32_t term = 0;
    float weight = 0;  // Inverse document frequency times the number of occurrences in the query.
  };
  class List;

  void encode(const std::vector<uint32_t>& ids, const std::vector<uint32_t>& tfs, Term& term, std::vector<Block>& blocks,
              std::vector<uint8_t>& data) const;
  void add_window_maxima(unsigned threads);
  void finish_loading();
  int64_t find(std::string_view term) const;
  std::string_view term_text(size_t i) const {
    return std::string_view(term_bytes_).substr(term_offsets_[i], term_offsets_[i + 1] - term_offsets_[i]);
  }
  std::vector<QueryTerm> parse(std::string_view query) const;
  float idf(uint32_t documents_with_term) const;
  float saturation(uint32_t tf, uint32_t document) const { return static_cast<float>(tf) / (static_cast<float>(tf) + norms_[document]); }
  size_t windows() const { return (lengths_.size() + kWindow - 1) / kWindow; }

  Bm25 parameters_;
  std::vector<uint32_t> lengths_;  // Terms per document.
  std::vector<float> norms_;       // k1 * (1 - b + b * length / average length)
  std::string term_bytes_;         // Dictionary, sorted.
  std::vector<uint32_t> term_offsets_;
  std::vector<Term> terms_;
  std::vector<Block> blocks_;
  std::vector<uint8_t> data_;
  std::vector<uint8_t> window_max_;  // Long lists: the highest score in each window, in 255ths of the term's highest.
  std::vector<uint32_t> slots_;  // Open-addressing hash table over the dictionary; term index + 1.
  uint64_t postings_ = 0;
};

}  // namespace waypost
