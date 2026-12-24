#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "waypost/common.hpp"

namespace waypost {

struct HnswOptions {
  uint32_t links = 16;       // Neighbors kept per node and level; the lowest level keeps twice as many.
  uint32_t build_width = 200;  // Candidates examined for each insertion.
  uint64_t seed = 7;
};

// Approximate nearest neighbors over a hierarchical navigable small-world graph (Malkov and Yashunin, 2016).
//
// Vectors are unit length and stored as int8, a quarter of the size of floats. Similarity is the dot product.
class VectorIndex {
 public:
  static VectorIndex build(const float* vectors, size_t n, size_t dimensions, HnswOptions options, unsigned threads);
  static VectorIndex load(const std::string& path);
  void save(const std::string& path) const;

  // The k nearest vectors, best first. A wider search is slower and finds more of the true neighbors.
  std::vector<Hit> search(const float* query, size_t k, size_t width) const;
  // Exact search over ids [low, high). Faster than the graph when the range is small.
  std::vector<Hit> scan(const float* query, size_t k, uint32_t low, uint32_t high) const;
  // Similarity of the query to each of the given vectors.
  void score(const float* query, const uint32_t* ids, size_t n, float* out) const;

  size_t size() const { return size_; }
  size_t dimensions() const { return dimensions_; }
  size_t bytes() const;

 private:
  struct Candidate {
    int32_t similarity;
    uint32_t id;
  };
  class Visited;
  class Builder;

  const int8_t* row(uint32_t id) const { return codes_.data() + size_t{id} * stride_; }
  std::vector<int8_t> encode(const float* query) const;
  void encode_into(const float* v, int8_t* out) const;
  int32_t similarity(const int8_t* a, const int8_t* b) const;
  uint32_t* neighbors(uint32_t id, uint32_t level) { return const_cast<uint32_t*>(std::as_const(*this).neighbors(id, level)); }
  const uint32_t* neighbors(uint32_t id, uint32_t level) const;  // The first element is the number of neighbors.
  Candidate descend(const int8_t* query, Candidate from, uint32_t level) const;
  template <class Lock>
  std::vector<Candidate> explore(const int8_t* query, Candidate from, uint32_t level, size_t width, Visited& visited, Lock&& lock) const;
  Hit to_hit(Candidate c) const { return {c.id, static_cast<float>(c.similarity) * unit_}; }

  size_t size_ = 0, dimensions_ = 0, stride_ = 0;
  uint32_t links_ = 0;
  float scale_ = 1, unit_ = 1;  // code = round(value * scale); similarity = dot * unit.
  uint32_t entry_ = 0, top_level_ = 0;
  std::vector<int8_t> codes_;
  std::vector<uint8_t> levels_;
  std::vector<uint32_t> base_links_;    // Level 0: 1 + 2 * links entries per node.
  std::vector<uint64_t> upper_begin_;   // Where the node's higher levels start in upper_links_.
  std::vector<uint32_t> upper_links_;   // Higher levels: 1 + links entries per node and level.
  mutable Pool<Visited> pool_;
};

}  // namespace waypost
