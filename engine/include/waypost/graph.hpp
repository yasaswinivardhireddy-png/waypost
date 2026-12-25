#pragma once

#include <cstdint>
#include <vector>

#include "waypost/common.hpp"

namespace waypost {

// A weighted, undirected graph in compressed sparse row form, for ranking nodes by random walks.
class Graph {
 public:
  Graph(uint32_t nodes, size_t edges, const uint32_t* from, const uint32_t* to, const float* weights);

  struct Walk {
    float restart = 0.15f;     // Chance of returning to a seed at each step.
    float tolerance = 1e-6f;   // Probability left unassigned per unit of node degree. Smaller is slower and more exact.
  };

  // Personalized PageRank from weighted seeds: the k most visited nodes with ids in [low, high), best first.
  //
  // Uses forward push (Andersen, Chung and Lang, 2006), which only touches nodes near the seeds. Its cost depends on
  // the tolerance and not on the size of the graph.
  std::vector<Hit> personalized(const uint32_t* seeds, const float* seed_weights, size_t n, Walk walk, size_t k, uint32_t low,
                                uint32_t high, uint64_t* pushes = nullptr) const;

  // PageRank over the whole graph by power iteration. With seeds, the exact answer that personalized() approximates.
  std::vector<double> pagerank(const std::vector<double>& restart_distribution, double restart, int iterations) const;

  uint32_t nodes() const { return static_cast<uint32_t>(offsets_.size() - 1); }
  size_t edges() const { return targets_.size(); }

 private:
  struct Scratch;
  std::vector<uint64_t> offsets_;
  std::vector<uint32_t> targets_;
  std::vector<float> weights_;
  std::vector<double> degrees_;  // Total weight of a node's edges.
  mutable Pool<Scratch> pool_;
};

}  // namespace waypost
