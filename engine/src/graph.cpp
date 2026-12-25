#include "waypost/graph.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace waypost {

struct Graph::Scratch {
  explicit Scratch(size_t n) : rank(n, 0), residual(n, 0) {}
  std::vector<double> rank, residual;
  std::vector<uint32_t> touched;
};

Graph::Graph(uint32_t nodes, size_t edges, const uint32_t* from, const uint32_t* to, const float* weights) {
  offsets_.assign(size_t{nodes} + 1, 0);
  for (size_t e = 0; e < edges; ++e) {
    if (from[e] >= nodes || to[e] >= nodes) throw std::out_of_range("an edge refers to a node that does not exist");
    if (!(weights[e] > 0) || !std::isfinite(weights[e])) throw std::invalid_argument("edge weights must be positive");
    ++offsets_[from[e] + 1];
    ++offsets_[to[e] + 1];
  }
  std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
  targets_.resize(edges * 2);
  weights_.resize(edges * 2);
  degrees_.assign(nodes, 0);
  std::vector<uint64_t> at(offsets_.begin(), offsets_.end() - 1);
  const auto add = [&](uint32_t a, uint32_t b, float w) {
    targets_[at[a]] = b;
    weights_[at[a]++] = w;
    degrees_[a] += w;
  };
  for (size_t e = 0; e < edges; ++e) {
    add(from[e], to[e], weights[e]);
    add(to[e], from[e], weights[e]);
  }
}

std::vector<Hit> Graph::personalized(const uint32_t* seeds, const float* seed_weights, size_t n, Walk walk, size_t k, uint32_t low, uint32_t high,
                                     uint64_t* pushes) const {
  double total = 0;
  for (size_t i = 0; i < n; ++i) {
    if (seeds[i] >= nodes()) throw std::out_of_range("no such node");
    total += std::max(0.f, seed_weights[i]);
  }
  if (total <= 0) return {};
  const std::shared_ptr<Scratch> s = pool_.take([&] { return std::make_shared<Scratch>(nodes()); });


  const auto add = [&](uint32_t node, double mass) {
    if (s->rank[node] == 0 && s->residual[node] == 0) s->touched.push_back(node);
    s->residual[node] += mass;
  };
  for (size_t i = 0; i < n; ++i)
    if (seed_weights[i] > 0) add(seeds[i], seed_weights[i] / total);

  // Popular tags and people have thousands of edges. Lowering the threshold in stages lets mass collect on such a node
  // before it is pushed, instead of pushing it again for every crumb that arrives.
  uint64_t count = 0;
  for (double threshold = std::max(1e-3, double{walk.tolerance});; threshold = std::max(threshold / 4, double{walk.tolerance})) {
    for (bool active = true; active;) {
      active = false;
      for (size_t i = 0; i < s->touched.size(); ++i) {  // The list grows while the walk spreads.
        const uint32_t u = s->touched[i];
        const double mass = s->residual[u];
        if (mass <= threshold * degrees_[u]) continue;
        active = true;
        ++count;
        s->residual[u] = 0;
        if (degrees_[u] == 0) {  // Nowhere to go.
          s->rank[u] += mass;
          continue;
        }
        s->rank[u] += walk.restart * mass;
        const double share = (1 - walk.restart) * mass / degrees_[u];
        for (uint64_t e = offsets_[u]; e < offsets_[u + 1]; ++e) add(targets_[e], share * weights_[e]);
      }
    }
    if (threshold <= walk.tolerance) break;
  }

  std::vector<Hit> all;
  for (uint32_t node : s->touched) {
    if (node >= low && node < high && s->rank[node] > 0) all.push_back({node, static_cast<float>(s->rank[node])});
    s->rank[node] = s->residual[node] = 0;
  }
  s->touched.clear();
  std::sort(all.begin(), all.end(), better);
  if (all.size() > k) all.resize(k);
  if (pushes) *pushes = count;
  pool_.give(s);
  return all;
}

std::vector<double> Graph::pagerank(const std::vector<double>& start, double restart, int iterations) const {
  if (start.size() != nodes()) throw std::invalid_argument("the restart distribution needs one value per node");
  std::vector<double> rank = start, next(nodes());
  for (int it = 0; it < iterations; ++it) {
    for (uint32_t u = 0; u < nodes(); ++u) next[u] = restart * start[u];
    for (uint32_t u = 0; u < nodes(); ++u) {
      if (rank[u] == 0) continue;
      if (degrees_[u] == 0) {
        next[u] += (1 - restart) * rank[u];
        continue;
      }
      const double share = (1 - restart) * rank[u] / degrees_[u];
      for (uint64_t e = offsets_[u]; e < offsets_[u + 1]; ++e) next[targets_[e]] += share * weights_[e];
    }
    rank.swap(next);
  }
  return rank;
}

}  // namespace waypost
