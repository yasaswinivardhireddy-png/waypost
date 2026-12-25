#include "waypost/api.h"

#include <cstring>
#include <new>
#include <string>

#include "waypost/analyzer.hpp"
#include "waypost/graph.hpp"
#include "waypost/inverted_index.hpp"
#include "waypost/vector_index.hpp"
#include "waypost/wordpiece.hpp"

using namespace waypost;

namespace {

thread_local std::string last_error;

// Exceptions must not cross the C boundary.
template <class F, class R>
R guarded(R failed, F&& body) {
  try {
    return body();
  } catch (const std::bad_alloc&) {
    last_error = "out of memory";
  } catch (const std::exception& e) {
    last_error = e.what();
  } catch (...) {
    last_error = "unknown error";
  }
  return failed;
}

int64_t copy_out(const std::string& s, char* out, size_t capacity) {
  if (out && capacity) std::memcpy(out, s.data(), std::min(capacity, s.size()));
  return static_cast<int64_t>(s.size());
}

uint32_t write_hits(const std::vector<Hit>& hits, uint32_t* ids, float* scores) {
  for (size_t i = 0; i < hits.size(); ++i) {
    ids[i] = hits[i].id;
    scores[i] = hits[i].score;
  }
  return static_cast<uint32_t>(hits.size());
}

}  // namespace

const char* wp_last_error(void) { return last_error.c_str(); }

void* wp_tokenizer_new(const char* vocabulary, size_t length) {
  return guarded(static_cast<void*>(nullptr), [&]() -> void* { return new WordPiece({vocabulary, length}); });
}
void wp_tokenizer_free(void* tokenizer) { delete static_cast<WordPiece*>(tokenizer); }

int wp_tokenizer_encode(const void* tokenizer, const char* bytes, const uint64_t* offsets, size_t n, size_t max_tokens, unsigned threads,
                        int32_t* ids, int32_t* lengths) {
  return guarded(-1, [&] {
    const TextBatch texts{bytes, offsets, n};
    std::vector<std::vector<int32_t>> buffers(std::max(1u, threads));
    parallel_for(n, threads, [&](size_t i, unsigned worker) {
      std::vector<int32_t>& buffer = buffers[worker];
      buffer.clear();
      static_cast<const WordPiece*>(tokenizer)->encode(texts[i], max_tokens, buffer);
      if (!buffer.empty()) std::memcpy(ids + i * max_tokens, buffer.data(), buffer.size() * sizeof(int32_t));
      lengths[i] = static_cast<int32_t>(buffer.size());
    }, 64);
    return 0;
  });
}

int64_t wp_analyze(const char* text, size_t length, char* out, size_t capacity) {
  return guarded(int64_t{-1}, [&] {
    std::string joined;
    Analyzer().analyze({text, length}, [&](std::string_view term) { (joined += term) += '\n'; });
    return copy_out(joined, out, capacity);
  });
}

void* wp_index_build(const char* bytes, const uint64_t* offsets, size_t n, float k1, float b, unsigned threads) {
  return guarded(static_cast<void*>(nullptr), [&]() -> void* {
    return new InvertedIndex(InvertedIndex::build({bytes, offsets, n}, {k1, b}, threads));
  });
}
void* wp_index_load(const char* path) {
  return guarded(static_cast<void*>(nullptr), [&]() -> void* { return new InvertedIndex(InvertedIndex::load(path)); });
}
int wp_index_save(const void* index, const char* path) {
  return guarded(-1, [&] { return static_cast<const InvertedIndex*>(index)->save(path), 0; });
}
void wp_index_free(void* index) { delete static_cast<InvertedIndex*>(index); }

void wp_index_stats(const void* index, uint64_t out[4]) {
  const auto& i = *static_cast<const InvertedIndex*>(index);
  out[0] = i.documents();
  out[1] = i.terms();
  out[2] = i.postings();
  out[3] = i.bytes();
}

int wp_index_search(const void* index, const char* bytes, const uint64_t* offsets, size_t n, size_t k, uint32_t low, uint32_t high,
                    int exhaustive, unsigned threads, uint32_t* ids, float* scores, uint32_t* counts, uint64_t* read) {
  return guarded(-1, [&] {
    const auto& i = *static_cast<const InvertedIndex*>(index);
    const TextBatch queries{bytes, offsets, n};
    parallel_for(n, threads, [&](size_t q, unsigned) {
      SearchStats stats;
      const auto hits = exhaustive ? i.search_exhaustive(queries[q], k, low, high, &stats) : i.search(queries[q], k, low, high, &stats);
      counts[q] = write_hits(hits, ids + q * k, scores + q * k);
      if (read) read[q] = stats.read;
    });
    return 0;
  });
}

int wp_index_score(const void* index, const char* query, size_t length, const uint32_t* ids, size_t n, float* scores) {
  return guarded(-1, [&] { return static_cast<const InvertedIndex*>(index)->score({query, length}, ids, n, scores), 0; });
}

int64_t wp_index_explain(const void* index, const char* query, size_t length, uint32_t document, char* out, size_t capacity) {
  return guarded(int64_t{-1}, [&] {
    std::string text;
    for (const TermScore& t : static_cast<const InvertedIndex*>(index)->explain({query, length}, document))
      text += t.term + '\t' + std::to_string(t.score) + '\n';
    return copy_out(text, out, capacity);
  });
}

void* wp_vectors_build(const float* vectors, size_t n, size_t dimensions, unsigned links, unsigned build_width, unsigned threads) {
  return guarded(static_cast<void*>(nullptr), [&]() -> void* {
    return new VectorIndex(VectorIndex::build(vectors, n, dimensions, {links, build_width}, threads));
  });
}
void* wp_vectors_load(const char* path) {
  return guarded(static_cast<void*>(nullptr), [&]() -> void* { return new VectorIndex(VectorIndex::load(path)); });
}
int wp_vectors_save(const void* index, const char* path) {
  return guarded(-1, [&] { return static_cast<const VectorIndex*>(index)->save(path), 0; });
}
void wp_vectors_free(void* index) { delete static_cast<VectorIndex*>(index); }

void wp_vectors_stats(const void* index, uint64_t out[3]) {
  const auto& v = *static_cast<const VectorIndex*>(index);
  out[0] = v.size();
  out[1] = v.dimensions();
  out[2] = v.bytes();
}

int wp_vectors_search(const void* index, const float* queries, size_t n, size_t k, size_t width, uint32_t low, uint32_t high, unsigned threads,
                      uint32_t* ids, float* scores, uint32_t* counts) {
  return guarded(-1, [&] {
    const auto& v = *static_cast<const VectorIndex*>(index);
    parallel_for(n, threads, [&](size_t q, unsigned) {
      const float* query = queries + q * v.dimensions();
      counts[q] = write_hits(width ? v.search(query, k, width) : v.scan(query, k, low, high), ids + q * k, scores + q * k);
    });
    return 0;
  });
}

int wp_vectors_score(const void* index, const float* query, const uint32_t* ids, size_t n, float* scores) {
  return guarded(-1, [&] { return static_cast<const VectorIndex*>(index)->score(query, ids, n, scores), 0; });
}

void* wp_graph_new(uint32_t nodes, size_t edges, const uint32_t* from, const uint32_t* to, const float* weights) {
  return guarded(static_cast<void*>(nullptr), [&]() -> void* { return new Graph(nodes, edges, from, to, weights); });
}
void wp_graph_free(void* graph) { delete static_cast<Graph*>(graph); }

int64_t wp_graph_personalized(const void* graph, const uint32_t* seeds, const float* seed_weights, size_t n, float restart, float tolerance,
                              size_t k, uint32_t low, uint32_t high, uint32_t* ids, float* scores, uint64_t* pushes) {
  return guarded(int64_t{-1}, [&] {
    const auto hits = static_cast<const Graph*>(graph)->personalized(seeds, seed_weights, n, {restart, tolerance}, k, low, high, pushes);
    return static_cast<int64_t>(write_hits(hits, ids, scores));
  });
}

int wp_graph_pagerank(const void* graph, const double* restart_distribution, double restart, int iterations, double* out) {
  return guarded(-1, [&] {
    const auto& g = *static_cast<const Graph*>(graph);
    const std::vector<double> rank = g.pagerank({restart_distribution, restart_distribution + g.nodes()}, restart, iterations);
    std::copy(rank.begin(), rank.end(), out);
    return 0;
  });
}
