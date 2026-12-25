#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define WP_API __declspec(dllexport)
#else
#define WP_API __attribute__((visibility("default")))
#endif

// The C interface used from Python. Strings are UTF-8. A batch of n strings is one buffer plus n + 1 offsets.
// Functions that can fail return NULL or -1, and wp_last_error() then describes the problem on that thread.
#ifdef __cplusplus
extern "C" {
#endif

WP_API const char* wp_last_error(void);

// Tokenizer: writes up to max_tokens ids per text into ids[n * max_tokens]. Unused entries are left as they were.
WP_API void* wp_tokenizer_new(const char* vocabulary, size_t length);
WP_API void wp_tokenizer_free(void* tokenizer);
WP_API int wp_tokenizer_encode(const void* tokenizer, const char* bytes, const uint64_t* offsets, size_t n, size_t max_tokens,
                               unsigned threads, int32_t* ids, int32_t* lengths);

// Index terms of a text, separated by newlines. Returns the length needed; writes at most capacity bytes.
WP_API int64_t wp_analyze(const char* text, size_t length, char* out, size_t capacity);

WP_API void* wp_index_build(const char* bytes, const uint64_t* offsets, size_t n, float k1, float b, unsigned threads);
WP_API void* wp_index_load(const char* path);
WP_API int wp_index_save(const void* index, const char* path);
WP_API void wp_index_free(void* index);
// documents, terms, postings, bytes in memory
WP_API void wp_index_stats(const void* index, uint64_t out[4]);
// Runs n queries. Query i fills ids[i * k ...] and scores[i * k ...], and counts[i] says how many were found.
// read[i] is the number of postings decoded. exhaustive != 0 scores every match, for comparison.
WP_API int wp_index_search(const void* index, const char* bytes, const uint64_t* offsets, size_t n, size_t k, uint32_t low, uint32_t high,
                           int exhaustive, unsigned threads, uint32_t* ids, float* scores, uint32_t* counts, uint64_t* read);
WP_API int wp_index_score(const void* index, const char* query, size_t length, const uint32_t* ids, size_t n, float* scores);
// "term\tscore\n" for each query term that the index knows. Returns the length needed.
WP_API int64_t wp_index_explain(const void* index, const char* query, size_t length, uint32_t document, char* out, size_t capacity);

WP_API void* wp_vectors_build(const float* vectors, size_t n, size_t dimensions, unsigned links, unsigned build_width, unsigned threads);
WP_API void* wp_vectors_load(const char* path);
WP_API int wp_vectors_save(const void* index, const char* path);
WP_API void wp_vectors_free(void* index);
WP_API void wp_vectors_stats(const void* index, uint64_t out[3]);  // vectors, dimensions, bytes in memory
// width == 0 scans ids [low, high) exactly; otherwise it searches the whole graph with that width.
WP_API int wp_vectors_search(const void* index, const float* queries, size_t n, size_t k, size_t width, uint32_t low, uint32_t high,
                             unsigned threads, uint32_t* ids, float* scores, uint32_t* counts);
WP_API int wp_vectors_score(const void* index, const float* query, const uint32_t* ids, size_t n, float* scores);

WP_API void* wp_graph_new(uint32_t nodes, size_t edges, const uint32_t* from, const uint32_t* to, const float* weights);
WP_API void wp_graph_free(void* graph);
// Personalized PageRank. Returns how many nodes were written.
WP_API int64_t wp_graph_personalized(const void* graph, const uint32_t* seeds, const float* seed_weights, size_t n, float restart,
                                     float tolerance, size_t k, uint32_t low, uint32_t high, uint32_t* ids, float* scores, uint64_t* pushes);
WP_API int wp_graph_pagerank(const void* graph, const double* restart_distribution, double restart, int iterations, double* out);

#ifdef __cplusplus
}
#endif
