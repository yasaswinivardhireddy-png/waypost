#include "waypost/inverted_index.hpp"

#include <bit>
#include <cmath>
#include <numeric>

#include "waypost/analyzer.hpp"
#include "waypost/serialize.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif
#if defined(__SSE2__) || defined(_M_X64)
#define WAYPOST_SSE2 1
#endif

namespace waypost {
namespace {

constexpr uint32_t kBlock = InvertedIndex::kBlock;
constexpr uint32_t kWindow = InvertedIndex::kWindow;
constexpr std::string_view kTag = "WPINDEX3";
// Lists up to this length are decoded whole. Longer ones are read window by window.
constexpr uint32_t kShortList = 1024;
// Scores are added up as integers, so a sum never depends on the order in which its terms are read.
constexpr float kFixedPoint = 65536;

// 128 values in 4 interleaved lanes of 32, so that SSE unpacks 4 at a time. Takes 16 * bits bytes.
void pack(const uint32_t* values, uint32_t bits, std::vector<uint8_t>& out) {
  uint32_t words[kBlock] = {};
  for (uint32_t i = 0; i < kBlock && bits; ++i) {
    const uint32_t bit = i / 4 * bits, word = bit / 32 * 4 + i % 4, shift = bit % 32;
    words[word] |= values[i] << shift;
    if (shift + bits > 32) words[word + 4] |= values[i] >> (32 - shift);
  }
  const auto* bytes = reinterpret_cast<const uint8_t*>(words);
  out.insert(out.end(), bytes, bytes + size_t{16} * bits);
}

#if WAYPOST_SSE2
void unpack(const uint8_t* in, uint32_t bits, uint32_t* out) {
  auto* o = reinterpret_cast<__m128i*>(out);
  if (bits == 0) {
    for (int i = 0; i < 32; ++i) _mm_store_si128(o + i, _mm_setzero_si128());
    return;
  }
  const auto* p = reinterpret_cast<const __m128i*>(in);
  const __m128i mask = _mm_set1_epi32(bits == 32 ? -1 : static_cast<int>((1u << bits) - 1));
  __m128i word = _mm_loadu_si128(p);
  uint32_t shift = 0;
  for (int i = 0; i < 32; ++i) {
    __m128i v = _mm_srl_epi32(word, _mm_cvtsi32_si128(static_cast<int>(shift)));
    shift += bits;
    if (shift >= 32 && i < 31) {
      word = _mm_loadu_si128(++p);
      shift -= 32;
      if (shift) v = _mm_or_si128(v, _mm_sll_epi32(word, _mm_cvtsi32_si128(static_cast<int>(bits - shift))));
    }
    _mm_store_si128(o + i, _mm_and_si128(v, mask));
  }
}

void prefix_sum(uint32_t* values, uint32_t start) {
  auto* v = reinterpret_cast<__m128i*>(values);
  __m128i previous = _mm_set1_epi32(static_cast<int>(start));
  for (int i = 0; i < 32; ++i) {
    __m128i x = _mm_load_si128(v + i);
    x = _mm_add_epi32(x, _mm_slli_si128(x, 4));
    x = _mm_add_epi32(_mm_add_epi32(x, _mm_slli_si128(x, 8)), previous);
    previous = _mm_shuffle_epi32(x, 0xFF);
    _mm_store_si128(v + i, x);
  }
}
#else
void unpack(const uint8_t* in, uint32_t bits, uint32_t* out) {
  uint32_t words[kBlock + 4] = {};
  std::memcpy(words, in, size_t{16} * bits);
  const uint32_t mask = bits == 32 ? ~0u : (1u << bits) - 1;
  for (uint32_t i = 0; i < kBlock; ++i) {
    const uint32_t bit = i / 4 * bits, word = bit / 32 * 4 + i % 4, shift = bit % 32;
    uint32_t v = bits ? words[word] >> shift : 0;
    if (shift + bits > 32) v |= words[word + 4] << (32 - shift);
    out[i] = v & mask;
  }
}

void prefix_sum(uint32_t* values, uint32_t start) {
  for (uint32_t i = 0; i < kBlock; ++i) start = values[i] += start;
}
#endif

void put_varint(uint32_t v, std::vector<uint8_t>& out) {
  for (; v >= 128; v >>= 7) out.push_back(static_cast<uint8_t>(v | 128));
  out.push_back(static_cast<uint8_t>(v));
}
uint32_t get_varint(const uint8_t*& p) {
  uint32_t v = 0;
  for (int shift = 0;; shift += 7) {
    const uint8_t byte = *p++;
    v |= uint32_t{byte & 127u} << shift;
    if (byte < 128) return v;
  }
}

// Distinct strings, numbered in order of arrival.
class Dictionary {
 public:
  uint32_t add(std::string_view s) {
    if (offsets_.size() * 2 > slots_.size()) grow();
    size_t i = hash_bytes(s.data(), s.size()) & (slots_.size() - 1);
    for (; slots_[i]; i = (i + 1) & (slots_.size() - 1))
      if ((*this)[slots_[i] - 1] == s) return slots_[i] - 1;
    bytes_ += s;
    offsets_.push_back(bytes_.size());
    slots_[i] = static_cast<uint32_t>(size());
    return slots_[i] - 1;
  }
  size_t size() const { return offsets_.size() - 1; }
  std::string_view operator[](size_t i) const { return std::string_view(bytes_).substr(offsets_[i], offsets_[i + 1] - offsets_[i]); }

 private:
  void grow() {
    slots_.assign(slots_.size() * 2, 0);
    for (size_t t = 0; t < size(); ++t) {
      size_t i = hash_bytes((*this)[t].data(), (*this)[t].size()) & (slots_.size() - 1);
      while (slots_[i]) i = (i + 1) & (slots_.size() - 1);
      slots_[i] = static_cast<uint32_t>(t + 1);
    }
  }
  std::string bytes_;
  std::vector<uint64_t> offsets_ = {0};
  std::vector<uint32_t> slots_ = std::vector<uint32_t>(1024, 0);
};

// The postings of a run of consecutive documents, grouped by term.
struct Chunk {
  Dictionary terms;
  std::vector<uint64_t> begin;  // Postings of local term t: [begin[t], begin[t + 1]).
  std::vector<uint32_t> documents, frequencies;
};

Chunk analyze_chunk(const TextBatch& texts, uint32_t first, uint32_t last, uint32_t* lengths) {
  struct Posting {
    uint32_t term, document, frequency;
  };
  Chunk chunk;
  std::vector<Posting> postings;
  std::vector<uint32_t> slot_of;  // Position of the term's posting for the current document, plus one.
  Analyzer analyzer;
  for (uint32_t d = first; d < last; ++d) {
    const size_t start = postings.size();
    uint32_t length = 0;
    analyzer.analyze(texts[d], [&](std::string_view text) {
      const uint32_t term = chunk.terms.add(text);
      if (term >= slot_of.size()) slot_of.resize(size_t{term} * 2 + 16, 0);
      ++length;
      if (slot_of[term]) {
        ++postings[start + slot_of[term] - 1].frequency;
      } else {
        postings.push_back({term, d, 1});
        slot_of[term] = static_cast<uint32_t>(postings.size() - start);
      }
    });
    for (size_t i = start; i < postings.size(); ++i) slot_of[postings[i].term] = 0;
    lengths[d] = length;
  }
  chunk.begin.assign(chunk.terms.size() + 1, 0);
  for (const Posting& p : postings) ++chunk.begin[p.term + 1];
  std::partial_sum(chunk.begin.begin(), chunk.begin.end(), chunk.begin.begin());
  std::vector<uint64_t> at(chunk.begin.begin(), chunk.begin.end() - 1);
  chunk.documents.resize(postings.size());
  chunk.frequencies.resize(postings.size());
  for (const Posting& p : postings) {
    chunk.documents[at[p.term]] = p.document;
    chunk.frequencies[at[p.term]++] = p.frequency;
  }
  return chunk;
}

// The k best documents by (score, id). A document has to reach threshold() to change the result.
class TopK {
 public:
  explicit TopK(size_t k) : k_(k) {}
  uint32_t threshold() const { return threshold_; }
  void push(std::pair<uint32_t, uint32_t> h) {  // (score, document)
    if (k_ == 0) return;
    if (heap_.size() == k_) {
      if (!better(h, heap_.front())) return;
      std::pop_heap(heap_.begin(), heap_.end(), better);
      heap_.back() = h;
    } else {
      heap_.push_back(h);
    }
    std::push_heap(heap_.begin(), heap_.end(), better);
    if (heap_.size() == k_) threshold_ = heap_.front().first;
  }
  std::vector<Hit> sorted() && {
    std::sort_heap(heap_.begin(), heap_.end(), better);
    std::vector<Hit> out;
    for (const auto& [score, id] : heap_) out.push_back({id, static_cast<float>(score) / kFixedPoint});
    return out;
  }

 private:
  static bool better(const std::pair<uint32_t, uint32_t>& a, const std::pair<uint32_t, uint32_t>& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  }
  size_t k_;
  uint32_t threshold_ = 0;
  std::vector<std::pair<uint32_t, uint32_t>> heap_;
};

}  // namespace

// One query term's postings, as pairs of document and score contribution.
class InvertedIndex::List {
 public:
  List(const InvertedIndex& index, QueryTerm q)
      : index_(index), term_(index.terms_[q.term]), blocks_(index.blocks_.data() + term_.first_block), weight_(q.weight * kFixedPoint) {
    block_count_ = (term_.documents + kBlock - 1) / kBlock;
    highest_ = bound(term_.max_score);
    if (term_.documents > kShortList) return;
    ids_.resize(size_t{block_count_} * kBlock);
    scores_.resize(ids_.size());
    for (uint32_t b = 0; b < block_count_; ++b) decode(b, &ids_[size_t{b} * kBlock], &scores_[size_t{b} * kBlock]);
    ids_.resize(term_.documents);
    scores_.resize(term_.documents);
  }

  uint32_t highest() const { return highest_; }
  uint64_t read() const { return read_; }

  // Upper bounds of the contribution in each window.
  void window_bounds(uint32_t* out) const {
    if (term_.documents > kShortList) {
      const uint8_t* row = index_.window_max_.data() + size_t{term_.window_row} * index_.windows();
      uint32_t scaled[256];
      for (uint32_t v = 0; v < 256; ++v) scaled[v] = v ? bound(term_.max_score * static_cast<float>(v) / 255) : 0;
      for (size_t w = 0; w < index_.windows(); ++w) out[w] = scaled[row[w]];
    } else {
      for (size_t i = 0; i < ids_.size(); ++i) out[ids_[i] / kWindow] = std::max(out[ids_[i] / kWindow], scores_[i]);
    }
  }

  // Adds the contributions of documents [low, high) to sums[document - base].
  void accumulate(uint32_t low, uint32_t high, uint32_t base, uint32_t* sums) {
    if (term_.documents <= kShortList) {
      for (auto i = static_cast<size_t>(std::lower_bound(ids_.begin(), ids_.end(), low) - ids_.begin()); i < ids_.size() && ids_[i] < high; ++i)
        sums[ids_[i] - base] += scores_[i];
      return;
    }
    for (uint32_t b = block_of(low); b < block_count_; ++b) {
      const uint32_t count = load(b);
      if (block_ids_[0] >= low && blocks_[b].last < high) {
        for (uint32_t i = 0; i < count; ++i) sums[block_ids_[i] - base] += block_scores_[i];
      } else {
        for (uint32_t i = 0; i < count; ++i)
          if (block_ids_[i] >= low && block_ids_[i] < high) sums[block_ids_[i] - base] += block_scores_[i];
      }
      if (blocks_[b].last >= high - 1) break;
    }
  }

  // The contribution to one document, 0 if the term does not occur in it.
  uint32_t lookup(uint32_t document) {
    if (term_.documents <= kShortList) {
      const auto it = std::lower_bound(ids_.begin(), ids_.end(), document);
      return it != ids_.end() && *it == document ? scores_[static_cast<size_t>(it - ids_.begin())] : 0;
    }
    const uint32_t b = block_of(document);
    if (b == block_count_) return 0;
    const uint32_t count = load(b);
    const uint32_t* it = std::lower_bound(block_ids_, block_ids_ + count, document);
    return *it == document ? block_scores_[it - block_ids_] : 0;
  }

 private:
  // An integer no smaller than the contribution of any posting whose saturation is at most s.
  uint32_t bound(float s) const { return static_cast<uint32_t>(weight_ * s * 1.000001f) + 2; }

  // First block that ends at or after the document. Tries the current one first, because lookups come in order.
  uint32_t block_of(uint32_t document) const {
    if (loaded_ < block_count_ && blocks_[loaded_].last >= document && (loaded_ == 0 || blocks_[loaded_ - 1].last < document)) return loaded_;
    return static_cast<uint32_t>(std::lower_bound(blocks_, blocks_ + block_count_, document, [](const Block& b, uint32_t d) { return b.last < d; }) - blocks_);
  }
  uint32_t load(uint32_t b) {
    if (b != loaded_) {
      decode(b, block_ids_, block_scores_);
      loaded_ = b;
    }
    return b + 1 < block_count_ ? kBlock : term_.documents - b * kBlock;
  }
  // Writes a block. Room for 128 entries is needed even if the block has fewer.
  void decode(uint32_t b, uint32_t* ids, uint32_t* scores) {
    const Block& block = blocks_[b];
    const uint8_t* p = index_.data_.data() + term_.data + block.offset;
    const uint32_t before = b ? blocks_[b - 1].last : 0;
    alignas(32) uint32_t gaps[kBlock], tfs[kBlock];
    if (block.count == 0) {
      unpack(p, block.id_bits, gaps);
      prefix_sum(gaps, before);
      unpack(p + size_t{16} * block.id_bits, block.tf_bits, tfs);
      for (uint32_t& tf : tfs) ++tf;
      read_ += kBlock;
    } else {
      std::fill_n(gaps, kBlock, 0u);
      std::fill_n(tfs, kBlock, 0u);
      uint32_t id = before;
      for (uint32_t i = 0; i < block.count; ++i) {
        gaps[i] = id += get_varint(p);
        tfs[i] = get_varint(p);
      }
      read_ += block.count;
    }
    std::copy_n(gaps, kBlock, ids);
#if defined(__AVX2__)
    const __m256 weight = _mm256_set1_ps(weight_);
    for (uint32_t i = 0; i < kBlock; i += 8) {
      const __m256 norm = _mm256_i32gather_ps(index_.norms_.data(), _mm256_load_si256(reinterpret_cast<const __m256i*>(gaps + i)), 4);
      const __m256 tf = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(tfs + i)));
      const __m256 s = _mm256_mul_ps(weight, _mm256_div_ps(tf, _mm256_add_ps(tf, norm)));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(scores + i), _mm256_cvtps_epi32(s));
    }
#else
    for (uint32_t i = 0; i < kBlock; ++i) scores[i] = tfs[i] ? static_cast<uint32_t>(std::nearbyint(weight_ * index_.saturation(tfs[i], gaps[i]))) : 0;
#endif
  }

  const InvertedIndex& index_;
  const Term& term_;
  const Block* blocks_;
  uint32_t block_count_ = 0;
  float weight_;
  uint32_t highest_ = 0;
  uint64_t read_ = 0;
  std::vector<uint32_t> ids_, scores_;  // Short lists, decoded whole.
  uint32_t loaded_ = UINT32_MAX;        // Long lists: the block held below.
  uint32_t block_ids_[kBlock], block_scores_[kBlock];
};

InvertedIndex InvertedIndex::build(const TextBatch& documents, Bm25 parameters, unsigned threads) {
  if (documents.size >= INT32_MAX) throw std::invalid_argument("too many documents");
  InvertedIndex index;
  index.parameters_ = parameters;
  const auto n = static_cast<uint32_t>(documents.size);
  index.lengths_.assign(n, 0);

  const size_t chunk_count = std::max<size_t>(1, std::min<size_t>(size_t{threads} * 4, (n + 255) / 256));
  std::vector<Chunk> chunks(chunk_count);
  const auto edge = [&](size_t c) { return static_cast<uint32_t>(uint64_t{n} * c / chunk_count); };
  parallel_for(chunk_count, threads, [&](size_t c, unsigned) { chunks[c] = analyze_chunk(documents, edge(c), edge(c + 1), index.lengths_.data()); });
  index.finish_loading();  // Document norms, needed for the block maxima.

  // One sorted dictionary for all chunks.
  std::vector<std::string_view> sorted;
  for (const Chunk& c : chunks)
    for (size_t t = 0; t < c.terms.size(); ++t) sorted.push_back(c.terms[t]);
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  index.term_offsets_ = {0};
  for (std::string_view t : sorted) {
    index.term_bytes_ += t;
    if (index.term_bytes_.size() >= UINT32_MAX) throw std::length_error("the dictionary is larger than 4 GB");
    index.term_offsets_.push_back(static_cast<uint32_t>(index.term_bytes_.size()));
  }

  // Where each term's postings are: sources[source_begin[t]...] in document order.
  struct Source {
    uint32_t chunk, term;
  };
  std::vector<std::vector<uint32_t>> global(chunk_count);
  parallel_for(chunk_count, threads, [&](size_t c, unsigned) {
    global[c].resize(chunks[c].terms.size());
    for (size_t t = 0; t < global[c].size(); ++t)
      global[c][t] = static_cast<uint32_t>(std::lower_bound(sorted.begin(), sorted.end(), chunks[c].terms[t]) - sorted.begin());
  });
  std::vector<uint64_t> source_begin(sorted.size() + 1, 0);
  std::vector<uint64_t> cost(sorted.size() + 1, 0);
  for (size_t c = 0; c < chunk_count; ++c) {
    for (size_t t = 0; t < global[c].size(); ++t) {
      ++source_begin[global[c][t] + 1];
      cost[global[c][t] + 1] += chunks[c].begin[t + 1] - chunks[c].begin[t];
    }
  }
  std::partial_sum(source_begin.begin(), source_begin.end(), source_begin.begin());
  std::partial_sum(cost.begin(), cost.end(), cost.begin());
  index.postings_ = cost.back();
  std::vector<Source> sources(source_begin.back());
  {
    std::vector<uint64_t> at(source_begin.begin(), source_begin.end() - 1);
    for (uint32_t c = 0; c < chunk_count; ++c)
      for (uint32_t t = 0; t < global[c].size(); ++t) sources[at[global[c][t]]++] = {c, t};
  }

  // Encode ranges of terms that hold about the same number of postings, then join them.
  struct Part {
    std::vector<Block> blocks;
    std::vector<uint8_t> data;
  };
  const size_t part_count = std::max<size_t>(1, std::min<size_t>(size_t{threads} * 8, sorted.size()));
  std::vector<Part> parts(part_count);
  std::vector<size_t> part_edge(part_count + 1, sorted.size());
  for (size_t p = 0; p < part_count; ++p)
    part_edge[p] = static_cast<size_t>(std::lower_bound(cost.begin(), cost.end() - 1, cost.back() * p / part_count) - cost.begin());
  part_edge[0] = 0;
  index.terms_.resize(sorted.size());
  parallel_for(part_count, threads, [&](size_t p, unsigned) {
    std::vector<uint32_t> ids, tfs;
    for (size_t t = part_edge[p]; t < part_edge[p + 1]; ++t) {
      ids.clear();
      tfs.clear();
      for (uint64_t s = source_begin[t]; s < source_begin[t + 1]; ++s) {
        const Chunk& c = chunks[sources[s].chunk];
        const uint64_t b = c.begin[sources[s].term], e = c.begin[sources[s].term + 1];
        ids.insert(ids.end(), c.documents.begin() + b, c.documents.begin() + e);
        tfs.insert(tfs.end(), c.frequencies.begin() + b, c.frequencies.begin() + e);
      }
      index.encode(ids, tfs, index.terms_[t], parts[p].blocks, parts[p].data);
    }
  });
  for (size_t p = 0; p < part_count; ++p) {
    for (size_t t = part_edge[p]; t < part_edge[p + 1]; ++t) {
      index.terms_[t].data += index.data_.size();
      index.terms_[t].first_block += static_cast<uint32_t>(index.blocks_.size());
    }
    index.blocks_.insert(index.blocks_.end(), parts[p].blocks.begin(), parts[p].blocks.end());
    index.data_.insert(index.data_.end(), parts[p].data.begin(), parts[p].data.end());
    parts[p] = {};
  }
  index.add_window_maxima(threads);
  index.finish_loading();
  return index;
}

void InvertedIndex::add_window_maxima(unsigned threads) {
  std::vector<size_t> long_lists;
  for (size_t t = 0; t < terms_.size(); ++t) {
    if (terms_[t].documents <= kShortList) continue;
    terms_[t].window_row = static_cast<uint32_t>(long_lists.size());
    long_lists.push_back(t);
  }
  window_max_.assign(long_lists.size() * windows(), 0);
  parallel_for(long_lists.size(), threads, [&](size_t row, unsigned) {
    const Term& term = terms_[long_lists[row]];
    std::vector<uint32_t> sums(windows() * kWindow, 0);
    // With this weight a contribution is the saturation itself, in fixed point.
    List(*this, {static_cast<uint32_t>(long_lists[row]), 1.f}).accumulate(0, documents(), 0, sums.data());
    for (size_t w = 0; w < windows(); ++w) {
      const uint32_t highest = *std::max_element(sums.begin() + static_cast<std::ptrdiff_t>(w * kWindow), sums.begin() + static_cast<std::ptrdiff_t>((w + 1) * kWindow));
      const float share = (static_cast<float>(highest) + 1) / kFixedPoint / term.max_score;
      window_max_[row * windows() + w] = highest ? static_cast<uint8_t>(std::min(255.f, std::ceil(share * 255))) : uint8_t{0};
    }
  });
}

void InvertedIndex::encode(const std::vector<uint32_t>& ids, const std::vector<uint32_t>& tfs, Term& term, std::vector<Block>& blocks,
                           std::vector<uint8_t>& data) const {
  term.data = data.size();
  term.first_block = static_cast<uint32_t>(blocks.size());
  term.documents = static_cast<uint32_t>(ids.size());
  uint32_t before = 0;
  for (size_t begin = 0; begin < ids.size(); begin += kBlock) {
    const auto count = static_cast<uint32_t>(std::min<size_t>(kBlock, ids.size() - begin));
    Block b;
    b.offset = static_cast<uint32_t>(data.size() - term.data);
    b.last = ids[begin + count - 1];
    for (size_t i = begin; i < begin + count; ++i) term.max_score = std::max(term.max_score, saturation(tfs[i], ids[i]));
    if (count == kBlock) {
      uint32_t gaps[kBlock], extra[kBlock], all_gaps = 0, all_extra = 0;
      for (uint32_t i = 0; i < kBlock; ++i) {
        gaps[i] = ids[begin + i] - (i ? ids[begin + i - 1] : before);
        extra[i] = tfs[begin + i] - 1;
        all_gaps |= gaps[i];
        all_extra |= extra[i];
      }
      b.id_bits = static_cast<uint8_t>(std::bit_width(all_gaps));
      b.tf_bits = static_cast<uint8_t>(std::bit_width(all_extra));
      pack(gaps, b.id_bits, data);
      pack(extra, b.tf_bits, data);
    } else {
      b.count = static_cast<uint8_t>(count);
      for (uint32_t i = 0; i < count; ++i) {
        put_varint(ids[begin + i] - (i ? ids[begin + i - 1] : before), data);
        put_varint(tfs[begin + i], data);
      }
    }
    before = b.last;
    blocks.push_back(b);
  }
}

// Rebuilds what is derived from the stored arrays.
void InvertedIndex::finish_loading() {
  const double total = std::accumulate(lengths_.begin(), lengths_.end(), 0.0);
  const auto average = static_cast<float>(lengths_.empty() || total == 0 ? 1.0 : total / static_cast<double>(lengths_.size()));
  norms_.resize(lengths_.size());
  for (size_t d = 0; d < lengths_.size(); ++d)
    norms_[d] = parameters_.k1 * (1 - parameters_.b + parameters_.b * static_cast<float>(lengths_[d]) / average);
  slots_.assign(std::bit_ceil(terms_.size() * 2 + 2), 0);
  for (size_t t = 0; t < terms_.size(); ++t) {
    size_t i = hash_bytes(term_text(t).data(), term_text(t).size()) & (slots_.size() - 1);
    while (slots_[i]) i = (i + 1) & (slots_.size() - 1);
    slots_[i] = static_cast<uint32_t>(t + 1);
  }
}

int64_t InvertedIndex::find(std::string_view term) const {
  for (size_t i = hash_bytes(term.data(), term.size()) & (slots_.size() - 1); slots_[i]; i = (i + 1) & (slots_.size() - 1))
    if (term_text(slots_[i] - 1) == term) return slots_[i] - 1;
  return -1;
}

float InvertedIndex::idf(uint32_t documents_with_term) const {
  const double n = documents(), df = documents_with_term;
  return static_cast<float>(std::log(1 + (n - df + 0.5) / (df + 0.5)));
}

std::vector<InvertedIndex::QueryTerm> InvertedIndex::parse(std::string_view query) const {
  std::vector<uint32_t> found;
  Analyzer().analyze(query, [&](std::string_view text) {
    if (const int64_t t = find(text); t >= 0) found.push_back(static_cast<uint32_t>(t));
  });
  std::sort(found.begin(), found.end());
  std::vector<QueryTerm> out;
  for (size_t i = 0, j; i < found.size(); i = j) {
    for (j = i; j < found.size() && found[j] == found[i]; ++j) {
    }
    out.push_back({found[i], idf(terms_[found[i]].documents) * static_cast<float>(j - i)});
  }
  return out;
}

std::vector<Hit> InvertedIndex::search(std::string_view query, size_t k, uint32_t low, uint32_t high, SearchStats* stats) const {
  high = std::min(high, documents());
  const std::vector<QueryTerm> query_terms = parse(query);
  std::vector<List> lists;
  lists.reserve(query_terms.size());
  for (const QueryTerm& q : query_terms) lists.emplace_back(*this, q);
  if (lists.empty() || k == 0 || low >= high) return {};

  // What each term, and all terms together, can contribute in each window.
  const size_t window_count = windows();
  std::vector<uint32_t> bounds(lists.size() * window_count, 0), totals(window_count, 0);
  for (size_t i = 0; i < lists.size(); ++i) {
    uint32_t* row = &bounds[i * window_count];
    lists[i].window_bounds(row);
    for (size_t w = 0; w < window_count; ++w) totals[w] += row[w];
  }
  std::vector<std::pair<uint32_t, uint32_t>> order;  // A heap of (bound, window).
  for (uint32_t w = low / kWindow; w <= (high - 1) / kWindow; ++w)
    if (totals[w]) order.push_back({totals[w], w});
  std::make_heap(order.begin(), order.end());

  TopK top(k);
  alignas(32) uint32_t sums[kWindow] = {};
  std::vector<std::pair<uint32_t, uint32_t>> terms(lists.size());  // (bound in this window, list), smallest first.
  std::vector<uint64_t> below(lists.size() + 1);                   // below[i] bounds what terms[0..i) add together.
  for (; !order.empty(); order.pop_back()) {
    std::pop_heap(order.begin(), order.end());
    const auto [window_bound, w] = order.back();
    if (window_bound < top.threshold()) break;
    const uint32_t base = w * kWindow, from = std::max(low, base), to = static_cast<uint32_t>(std::min<uint64_t>(high, uint64_t{base} + kWindow));
    for (uint32_t i = 0; i < lists.size(); ++i) terms[i] = {bounds[i * window_count + w], i};
    std::sort(terms.begin(), terms.end());
    for (size_t i = 0; i < terms.size(); ++i) below[i + 1] = below[i] + terms[i].first;

    // Documents that contain only the weakest terms cannot make it, so those lists are not read, only looked into.
    size_t optional = 0;
    while (optional < terms.size() && below[optional + 1] < top.threshold()) ++optional;
    for (size_t i = optional; i < terms.size(); ++i)
      if (terms[i].first) lists[terms[i].second].accumulate(from, to, base, sums);

    const auto consider = [&](uint32_t slot) {
      uint64_t score = sums[slot];
      for (size_t i = optional; i > 0; --i) {
        if (score + below[i] < top.threshold()) return;
        if (terms[i - 1].first) score += lists[terms[i - 1].second].lookup(base + slot);
      }
      top.push({static_cast<uint32_t>(score), base + slot});
    };
    const uint32_t need = static_cast<uint32_t>(top.threshold() > below[optional] ? top.threshold() - below[optional] : 1);
#if defined(__AVX2__)
    const __m256i less = _mm256_set1_epi32(static_cast<int>(need - 1));
    for (uint32_t slot = 0; slot < kWindow; slot += 8) {
      const __m256i enough = _mm256_cmpgt_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(sums + slot)), less);
      for (auto mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(enough))); mask; mask &= mask - 1)
        consider(slot + static_cast<uint32_t>(std::countr_zero(mask)));
    }
#else
    for (uint32_t slot = 0; slot < kWindow; ++slot)
      if (sums[slot] >= need) consider(slot);
#endif
    std::fill(std::begin(sums), std::end(sums), 0u);
  }
  if (stats) {
    *stats = {};
    for (const List& l : lists) stats->read += l.read();
    for (const QueryTerm& q : query_terms) stats->matched += terms_[q.term].documents;
  }
  return std::move(top).sorted();
}

std::vector<Hit> InvertedIndex::search_exhaustive(std::string_view query, size_t k, uint32_t low, uint32_t high, SearchStats* stats) const {
  high = std::min(high, documents());
  if (low >= high) return {};
  std::vector<uint32_t> sums(documents(), 0);
  SearchStats s;
  for (const QueryTerm& q : parse(query)) {
    List list(*this, q);
    list.accumulate(low, high, 0, sums.data());
    s.matched += terms_[q.term].documents;
    s.read += list.read();
  }
  TopK top(k);
  for (uint32_t d = low; d < high; ++d)
    if (sums[d] > 0 && sums[d] >= top.threshold()) top.push({sums[d], d});
  if (stats) *stats = s;
  return std::move(top).sorted();
}

void InvertedIndex::score(std::string_view query, const uint32_t* ids, size_t n, float* out) const {
  std::vector<uint32_t> sums(n, 0);
  for (const QueryTerm& q : parse(query)) {
    List list(*this, q);
    for (size_t i = 0; i < n; ++i) {
      if (ids[i] >= documents()) throw std::out_of_range("no such document");
      sums[i] += list.lookup(ids[i]);
    }
  }
  for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(sums[i]) / kFixedPoint;
}

std::vector<TermScore> InvertedIndex::explain(std::string_view query, uint32_t document) const {
  std::vector<TermScore> out;
  for (const QueryTerm& q : parse(query))
    out.push_back({std::string(term_text(q.term)), static_cast<float>(List(*this, q).lookup(document)) / kFixedPoint});
  return out;
}

size_t InvertedIndex::bytes() const {
  return lengths_.size() * 8 + term_bytes_.size() + term_offsets_.size() * 4 + terms_.size() * sizeof(Term) + blocks_.size() * sizeof(Block) +
         window_max_.size() + data_.size() + slots_.size() * 4;
}

void InvertedIndex::save(const std::string& path) const {
  Writer w(path, kTag);
  w.value(parameters_);
  w.value(postings_);
  w.array(lengths_);
  w.array(term_bytes_);
  w.array(term_offsets_);
  w.array(terms_);
  w.array(blocks_);
  w.array(data_);
  w.array(window_max_);
  w.finish();
}

InvertedIndex InvertedIndex::load(const std::string& path) {
  Reader r(path, kTag);
  InvertedIndex index;
  index.parameters_ = r.value<Bm25>();
  index.postings_ = r.value<uint64_t>();
  r.array(index.lengths_);
  r.array(index.term_bytes_);
  r.array(index.term_offsets_);
  r.array(index.terms_);
  r.array(index.blocks_);
  r.array(index.data_);
  r.array(index.window_max_);
  r.finish();
  index.finish_loading();
  return index;
}

}  // namespace waypost
