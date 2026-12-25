#include "waypost/vector_index.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>

#include "waypost/serialize.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace waypost {
namespace {

constexpr std::string_view kTag = "WPVECTR1";

int32_t dot(const int8_t* a, const int8_t* b, size_t n) {  // n is a multiple of 32.
#if defined(__AVX2__)
  __m256i sum = _mm256_setzero_si256();
  for (size_t i = 0; i < n; i += 16) {
    const __m256i x = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
    const __m256i y = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, y));
  }
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
  return _mm_cvtsi128_si32(s);
#elif defined(__ARM_NEON)
  int32x4_t sum = vdupq_n_s32(0);
  for (size_t i = 0; i < n; i += 16) {
    const int8x16_t x = vld1q_s8(a + i), y = vld1q_s8(b + i);
    sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(x), vget_low_s8(y)));
    sum = vpadalq_s16(sum, vmull_s8(vget_high_s8(x), vget_high_s8(y)));
  }
  return vaddvq_s32(sum);
#else
  int32_t sum = 0;
  for (size_t i = 0; i < n; ++i) sum += int32_t{a[i]} * b[i];
  return sum;
#endif
}

void prefetch(const void* p) {
#if defined(__AVX2__)
  _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__)
  __builtin_prefetch(p);
#else
  (void)p;
#endif
}

struct NoLock {
  struct Guard {
    ~Guard() {}
  };
  Guard operator()(uint32_t) const { return {}; }
};

}  // namespace

// Marks nodes as seen. Starting a new search only bumps a counter.
class VectorIndex::Visited {
 public:
  explicit Visited(size_t n) : stamps_(n, 0) {}
  void start() {
    if (++now_ == 0) {
      std::fill(stamps_.begin(), stamps_.end(), uint16_t{0});
      now_ = 1;
    }
  }
  bool insert(uint32_t id) { return std::exchange(stamps_[id], now_) != now_; }
  void prefetch_mark(uint32_t id) const { prefetch(&stamps_[id]); }

 private:
  std::vector<uint16_t> stamps_;
  uint16_t now_ = 0;
};

const uint32_t* VectorIndex::neighbors(uint32_t id, uint32_t level) const {
  return level == 0 ? base_links_.data() + size_t{id} * (2 * links_ + 1) : upper_links_.data() + upper_begin_[id] + size_t{level - 1} * (links_ + 1);
}

int32_t VectorIndex::similarity(const int8_t* a, const int8_t* b) const { return dot(a, b, stride_); }

void VectorIndex::encode_into(const float* v, int8_t* out) const {
  for (size_t i = 0; i < dimensions_; ++i) out[i] = static_cast<int8_t>(std::clamp(std::nearbyint(v[i] * scale_), -127.f, 127.f));
}

std::vector<int8_t> VectorIndex::encode(const float* query) const {
  std::vector<int8_t> code(stride_, 0);
  encode_into(query, code.data());
  return code;
}

// Moves to a better neighbor until there is none.
VectorIndex::Candidate VectorIndex::descend(const int8_t* query, Candidate from, uint32_t level) const {
  for (bool moved = true; moved;) {
    moved = false;
    const uint32_t* list = neighbors(from.id, level);
    for (uint32_t i = 1; i <= list[0]; ++i) {
      const int32_t s = similarity(query, row(list[i]));
      if (s > from.similarity) {
        from = {s, list[i]};
        moved = true;
      }
    }
  }
  return from;
}

// Best-first search on one level. Returns up to `width` candidates, best first.
template <class Lock>
std::vector<VectorIndex::Candidate> VectorIndex::explore(const int8_t* query, Candidate from, uint32_t level, size_t width, Visited& visited,
                                                         Lock&& lock) const {
  const auto closer = [](const Candidate& a, const Candidate& b) { return a.similarity != b.similarity ? a.similarity > b.similarity : a.id < b.id; };
  const auto farther = [&](const Candidate& a, const Candidate& b) { return closer(b, a); };
  std::vector<Candidate> open = {from}, best = {from};  // Heaps: open has the closest on top, best the farthest.
  std::vector<uint32_t> fresh;
  visited.start();
  visited.insert(from.id);
  while (!open.empty()) {
    const Candidate c = open.front();
    if (best.size() >= width && closer(best.front(), c)) break;
    std::pop_heap(open.begin(), open.end(), farther);
    open.pop_back();
    fresh.clear();
    {
      [[maybe_unused]] const auto guard = lock(c.id);
      const uint32_t* list = neighbors(c.id, level);
      for (uint32_t i = 1; i <= list[0]; ++i)
        if (visited.insert(list[i])) fresh.push_back(list[i]);
    }
    for (uint32_t id : fresh) prefetch(row(id));
    for (uint32_t id : fresh) {
      const Candidate next = {similarity(query, row(id)), id};
      if (best.size() >= width && !closer(next, best.front())) continue;
      open.push_back(next);
      std::push_heap(open.begin(), open.end(), farther);
      best.push_back(next);
      std::push_heap(best.begin(), best.end(), closer);
      if (best.size() > width) {
        std::pop_heap(best.begin(), best.end(), closer);
        best.pop_back();
      }
    }
  }
  std::sort_heap(best.begin(), best.end(), closer);
  return best;
}

class VectorIndex::Builder {
 public:
  Builder(VectorIndex& index, uint32_t width) : index_(index), width_(width), locks_(index.size_) {}

  void insert(uint32_t id, Visited& visited) {
    const uint32_t level = index_.levels_[id];
    std::unique_lock entry_lock(entry_mutex_);
    if (!started_) {
      index_.entry_ = id;
      index_.top_level_ = level;
      started_ = true;
      return;
    }
    const uint32_t top = index_.top_level_;
    const uint32_t entry = index_.entry_;
    if (level <= top) entry_lock.unlock();  // A node that becomes the new top keeps the lock until it is linked.

    const int8_t* v = index_.row(id);
    const auto lock = [this](uint32_t node) { return std::unique_lock<SpinLock>(locks_[node]); };
    Candidate at = {index_.similarity(v, index_.row(entry)), entry};
    for (uint32_t l = top; l > level; --l) at = index_.explore(v, at, l, 1, visited, lock).front();
    for (uint32_t l = std::min(level, top) + 1; l-- > 0;) {
      std::vector<Candidate> found = index_.explore(v, at, l, width_, visited, lock);
      at = found.front();
      std::erase_if(found, [&](const Candidate& c) { return c.id == id; });
      const std::vector<Candidate> chosen = select(found, index_.links_);
      // Other threads may already have linked to this node, because it is reachable from the level above. link()
      // therefore adds to its list and never replaces it.
      for (const Candidate& c : chosen) link(id, c, l);
      for (const Candidate& c : chosen) link(c.id, {c.similarity, id}, l);
    }
    if (level > top) {
      index_.entry_ = id;
      index_.top_level_ = level;
    }
  }

 private:
  class SpinLock {
   public:
    void lock() {
      while (flag_.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
    }
    void unlock() { flag_.clear(std::memory_order_release); }

   private:
    std::atomic_flag flag_;
  };

  // Keeps a candidate only if it is closer to the new node than to the neighbors already kept. The result points in
  // different directions, which is what makes the graph navigable.
  std::vector<Candidate> select(const std::vector<Candidate>& candidates, size_t limit) const {
    if (candidates.size() <= limit) return candidates;
    std::vector<Candidate> kept;
    for (const Candidate& c : candidates) {
      const bool diverse = std::all_of(kept.begin(), kept.end(), [&](const Candidate& k) {
        return index_.similarity(index_.row(c.id), index_.row(k.id)) < c.similarity;
      });
      if (diverse) kept.push_back(c);
      if (kept.size() == limit) break;
    }
    return kept;
  }

  // Adds a neighbor to a node. A full list keeps the best selection of its old neighbors and the new one.
  void link(uint32_t node, const Candidate& neighbor, uint32_t level) {
    const std::unique_lock<SpinLock> guard(locks_[node]);
    const uint32_t limit = level == 0 ? 2 * index_.links_ : index_.links_;
    uint32_t* list = index_.neighbors(node, level);
    if (std::find(list + 1, list + 1 + list[0], neighbor.id) != list + 1 + list[0]) return;
    if (list[0] < limit) {
      list[++list[0]] = neighbor.id;
      return;
    }
    std::vector<Candidate> candidates = {neighbor};
    for (uint32_t i = 1; i <= list[0]; ++i) candidates.push_back({index_.similarity(index_.row(node), index_.row(list[i])), list[i]});
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.similarity != b.similarity ? a.similarity > b.similarity : a.id < b.id; });
    const std::vector<Candidate> kept = select(candidates, limit);
    list[0] = static_cast<uint32_t>(kept.size());
    for (size_t i = 0; i < kept.size(); ++i) list[i + 1] = kept[i].id;
  }

  VectorIndex& index_;
  uint32_t width_;
  std::vector<SpinLock> locks_;
  std::mutex entry_mutex_;
  bool started_ = false;
};

VectorIndex VectorIndex::build(const float* vectors, size_t n, size_t dimensions, HnswOptions options, unsigned threads) {
  if (dimensions == 0 || options.links < 2 || options.links > 256) throw std::invalid_argument("dimensions or links out of range");
  if (n >= UINT32_MAX) throw std::invalid_argument("too many vectors");
  VectorIndex index;
  index.size_ = n;
  index.dimensions_ = dimensions;
  index.stride_ = (dimensions + 31) / 32 * 32;
  index.links_ = options.links;

  // One scale for all vectors, so that dot products stay comparable. Rare outliers are clipped.
  std::vector<float> sample;
  const size_t step = std::max<size_t>(1, n * dimensions / 1'000'000);
  for (size_t i = 0; i < n * dimensions; i += step) sample.push_back(std::fabs(vectors[i]));
  if (!sample.empty()) {
    const auto at = sample.begin() + static_cast<std::ptrdiff_t>(static_cast<double>(sample.size() - 1) * 0.9999);
    std::nth_element(sample.begin(), at, sample.end());
    index.scale_ = 127.f / std::max(*at, 1e-6f);
  }
  index.unit_ = 1 / (index.scale_ * index.scale_);
  index.codes_.assign(n * index.stride_, 0);
  parallel_for(n, threads, [&](size_t i, unsigned) { index.encode_into(vectors + i * dimensions, index.codes_.data() + i * index.stride_); }, 1024);

  index.levels_.resize(n);
  index.upper_begin_.resize(n);
  uint64_t upper = 0;
  std::mt19937_64 random(options.seed);
  for (size_t i = 0; i < n; ++i) {
    const double u = (static_cast<double>(random() >> 11) + 1) * 0x1.0p-53;
    index.levels_[i] = static_cast<uint8_t>(std::min(15.0, -std::log(u) / std::log(static_cast<double>(options.links))));
    index.upper_begin_[i] = upper;
    upper += uint64_t{index.levels_[i]} * (options.links + 1);
  }
  index.upper_links_.assign(upper, 0);
  index.base_links_.assign(n * (2 * size_t{options.links} + 1), 0);

  Builder builder(index, options.build_width);
  std::vector<std::unique_ptr<Visited>> visited(std::max(1u, threads));
  const auto insert = [&](size_t i, unsigned worker) {
    if (!visited[worker]) visited[worker] = std::make_unique<Visited>(n);
    builder.insert(static_cast<uint32_t>(i), *visited[worker]);
  };
  // Threads cannot see each other's unfinished nodes. That hurts a small graph, so the first nodes go in one by one.
  const size_t first = std::min<size_t>(n, 1000);
  parallel_for(first, 1, insert);
  parallel_for(n - first, threads, [&](size_t i, unsigned worker) { insert(first + i, worker); });
  return index;
}

std::vector<Hit> VectorIndex::search(const float* query, size_t k, size_t width) const {
  if (size_ == 0 || k == 0) return {};
  const std::shared_ptr<Visited> visited = pool_.take([&] { return std::make_shared<Visited>(size_); });

  const std::vector<int8_t> q = encode(query);
  Candidate at = {similarity(q.data(), row(entry_)), entry_};
  for (uint32_t level = top_level_; level > 0; --level) at = descend(q.data(), at, level);
  const std::vector<Candidate> found = explore(q.data(), at, 0, std::max(k, width), *visited, NoLock{});
  std::vector<Hit> out;
  for (size_t i = 0; i < std::min(k, found.size()); ++i) out.push_back(to_hit(found[i]));
  pool_.give(visited);
  return out;
}

std::vector<Hit> VectorIndex::scan(const float* query, size_t k, uint32_t low, uint32_t high) const {
  const std::vector<int8_t> q = encode(query);
  std::vector<Hit> all;
  high = std::min(high, static_cast<uint32_t>(size_));
  for (uint32_t id = low; id < high; ++id) all.push_back(to_hit({similarity(q.data(), row(id)), id}));
  k = std::min(k, all.size());
  std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k), all.end(), better);
  all.resize(k);
  return all;
}

void VectorIndex::score(const float* query, const uint32_t* ids, size_t n, float* out) const {
  const std::vector<int8_t> q = encode(query);
  for (size_t i = 0; i < n; ++i) {
    if (ids[i] >= size_) throw std::out_of_range("no such vector");
    out[i] = to_hit({similarity(q.data(), row(ids[i])), ids[i]}).score;
  }
}

size_t VectorIndex::bytes() const {
  return codes_.size() + levels_.size() + 4 * (base_links_.size() + upper_links_.size()) + 8 * upper_begin_.size();
}

void VectorIndex::save(const std::string& path) const {
  Writer w(path, kTag);
  for (uint64_t v : {uint64_t{size_}, uint64_t{dimensions_}, uint64_t{links_}, uint64_t{entry_}, uint64_t{top_level_}}) w.value(v);
  w.value(scale_);
  w.array(codes_);
  w.array(levels_);
  w.array(base_links_);
  w.array(upper_begin_);
  w.array(upper_links_);
  w.finish();
}

VectorIndex VectorIndex::load(const std::string& path) {
  Reader r(path, kTag);
  VectorIndex index;
  index.size_ = r.value<uint64_t>();
  index.dimensions_ = r.value<uint64_t>();
  index.links_ = static_cast<uint32_t>(r.value<uint64_t>());
  index.entry_ = static_cast<uint32_t>(r.value<uint64_t>());
  index.top_level_ = static_cast<uint32_t>(r.value<uint64_t>());
  index.scale_ = r.value<float>();
  index.stride_ = (index.dimensions_ + 31) / 32 * 32;
  index.unit_ = 1 / (index.scale_ * index.scale_);
  r.array(index.codes_);
  r.array(index.levels_);
  r.array(index.base_links_);
  r.array(index.upper_begin_);
  r.array(index.upper_links_);
  r.finish();
  return index;
}

}  // namespace waypost
