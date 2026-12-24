#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace waypost {

// A batch of UTF-8 strings stored back to back: text i is bytes[offsets[i], offsets[i + 1]).
struct TextBatch {
  const char* bytes = nullptr;
  const uint64_t* offsets = nullptr;
  size_t size = 0;
  std::string_view operator[](size_t i) const { return {bytes + offsets[i], static_cast<size_t>(offsets[i + 1] - offsets[i])}; }
};

struct Hit {
  uint32_t id = 0;
  float score = 0;
};
// Best first. Equal scores are ordered by id, so results never depend on the algorithm or the thread count.
inline bool better(const Hit& a, const Hit& b) { return a.score != b.score ? a.score > b.score : a.id < b.id; }

// Hands out scratch memory and takes it back, so that searches do not allocate it every time.
template <class T>
class Pool {
 public:
  template <class Make>
  std::shared_ptr<T> take(Make&& make) {
    {
      const std::lock_guard lock(state_->mutex);
      if (!state_->free.empty()) {
        std::shared_ptr<T> item = std::move(state_->free.back());
        state_->free.pop_back();
        return item;
      }
    }
    return make();
  }
  void give(std::shared_ptr<T> item) {
    const std::lock_guard lock(state_->mutex);
    state_->free.push_back(std::move(item));
  }

 private:
  struct State {
    std::mutex mutex;
    std::vector<std::shared_ptr<T>> free;
  };
  std::shared_ptr<State> state_ = std::make_shared<State>();  // On the heap, so that the owner can be moved.
};

// Calls body(i, worker) for every i in [0, n) on up to `threads` threads. The first exception is rethrown here.
template <class Body>
void parallel_for(size_t n, unsigned threads, Body&& body, size_t grain = 1) {
  threads = static_cast<unsigned>(std::min<size_t>(std::max(1u, threads), (n + grain - 1) / grain));
  if (threads <= 1) {
    for (size_t i = 0; i < n; ++i) body(i, 0u);
    return;
  }
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto run = [&](unsigned worker) {
    try {
      for (size_t begin; (begin = next.fetch_add(grain)) < n;)
        for (size_t i = begin; i < std::min(n, begin + grain); ++i) body(i, worker);
    } catch (...) {
      next = n;
      const std::lock_guard lock(error_mutex);
      if (!error) error = std::current_exception();
    }
  };
  std::vector<std::thread> pool;
  for (unsigned t = 1; t < threads; ++t) pool.emplace_back(run, t);
  run(0);
  for (std::thread& t : pool) t.join();
  if (error) std::rethrow_exception(error);
}

}  // namespace waypost
