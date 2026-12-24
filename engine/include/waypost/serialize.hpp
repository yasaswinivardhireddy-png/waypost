#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace waypost {

inline uint64_t hash_bytes(const void* data, size_t n, uint64_t h = 14695981039346656037ull) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (; n >= 8; p += 8, n -= 8) {
    uint64_t word;
    std::memcpy(&word, p, 8);
    h = (h ^ word) * 1099511628211ull;
    h ^= h >> 32;
  }
  for (; n > 0; ++p, --n) h = (h ^ *p) * 1099511628211ull;
  return h ^ h >> 29;
}

// Files hold a tag, the raw arrays, each with its element count, and a checksum over everything before it.
class Writer {
 public:
  Writer(const std::string& path, std::string_view tag) : out_(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary) {
    if (!out_) throw std::runtime_error("cannot write " + path);
    raw(tag.data(), tag.size());
  }
  template <class T>
  void value(const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    raw(&v, sizeof v);
  }
  template <class Container>
  void array(const Container& c) {
    static_assert(std::is_trivially_copyable_v<typename Container::value_type>);
    value(static_cast<uint64_t>(c.size()));
    raw(c.data(), c.size() * sizeof(typename Container::value_type));
  }
  void finish() {
    const uint64_t sum = checksum_;
    out_.write(reinterpret_cast<const char*>(&sum), sizeof sum);
    if (!out_.flush()) throw std::runtime_error("the disk is full or the file cannot be written");
  }

 private:
  void raw(const void* data, size_t n) {
    checksum_ = hash_bytes(data, n, checksum_);
    out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
  }
  std::ofstream out_;
  uint64_t checksum_ = 14695981039346656037ull;
};

class Reader {
 public:
  Reader(const std::string& path, std::string_view tag) : in_(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary | std::ios::ate) {
    if (!in_) throw std::runtime_error("cannot read " + path);
    left_ = static_cast<uint64_t>(in_.tellg());
    in_.seekg(0);
    std::string found(tag.size(), '\0');
    raw(found.data(), found.size());
    if (found != tag) throw std::runtime_error(path + " is not a Waypost file of the expected kind");
  }
  template <class T>
  T value() {
    T v;
    raw(&v, sizeof v);
    return v;
  }
  template <class Container>
  void array(Container& c) {
    const auto n = value<uint64_t>();
    if (n > left_ / sizeof(typename Container::value_type)) throw std::runtime_error("the file is damaged");
    c.resize(static_cast<size_t>(n));
    raw(c.data(), c.size() * sizeof(typename Container::value_type));
  }
  void finish() {
    const uint64_t expected = checksum_;
    if (value<uint64_t>() != expected || left_ != 0) throw std::runtime_error("the file is damaged");
  }

 private:
  void raw(void* data, size_t n) {
    if (n > left_ || !in_.read(static_cast<char*>(data), static_cast<std::streamsize>(n))) throw std::runtime_error("the file is damaged");
    left_ -= n;
    checksum_ = hash_bytes(data, n, checksum_);
  }
  std::ifstream in_;
  uint64_t left_ = 0;
  uint64_t checksum_ = 14695981039346656037ull;
};

}  // namespace waypost
