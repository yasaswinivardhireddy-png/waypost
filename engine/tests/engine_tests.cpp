#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>

#include "waypost/analyzer.hpp"
#include "waypost/graph.hpp"
#include "waypost/inverted_index.hpp"
#include "waypost/unicode.hpp"
#include "waypost/vector_index.hpp"
#include "waypost/wordpiece.hpp"

using namespace waypost;

namespace {

struct Texts {
  explicit Texts(const std::vector<std::string>& items) {
    for (const std::string& s : items) {
      bytes += s;
      offsets.push_back(bytes.size());
    }
  }
  TextBatch batch() const { return {bytes.data(), offsets.data(), offsets.size() - 1}; }
  std::string bytes;
  std::vector<uint64_t> offsets = {0};
};

// Text with a skewed word distribution, so that some terms fill many blocks and most fill none.
std::vector<std::string> random_texts(size_t n, uint32_t vocabulary, unsigned seed) {
  std::mt19937 random(seed);
  std::vector<std::string> out(n);
  for (std::string& s : out) {
    const int words = static_cast<int>(random() % 40);
    for (int w = 0; w < words; ++w) {
      const double u = (random() % 1'000'000 + 1) / 1'000'001.0;
      s += "w" + std::to_string(static_cast<uint32_t>(std::pow(u, 3) * vocabulary)) + "x ";
    }
  }
  return out;
}

std::vector<float> random_unit_vectors(size_t n, size_t dimensions, unsigned seed) {
  std::mt19937 random(seed);
  std::normal_distribution<float> normal;
  // A few shared directions give the clusters that real embeddings have.
  std::vector<float> centers(20 * dimensions), v(n * dimensions);
  for (float& c : centers) c = normal(random);
  for (size_t i = 0; i < n; ++i) {
    const float* center = &centers[random() % 20 * dimensions];
    float norm = 0;
    for (size_t d = 0; d < dimensions; ++d) norm += std::pow(v[i * dimensions + d] = center[d] + normal(random), 2.f);
    for (size_t d = 0; d < dimensions; ++d) v[i * dimensions + d] /= std::sqrt(norm);
  }
  return v;
}

void expect_same(const std::vector<Hit>& a, const std::vector<Hit>& b) {
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].id, b[i].id) << "at rank " << i;
    EXPECT_EQ(a[i].score, b[i].score) << "at rank " << i;
  }
}

std::string temporary(const char* name) { return (std::filesystem::temp_directory_path() / name).string(); }

const char kVocabulary[] = "[PAD]\n[UNK]\n[CLS]\n[SEP]\na\nabc\nabcd\n##b\n##bc\n##c\n##cd\n##d\nun\n##aff\n##able\nwant\n##ed\n,\n#\n##z\n\xE4\xB8\xAD\ncafe\n";

std::vector<int32_t> tokenize(std::string_view text, size_t limit = 100) {
  static const WordPiece tokenizer(kVocabulary);
  std::vector<int32_t> out;
  tokenizer.encode(text, limit, out);
  return out;
}

}  // namespace

TEST(Unicode, DecodesAndRejectsMalformedBytes) {
  std::string s;
  for (uint32_t cp : {0x41u, 0xE9u, 0x20ACu, 0x1F600u}) append_utf8(s, cp);
  size_t i = 0;
  EXPECT_EQ(decode_utf8(s, i), 0x41u);
  EXPECT_EQ(decode_utf8(s, i), 0xE9u);
  EXPECT_EQ(decode_utf8(s, i), 0x20ACu);
  EXPECT_EQ(decode_utf8(s, i), 0x1F600u);
  EXPECT_EQ(i, s.size());
  for (std::string_view bad : {"\xC0\x80", "\xED\xA0\x80", "\xF5\x80\x80\x80", "\xE2\x82", "\x80"}) {
    i = 0;
    EXPECT_EQ(decode_utf8(bad, i), kReplacement);
    EXPECT_EQ(i, 1u);
  }
}

TEST(Analyzer, FollowsLucenesEnglishAnalyzer) {
  Analyzer a;
  using V = std::vector<std::string>;
  EXPECT_EQ(a.terms("The Android's batteries are DRAINING quickly!"), (V{"android", "batteri", "drain", "quickli"}));
  EXPECT_EQ(a.terms("node.js 3.14 can't foo_bar wi-fi a:b"), (V{"node.j", "3.14", "can't", "foo_bar", "wi", "fi", "a:b"}));
  EXPECT_EQ(a.terms("... ___ -- 's"), (V{"s"}));
  EXPECT_EQ(a.terms("\xC3\x89" "COLE \xE4\xB8\xAD\xE6\x96\x87"), (V{"\xC3\xA9" "cole", "\xE4\xB8\xAD", "\xE6\x96\x87"}));
  EXPECT_TRUE(a.terms("").empty());
}

TEST(Porter, StemsTheExamplesFromThePaper) {
  const std::pair<const char*, const char*> cases[] = {
      {"caresses", "caress"}, {"ponies", "poni"},       {"ties", "ti"},        {"cats", "cat"},         {"feed", "feed"},
      {"agreed", "agre"},     {"plastered", "plaster"}, {"motoring", "motor"}, {"sing", "sing"},        {"conflated", "conflat"},
      {"hopping", "hop"},     {"falling", "fall"},      {"filing", "file"},    {"happy", "happi"},      {"sky", "sky"},
      {"relational", "relat"}, {"vietnamization", "vietnam"}, {"triplicate", "triplic"}, {"electrical", "electr"}, {"adoption", "adopt"},
      {"revival", "reviv"},   {"probate", "probat"},    {"controll", "control"}, {"roll", "roll"},      {"is", "is"}};
  for (const auto& [word, stem] : cases) {
    std::string w = word;
    porter_stem(w);
    EXPECT_EQ(w, stem) << word;
  }
}

TEST(WordPiece, TakesTheLongestPieces) {
  EXPECT_EQ(tokenize("abc"), (std::vector<int32_t>{5}));
  EXPECT_EQ(tokenize("abcd"), (std::vector<int32_t>{6}));
  EXPECT_EQ(tokenize("abcz"), (std::vector<int32_t>{5, 19}));
  EXPECT_EQ(tokenize("abcdd"), (std::vector<int32_t>{6, 11}));
  EXPECT_EQ(tokenize("abdc"), (std::vector<int32_t>{4, 7, 11, 9}));
  EXPECT_EQ(tokenize("UNaffable,  wanted"), (std::vector<int32_t>{12, 13, 14, 17, 15, 16}));
  EXPECT_EQ(tokenize("Caf\xC3\xA9"), (std::vector<int32_t>{21}));
}

TEST(WordPiece, ReplacesWordsItCannotSpell) {
  EXPECT_EQ(tokenize("abcq"), (std::vector<int32_t>{1}));
  EXPECT_EQ(tokenize("a q a"), (std::vector<int32_t>{4, 1, 4}));
  EXPECT_EQ(tokenize("##b"), (std::vector<int32_t>{18, 18, 1}));
  EXPECT_EQ(tokenize("a\xE4\xB8\xAD" "a"), (std::vector<int32_t>{4, 20, 4}));
  EXPECT_EQ(tokenize("a" + std::string(99, 'b')).size(), 100u);
  EXPECT_EQ(tokenize("a" + std::string(100, 'b')), (std::vector<int32_t>{1}));
}

TEST(WordPiece, StopsAtTheLimit) {
  EXPECT_EQ(tokenize("a a a a", 2), (std::vector<int32_t>{4, 4}));
  EXPECT_EQ(tokenize("abdc", 3), (std::vector<int32_t>{4, 7, 11}));
  EXPECT_TRUE(tokenize("a", 0).empty());
}

class IndexSearch : public testing::TestWithParam<std::tuple<size_t, uint32_t, size_t>> {};

// The property that makes pruning safe: skipping documents never changes the result, not even a rounding error.
TEST_P(IndexSearch, PruningGivesExactlyTheExhaustiveResult) {
  const auto [documents, vocabulary, k] = GetParam();
  const Texts texts(random_texts(documents, vocabulary, 1));
  const InvertedIndex index = InvertedIndex::build(texts.batch(), {}, 4);
  std::mt19937 random(2);
  for (const std::string& query : random_texts(60, vocabulary, 3)) {
    const std::string q = query.substr(0, random() % 60);
    expect_same(index.search(q, k), index.search_exhaustive(q, k));
    const uint32_t low = random() % (index.documents() + 1), high = low + random() % (index.documents() + 1);
    expect_same(index.search(q, k, low, high), index.search_exhaustive(q, k, low, high));
  }
}
INSTANTIATE_TEST_SUITE_P(Sizes, IndexSearch,
                         testing::Values(std::tuple{0, 10u, 10}, std::tuple{1, 10u, 10}, std::tuple{127, 5u, 3}, std::tuple{128, 5u, 1},
                                         std::tuple{129, 5u, 500}, std::tuple{3000, 30u, 10}, std::tuple{20000, 3000u, 10},
                                         std::tuple{20000, 200u, 100}, std::tuple{60000, 400u, 10}));

TEST(Index, ScoresWithBm25) {
  const Texts texts({"red fish", "blue fish fish", "red red bird", "green tree"});
  const InvertedIndex index = InvertedIndex::build(texts.batch(), {1.2f, 0.75f}, 1);
  const std::vector<Hit> hits = index.search("fish", 10);
  ASSERT_EQ(hits.size(), 2u);
  const double idf = std::log(1 + (4 - 2 + 0.5) / 2.5), average = 10 / 4.0;
  EXPECT_EQ(hits[0].id, 1u);
  EXPECT_NEAR(hits[0].score, idf * 2 / (2 + 1.2 * (0.25 + 0.75 * 3 / average)), 1e-5);
  EXPECT_NEAR(hits[1].score, idf * 1 / (1 + 1.2 * (0.25 + 0.75 * 2 / average)), 1e-5);
  EXPECT_NEAR(index.search("fish fish", 1)[0].score, 2 * hits[0].score, 3.f / 65536);  // Scores are fixed-point.
  EXPECT_TRUE(index.search("the of unseen", 10).empty());
}

TEST(Index, ReadsLittleForSelectiveQueries) {
  const Texts texts(random_texts(100000, 3000, 5));
  const InvertedIndex index = InvertedIndex::build(texts.batch(), {}, 4);
  SearchStats pruned, full;
  index.search("w0x w900x w2500x", 10, 0, UINT32_MAX, &pruned);
  index.search_exhaustive("w0x w900x w2500x", 10, 0, UINT32_MAX, &full);
  EXPECT_EQ(full.read, full.matched);
  EXPECT_LT(pruned.read * 2, full.read);
}

TEST(Index, DoesNotDependOnTheNumberOfThreads) {
  const Texts texts(random_texts(5000, 500, 6));
  const std::string a = temporary("waypost_a.idx"), b = temporary("waypost_b.idx");
  InvertedIndex::build(texts.batch(), {}, 1).save(a);
  InvertedIndex::build(texts.batch(), {}, 7).save(b);
  std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
  const std::string sa((std::istreambuf_iterator<char>(fa)), {}), sb((std::istreambuf_iterator<char>(fb)), {});
  EXPECT_TRUE(sa == sb);
}

TEST(Index, SurvivesSavingAndDetectsDamage) {
  const Texts texts(random_texts(3000, 300, 7));
  const std::string path = temporary("waypost_c.idx");
  const InvertedIndex index = InvertedIndex::build(texts.batch(), {}, 2);
  index.save(path);
  const InvertedIndex loaded = InvertedIndex::load(path);
  expect_same(loaded.search("w1x w20x w7x", 20), index.search("w1x w20x w7x", 20));
  EXPECT_EQ(loaded.postings(), index.postings());

  std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
  f.seekp(5000);
  f.put('\x5A');
  f.close();
  EXPECT_THROW(InvertedIndex::load(path), std::runtime_error);
  std::filesystem::resize_file(path, 1000);
  EXPECT_THROW(InvertedIndex::load(path), std::runtime_error);
  EXPECT_THROW(VectorIndex::load(path), std::runtime_error);
}

TEST(Index, ExplainsAScore) {
  const Texts texts(random_texts(2000, 100, 8));
  const InvertedIndex index = InvertedIndex::build(texts.batch(), {}, 2);
  for (const Hit& h : index.search("w3x w9x w3x w50x", 5)) {
    float sum = 0;
    for (const TermScore& t : index.explain("w3x w9x w3x w50x", h.id)) sum += t.score;
    EXPECT_NEAR(sum, h.score, 1e-4);
    float direct = 0;
    index.score("w3x w9x w3x w50x", &h.id, 1, &direct);
    EXPECT_EQ(direct, h.score);
  }
}

TEST(Vectors, GraphFindsTheTrueNeighbors) {
  constexpr size_t n = 5000, dimensions = 48, k = 10;
  const std::vector<float> v = random_unit_vectors(n, dimensions, 1), q = random_unit_vectors(100, dimensions, 1);
  for (unsigned threads : {1u, 8u}) {
    const VectorIndex index = VectorIndex::build(v.data(), n, dimensions, {}, threads);
    size_t found = 0;
    for (size_t i = 0; i < 100; ++i) {
      const auto exact = index.scan(&q[i * dimensions], k, 0, n), approximate = index.search(&q[i * dimensions], k, 100);
      ASSERT_EQ(approximate.size(), k);
      for (const Hit& h : approximate) found += std::any_of(exact.begin(), exact.end(), [&](const Hit& e) { return e.id == h.id; });
    }
    EXPECT_GE(found, 980u) << threads << " threads";
  }
}

TEST(Vectors, Int8KeepsSimilarities) {
  constexpr size_t n = 300, dimensions = 100;
  const std::vector<float> v = random_unit_vectors(n, dimensions, 3);
  const VectorIndex index = VectorIndex::build(v.data(), n, dimensions, {}, 2);
  for (const Hit& h : index.scan(v.data(), n, 0, n)) {
    const float exact = std::inner_product(v.begin(), v.begin() + dimensions, v.begin() + h.id * dimensions, 0.f);
    EXPECT_NEAR(h.score, exact, 0.02f);
  }
  EXPECT_EQ(index.scan(v.data(), 1, 0, n)[0].id, 0u);
}

TEST(Vectors, HandlesSmallSetsRangesAndSaving) {
  const std::vector<float> v = random_unit_vectors(3, 8, 4);
  EXPECT_TRUE(VectorIndex::build(v.data(), 0, 8, {}, 1).search(v.data(), 5, 10).empty());
  const VectorIndex index = VectorIndex::build(v.data(), 3, 8, {}, 4);
  EXPECT_EQ(index.search(v.data(), 5, 10).size(), 3u);
  EXPECT_EQ(index.scan(v.data(), 5, 1, 99).size(), 2u);
  const std::string path = temporary("waypost_v.idx");
  index.save(path);
  expect_same(VectorIndex::load(path).search(v.data(), 3, 10), index.search(v.data(), 3, 10));
}

TEST(GraphWalk, ForwardPushApproachesPowerIteration) {
  std::mt19937 random(9);
  constexpr uint32_t n = 500;
  std::vector<uint32_t> from, to;
  std::vector<float> w;
  for (int e = 0; e < 3000; ++e) {
    from.push_back(random() % (n - 5));  // The last five nodes stay unconnected.
    to.push_back(random() % (n - 5));
    w.push_back(1.f + random() % 4);
  }
  const Graph graph(n, from.size(), from.data(), to.data(), w.data());
  const uint32_t seeds[] = {3, 40};
  const float weights[] = {2.f, 1.f};
  std::vector<double> start(n, 0);
  start[3] = 2.0 / 3;
  start[40] = 1.0 / 3;
  const std::vector<double> exact = graph.pagerank(start, 0.15, 300);
  EXPECT_NEAR(std::accumulate(exact.begin(), exact.end(), 0.0), 1, 1e-9);
  const std::vector<Hit> pushed = graph.personalized(seeds, weights, 2, {0.15f, 1e-9f}, n, 0, n);
  ASSERT_GT(pushed.size(), 400u);
  for (const Hit& h : pushed) EXPECT_NEAR(h.score, exact[h.id], 1e-6);
  for (const Hit& h : graph.personalized(seeds, weights, 2, {}, 5, 100, 200)) EXPECT_TRUE(h.id >= 100 && h.id < 200);
}

TEST(GraphWalk, StaysLocalAndRejectsBadInput) {
  // A long path: with a loose tolerance the walk must stop close to the seed.
  std::vector<uint32_t> from, to;
  for (uint32_t i = 0; i + 1 < 10000; ++i) {
    from.push_back(i);
    to.push_back(i + 1);
  }
  const std::vector<float> w(from.size(), 1.f);
  const Graph path(10000, from.size(), from.data(), to.data(), w.data());
  const uint32_t seed = 5000;
  const float one = 1, zero = 0;
  uint64_t pushes = 0;
  const auto near = path.personalized(&seed, &one, 1, {0.15f, 1e-4f}, 10000, 0, 10000, &pushes);
  EXPECT_LT(near.size(), 200u);
  EXPECT_LT(pushes, 5000u);
  EXPECT_EQ(near[0].id, seed);
  EXPECT_TRUE(path.personalized(&seed, &zero, 1, {}, 5, 0, 10000).empty());
  const uint32_t missing = 10000;
  EXPECT_THROW(path.personalized(&missing, &one, 1, {}, 5, 0, 10000), std::out_of_range);
  EXPECT_THROW(Graph(1, 1, &seed, &seed, &one), std::out_of_range);
}
