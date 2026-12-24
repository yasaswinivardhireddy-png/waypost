#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace waypost {

// Porter's stemming algorithm (1980) with the two later corrections used by Lucene. Works on lower-case bytes.
void porter_stem(std::string& word);

// Turns text into index terms the way Lucene's EnglishAnalyzer does: Unicode word breaks, possessives removed,
// lower-cased, stopwords removed, stemmed. Matching Lucene lets BM25 be checked against published results.
class Analyzer {
 public:
  template <class Emit>
  void analyze(std::string_view text, Emit&& emit) {
    size_t i = 0;
    while (next_word(text, i)) {
      if (normalize()) emit(std::string_view(word_));
    }
  }
  std::vector<std::string> terms(std::string_view text);

 private:
  bool next_word(std::string_view text, size_t& i);
  bool normalize();  // False when the word is a stopword.

  std::string word_;
};

}  // namespace waypost
