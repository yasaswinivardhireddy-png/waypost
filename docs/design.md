# Design

Why each part of Waypost works the way it does, and what was tried and dropped.

## The path of a query

```mermaid
flowchart LR
  Q[Question] --> T[WordPiece<br/>C++]
  Q --> A[Analyzer<br/>C++]
  A --> I[Inverted index<br/>BM25]
  T --> E[Retriever<br/>PyTorch to ONNX int8]
  E --> V[HNSW graph<br/>int8 vectors]
  I --> B[Blend]
  V --> B
  B --> R[Reranker reads<br/>the best posts]
  R --> P[Posts]
  B --> W[Random walk over<br/>posts, tags, people]
  W --> K[Ranker] --> H[People who can help]
```

Words and vectors fail in different ways. BM25 finds rare terms such as error codes, but misses "won't turn on" for
"dead". Vectors find paraphrases, but blur rare terms. So both produce candidates, and a slower, more precise model
reads only the best of them.

## Inverted index

**Matching Lucene first.** The analyzer copies Lucene's `EnglishAnalyzer`: Unicode word breaks (UAX #29), possessives,
33 stopwords and the Porter stemmer. That makes the index testable. Its accuracy has to match results that others
published with Lucene, and it does, on all 12 forums. A bug in tokenizing, scoring or evaluation would show up as a gap.

**Storage.** Postings are cut into blocks of 128. Document ids are stored as gaps, and gaps and frequencies are packed
with as many bits as the largest value in the block needs. Four interleaved lanes let SSE unpack four values at once.

**Pruning.** Question titles are fairly long queries: six terms on average, some of them very common.

* The first version was block-max WAND. It scored only a tenth of the documents and was still slower than scoring
  everything, because it spent its time moving and sorting cursors.
* The current version works on windows of 4,096 documents, in the spirit of Block-Max Pruning (SIGIR 2024). For each
  window it adds up the most that every term can contribute. It then visits windows from the most promising down, and
  stops when the best remaining window cannot reach the current top k. Inside a window it adds scores into a small array
  that fits the first-level cache.

**Exactness.** Scores are fixed-point integers. Float sums depend on the order of the terms, and pruning changes that
order. With integers, the pruned result equals the exhaustive one bit for bit, and a test checks exactly that on random
collections.

## WordPiece tokenizer

The usual greedy algorithm looks for the longest piece, and starts over after each one. LinMaxMatch (EMNLP 2021) keeps
failure links in the trie, like Aho-Corasick, and reads every byte once. The trie is a double array, so a step is two
memory reads.

The character classes were not written from the documentation. A script asks Hugging Face's tokenizer about each of the
1.1 million code points and stores the answers. That is why the output is the same on every post of the benchmark.

## Vector index

HNSW is a graph in which every vector links to near neighbors, with a few levels of longer links on top. Search walks
greedily towards the query.

* **int8 vectors** take a quarter of the memory. One scale is used for all vectors, so that dot products stay comparable.
* **Neighbors are chosen for diversity.** A candidate is skipped if it is closer to a neighbor that was already chosen
  than to the node itself. Otherwise clusters lose their links to the rest of the graph.
* **Building in parallel had a race.** A node becomes reachable through its upper level before its lower lists are
  written. Links that other threads added in that moment were overwritten. Recall dropped from 0.998 to 0.984 with 32
  threads. A test with an exact search next to it made this visible.

## Retriever

A six-layer BERT encoder turns a text into a vector: the mean of its token vectors, scaled to length one.

* **Loss.** Contrastive. In a batch of 256 questions, each has to find its own original among 512 posts.
* **Batches from one community.** With mixed batches, telling a cooking question from a database question is too easy.
  Within one community, even random negatives are about the same subject.
* **Hard negatives.** One post per question that BM25 ranks high but that is not a duplicate. The top two BM25 results are
  skipped, because they are often duplicates that nobody marked. Posts in the same group of duplicates never count as
  negatives.
* **Several processes** can train together. Each embeds its share and sees the vectors of all others as negatives.
* **bfloat16 one step at a time.** The first training run ended with vectors that all pointed the same way. `autocast`
  was wrapped around the whole training loop, and it keeps the converted weights until it is left. So every step worked
  with the weights of the first one, while the real weights drifted away. It now wraps a single forward pass, and a test
  checks that the output changes after a step.

### No leaks

* The 12 benchmark forums are not in the training data. Questions whose title also appears in the benchmark were removed.
* Settings were chosen on two other communities (`dba`, `travel`).
* The starting weights were trained on MS MARCO only. The popular `all-MiniLM-L6-v2` would score higher, but its training
  data contains duplicate questions from every Stack Exchange site, the benchmark's included.

## Reranker

A cross-encoder reads the question and a post together, so it can compare them word by word. It is far too slow for all
posts and is used for the best few. The loss is a softmax over one original and five wrong posts.

**The wrong posts decide what it learns.** In the first version they all came from BM25. Its accuracy on held-out groups
went up, and yet it made the search worse. It had found a shortcut. Every wrong post shared many words with the
question, so "shares few words" was a sign of the right one. During search it reads what the retriever found, and there
that rule is wrong. Now most of the wrong posts are mistakes of the trained retriever, the same kind of post that the
reranker sees later (`waypost mine`).

## People search

A strong simple rule is "ask whoever answers most": in the five communities tested, ten members give 28% to 43% of all
answers. A useful system has to beat that.

* **Candidates** come from a random walk over questions, tags and people that keeps returning to the similar questions
  (personalized PageRank), from recent activity, and from activity on the question's tags.
* **Ranking** is a logistic regression with twelve features. Gradient boosting was about as good. The regression won because its
  weights fit in a small file and explain each suggestion.
* **One ranker per community,** trained on that community's past when it is indexed. A single ranker for all was tried
  first. It was trained on `travel` and `dba`, and on `android` it was worse than asking the most active members. Where a
  few members answer almost everything, activity counts more than knowledge of the subject.
* **The walk** uses forward push. Popular tags have thousands of edges, so mass is collected in stages before a node is
  pushed.
* **Newcomers.** The model learns to suggest the same few members. Some places are therefore kept for others. The
  evaluation shows what that costs.

The evaluation replays the past. For each month it only uses what was known when the month began, and then checks who
really answered.

## Sentiment

See the [model cards](model-cards.md) for the numbers and the [risk assessment](risk-assessment.md) for the reasons.

The mood is shown for a discussion as a whole. It does not change the order of the results, and it is never shown for or
used about a person.
