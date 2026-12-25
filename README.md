# Waypost

[![CI](https://github.com/yasaswinivardhireddy-png/waypost/actions/workflows/ci.yml/badge.svg)](https://github.com/yasaswinivardhireddy-png/waypost/actions/workflows/ci.yml)

**Search and ranking for community posts. It finds the post that already answers a question, or the people who can.**

Most questions in a community have been asked before, in other words. Waypost finds the earlier post even if it shares no
words with the question. If there is none, it suggests members who are likely to answer. It also shows why each result is
there.

![Search results with explanations, and people who can help](docs/screenshot.png)

* **Engine in C++20:** an inverted index with BM25, a vector index, a tokenizer and random walks on graphs. No search or
  tokenizer library is used.
* **Models in PyTorch:** a retriever, a reranker and a sentiment model, fine-tuned from public checkpoints and served as
  int8 ONNX.
* **Web page in React and TypeScript,** and an HTTP API in Python.
* **Measured in public.** The models were trained in GitHub Actions ([retriever and sentiment](https://github.com/yasaswinivardhireddy-png/waypost/actions/runs/51705032831),
  [reranker](https://github.com/yasaswinivardhireddy-png/waypost/actions/runs/51732861319)), and so was every number below measured ([evaluation](https://github.com/yasaswinivardhireddy-png/waypost/actions/runs/51742778114)).

## Results

### Finding posts

CQADupStack is a public benchmark, part of [BEIR](https://github.com/beir-cellar/beir): 457,199 posts from 12 forums and
13,145 questions whose duplicates are known. The score is nDCG@10, which is 1 if all duplicates come first. The models have
never seen these forums.

| | nDCG@10 |
|---|---:|
| BM25 in Lucene, [published](https://github.com/castorini/anserini) | 0.302 |
| BM25 in Waypost | 0.303 |
| Public models before fine-tuning, whole pipeline | 0.364 |
| Vectors | 0.307 |
| Vectors and BM25 | 0.374 |
| **Vectors, BM25 and reranker** | **0.396** |

Waypost beats BM25 on every forum. The gain is 0.090 on average over all questions (95% confidence interval 0.086 to 0.095).
The settings of the search were chosen on two other communities, `travel` and `dba`.

<details>
<summary>All 12 forums</summary>

| Forum | Posts | Lucene BM25 | Waypost BM25 | Vectors | Blend | Reranked |
|---|---:|---:|---:|---:|---:|---:|
| android | 22,998 | 0.380 | 0.382 | 0.402 | 0.470 | 0.503 |
| english | 40,221 | 0.345 | 0.346 | 0.362 | 0.431 | 0.448 |
| gaming | 45,301 | 0.482 | 0.482 | 0.461 | 0.539 | 0.567 |
| gis | 37,637 | 0.290 | 0.292 | 0.267 | 0.358 | 0.382 |
| mathematica | 16,705 | 0.202 | 0.203 | 0.196 | 0.253 | 0.265 |
| physics | 38,316 | 0.321 | 0.322 | 0.350 | 0.404 | 0.430 |
| programmers | 32,176 | 0.280 | 0.280 | 0.312 | 0.366 | 0.386 |
| stats | 42,269 | 0.271 | 0.273 | 0.269 | 0.334 | 0.354 |
| tex | 68,184 | 0.224 | 0.225 | 0.197 | 0.279 | 0.299 |
| unix | 47,382 | 0.275 | 0.277 | 0.296 | 0.357 | 0.384 |
| webmasters | 17,405 | 0.306 | 0.306 | 0.325 | 0.378 | 0.394 |
| wordpress | 48,605 | 0.248 | 0.249 | 0.251 | 0.321 | 0.339 |
| **Average** | 457,199 | 0.302 | **0.303** | **0.307** | **0.374** | **0.396** |

</details>

### Finding people

For each month of the last year, Waypost suggests ten people for new questions, knowing only what was known when the month
began. The table shows how often one of the ten really answered.

| Way to choose ten people | android | webmasters | stats | travel | dba | Places for the busiest 1% |
|---|---:|---:|---:|---:|---:|---:|
| Most active in the last year | 72.4% | 66.5% | 33.8% | 59.2% | 51.7% | 100% |
| Most active in the last 90 days | 71.7% | 61.9% | 38.7% | 60.5% | 48.7% | 100% |
| Most active on the question's tags | 53.3% | 61.6% | 49.5% | 65.2% | 72.4% | 92% |
| Answered similar questions | 27.6% | 31.2% | 35.6% | 48.6% | 50.9% | 58% |
| Random walk | 41.6% | 45.8% | 42.4% | 60.6% | 60.2% | 77% |
| Walk and ranker | 77.2% | 69.1% | 56.8% | 70.5% | 75.1% | 99% |
| Walk and ranker, 1 place for newcomers | 76.8% | 66.0% | 54.9% | 68.5% | 73.8% | 89% |
| Walk and ranker, 2 places for newcomers | 75.8% | 63.2% | 53.0% | 66.6% | 71.7% | 79% |
| Walk and ranker, 3 places for newcomers | 73.8% | 60.9% | 50.5% | 64.1% | 70.2% | 70% |

Each community trains its own ranker on the year before. `android`, `webmasters` and `stats` were not used during
development. Ten members give 28% to 43% of all answers here, so "ask the most active" is hard to beat.
On `webmasters` the gain could be chance (p = 0.30). Places for newcomers spread the questions over more people and cost a little accuracy.

### Speed

All 457,199 posts in one index, one request at a time, on a GitHub runner with four virtual cores:

| Step | Median | 99th percentile |
|---|---:|---:|
| BM25, top 10 | 0.52 ms | 2.42 ms |
| BM25 without pruning | 1.89 ms | 2.62 ms |
| Vector graph, top 10 (finds 96.5% of the true neighbors) | 0.21 ms | 0.30 ms |
| Vector scan, exact | 18.75 ms | 19.89 ms |
| Whole search without the reranker | 4.1 ms | 7.6 ms |
| **Whole search** | **117 ms** | **141 ms** |

The text index takes 123 MB and is built in 7 s. The vector index takes 242 MB and is built in 39 s.

Pruned BM25 returns exactly the same results as scoring everything. The tokenizer gives the same ids as Hugging Face's on all
457,199 posts.

### Fairness of the sentiment model

The page shows the mood of a discussion. A sentiment model trained on public data also learns who is mentioned in angry
posts. Scores run from -1 to 1. A gap is the average difference between two versions of a sentence that differ only in the
person. Mean and standard deviation of three runs:

| | TF-IDF and logistic regression | Transformer | Transformer with mitigation |
|---|---:|---:|---:|
| Macro recall on tweets (higher is better) | 0.621 | 0.708 ± 0.001 | 0.709 ± 0.002 |
| Macro F1 on Stack Overflow posts (higher is better) | 0.794 | 0.861 ± 0.001 | 0.859 ± 0.005 |
| Gap between African American and European American names | 0.084 | 0.048 ± 0.013 | 0.023 ± 0.004 |
| Gap between women and men | 0.015 | 0.018 ± 0.008 | 0.010 ± 0.003 |
| Gap between the best and the worst treated person | 0.623 | 0.350 ± 0.040 | 0.235 ± 0.054 |
| Neutral statements about a group read as negative | 0.190 | 0.063 ± 0.021 | 0.011 ± 0.002 |
| Gap between the best and the worst treated group | 0.460 | 0.735 ± 0.037 | 0.323 ± 0.079 |

The names, groups and sentences of the audit are not used in training. `waypost audit` fails if a limit is exceeded. See
the [risk assessment](docs/risk-assessment.md) and the [model cards](docs/model-cards.md).

## Try it

You need Python 3.11 or later, Node.js, a C++20 compiler and CMake. Run the commands in the folder of this repository. The
published models are downloaded on first use.

```bash
pip install '.[serve]'
npm ci --prefix ui && npm run build --prefix ui

# Any community from the Stack Exchange data dump works. This one is small.
curl -LO https://archive.org/download/stackexchange/webmasters.stackexchange.com.7z
7z x webmasters.stackexchange.com.7z -odumps/webmasters.stackexchange.com

waypost index dumps/webmasters.stackexchange.com
waypost serve    # http://127.0.0.1:8000, API documentation at /docs
```

| Command | What it does |
|---|---|
| `waypost train retriever` | Trains a model from public data. Also `reranker` and `sentiment` |
| `waypost evaluate android` | Measures search on benchmark forums |
| `waypost audit` | Measures accuracy and bias of the sentiment model |
| `waypost people` | Trains and tests people search |

The tests compare the engine with independent references: Hugging Face's tokenizer, `pytrec_eval`, BM25 written out by hand,
and exact search.

```bash
cmake -B build && cmake --build build && ctest --test-dir build    # engine
pip install '.[dev,serve,train]' && pytest                         # Python
npm test --prefix ui                                               # web page
```

## How it works

```mermaid
flowchart LR
  Q[Question] --> I[BM25 index]
  Q --> V[Vector graph]
  I --> B[Blend] --> R[Reranker] --> P[Posts, with reasons]
  V --> B --> W[Random walk over<br/>posts, tags, people] --> K[Ranker] --> H[People]
```

[Design](docs/design.md) explains each part, what was tried and what was dropped.

| Folder | Content |
|---|---|
| [engine](engine) | C++ engine and its tests |
| [waypost](waypost) | Python package: models, training, evaluation, API |
| [ui](ui) | Web page |
| [results](results) | Measured results as JSON |

## Limits

* English only.
* Two questions count as duplicates only if a user marked them. Many real duplicates are not marked, so the scores are lower
  than what a person would see.
* People search learns from who answered in the past, and that is not always who could have answered.
* The mood is an estimate. It is never shown for a single person.

## License

The code is under the [MIT license](LICENSE). Posts and training pairs come from the
[Stack Exchange data dump](https://archive.org/details/stackexchange) (CC BY-SA 4.0). The published models are derived from
[MiniLM checkpoints](docs/model-cards.md) under Apache 2.0 and MIT.

Built with GitHub Copilot.
