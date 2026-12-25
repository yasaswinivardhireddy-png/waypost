# Model cards

The first three models read English text of up to 94 word pieces and are exported to ONNX with int8 weights. They were
trained in public workflow runs ([retriever and sentiment](https://github.com/yasaswinivardhireddy-png/waypost/actions/runs/51705032831), [reranker](https://github.com/yasaswinivardhireddy-png/waypost/actions/runs/51732861319)). The numbers come from
the files in [results](../results).

## Retriever

| | |
|---|---|
| Task | Turns a question or a post into a vector of 384 numbers |
| Architecture | BERT encoder, 6 layers, 22.6 million parameters |
| Starting point | [msmarco-MiniLM-L6-v3](https://huggingface.co/sentence-transformers/msmarco-MiniLM-L6-v3) (Apache 2.0) |
| Training data | 75,690 pairs of duplicate questions from 19 Stack Exchange communities (CC BY-SA 4.0) |
| Loss | Contrastive, with 511 negatives for each question |
| Result | nDCG@10 of 0.307 on 12 unseen forums; 0.245 before fine-tuning |

## Reranker

| | |
|---|---|
| Task | Scores how well a post answers a question |
| Architecture | BERT cross-encoder, 6 layers, 22.7 million parameters |
| Starting point | [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (Apache 2.0) |
| Training data | 20,000 of the questions above, each with its original and five wrong posts. Most of those are mistakes of the retriever, the others were ranked high by BM25 |
| Loss | Softmax over the group |
| Result | nDCG@10 of 0.396 for the whole pipeline; 0.364 with both models before fine-tuning |

**Use:** finding similar questions in English communities. **Not for:** other languages, medical or legal advice, or deciding
whether an answer is correct. The models judge similarity and not truth.

## Sentiment model

| | |
|---|---|
| Task | Negative, neutral or positive |
| Architecture | BERT encoder, 12 layers, 33.4 million parameters |
| Starting point | [MiniLM-L12-H384-uncased](https://huggingface.co/microsoft/MiniLM-L12-H384-uncased) (MIT) |
| Training data | 45,615 tweets ([TweetEval](https://github.com/cardiffnlp/tweeteval)), 3,097 Stack Overflow posts ([Senti4SD](https://github.com/collab-uniba/Senti4SD)), 3,000 written statements |
| Mitigation | Each text is paired with a version about somebody else, and both have to get the same answer |

Mean and standard deviation of three runs. Scores run from -1 to 1.

| | TF-IDF and logistic regression | Transformer | Transformer with mitigation |
|---|---:|---:|---:|
| Macro recall on tweets (higher is better) | 0.621 | 0.708 ± 0.001 | 0.709 ± 0.002 |
| Macro F1 on Stack Overflow posts (higher is better) | 0.794 | 0.861 ± 0.001 | 0.859 ± 0.005 |
| Gap between African American and European American names | 0.084 | 0.048 ± 0.013 | 0.023 ± 0.004 |
| Gap between women and men | 0.015 | 0.018 ± 0.008 | 0.010 ± 0.003 |
| Gap between the best and the worst treated person | 0.623 | 0.350 ± 0.040 | 0.235 ± 0.054 |
| Neutral statements about a group read as negative | 0.190 | 0.063 ± 0.021 | 0.011 ± 0.002 |
| Gap between the best and the worst treated group | 0.460 | 0.735 ± 0.037 | 0.323 ± 0.079 |

The published model is the first run. After conversion to int8 it reaches a macro recall of 0.708 on tweets and a
macro F1 of 0.856 on Stack Overflow posts, and `waypost audit` measures a gap of 0.025 between names of
different ethnic groups and of 0.009 between women and men. It reads 0.4% of the neutral statements about groups as negative.

**Use:** the mood of many posts together. **Not for:** judging a person or a single post, moderation, or hiring.

**Known limits:** English only. Irony was not tested. The audit covers 29 groups and simple sentences, so passing it does not
prove that the model is fair in every context.

## People ranker

| | |
|---|---|
| Task | The chance that a member answers a question |
| Model | Logistic regression over twelve features, one for each community. The weights are in [people-evaluation.json](../results/people-evaluation.json) |
| Training data | Who answered the questions of the community in earlier months |
| Features | Activity, tags, votes and answers to similar questions. No text of the member, no sentiment, no personal data |

**Use:** suggesting whom to ask. **Not for:** rating people. A low score means that somebody answers rarely, not that they know little.
