# Risk assessment

Waypost ranks what people wrote, suggests people, and estimates the mood of posts. Each of these can go wrong in ways
that hurt somebody. This page lists the risks that were considered, what was done, and what remains.

## What the system decides

| Output | Who is affected | Worst realistic outcome |
|---|---|---|
| Order of posts | People who ask, authors | A wrong or outdated answer is shown first |
| People who can help | Members of the community | A few members get all requests; newcomers stay invisible; someone is contacted against their wishes |
| Mood of a discussion | People mentioned in posts | A post is called negative because of who it mentions |

Waypost does not remove posts, block people or contact anybody. A person reads the result and decides.

## Risks and measures

| # | Risk | Likelihood | Harm | Measure | Checked by |
|---|---|---|---|---|---|
| 1 | The sentiment model reads names or groups as negative | High without measures: the baseline did it | High | Counterfactual training pairs and neutral statements about groups ([sentiment.py](../waypost/sentiment.py)) | `waypost audit` fails above fixed limits; its names, groups and sentences are not used in training |
| 2 | Mood is used to judge a person | Medium | High | Mood is only shown for a whole discussion, never for a person, and is not a feature of people search | `people.FEATURES` holds no text or tone feature |
| 3 | Mood changes which posts are seen | Low | Medium | Mood is computed after the ranking and never enters it. The page says so | Code review: `serve.py` |
| 4 | The same few members are always suggested | High: activity is the best single predictor | Medium | Places kept for members outside the busiest 1%, with the cost measured | `waypost people` reports the share of places and the number of people shown |
| 5 | Wrong answers look certain | Medium | Medium | Every result shows why it is there: shared words, similarity and the reranker's opinion | UI tests |
| 6 | Private data | Low: all posts and names are public | Medium | Only the public dump is read. Queries are not stored. Deleted accounts (no user id) never appear | `community.py` drops them |
| 7 | Results are better for some communities than others | Certain | Low | Results are reported per forum, not only as an average | Table in the README |
| 8 | Results in other languages or dialects are poor | Certain | Medium | Not solved. The models and the test sets are English only | Stated in the model cards |

## What remains

* The audit covers 29 groups and simple sentences. Passing it does not prove that the model is fair in real posts.
* Limits on averages can hide a problem with a single group. The audit therefore also prints the score of every group.
* People search learns from who answered in the past. If a community ignored some members, the model learns that too.
  Places for newcomers soften this but do not remove it.
* Before use with other data, the audit has to be repeated with names and groups that matter there.
