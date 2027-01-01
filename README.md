# Information Retrieval and Recommendation

**Which card answers this question? Which one should this reader try next?** Explore both problems on the same catalog of 96 technical reading cards. Build a search index, train rankers, predict later reading choices and audit the results one query or reader at a time.

[Offline reading room](docs/explorer.html) · [First notebook](notebooks/01_inverted_index.ipynb) · [Experiment guide](docs/reproduce.md) · [Model results](docs/reference/metrics.csv)

## Start without installing anything

Extract the ZIP and open `docs/explorer.html` in your browser. The page contains the catalog, index, model weights and recommendation data. It works locally without a server.

1. Search for **graph embeddings**. Switch between BM25, latent semantic search and the two-tower model. Expand **Why this result?** to see the exact words contributing to the BM25 score.
2. Save two cards. Open **For you**. Move the first slider between suggestions based on shared readers and those based on article text.
3. Increase the diversity penalty to discourage similar cards. Clear the list to see the popularity fallback. Saved cards stay in memory until you reload or close the page.

## Run the Python project

Use Python 3.12. From the directory containing `pyproject.toml` on macOS or Linux, run the following. The [setup guide](docs/reproduce.md) includes Windows commands and a smaller CPU-only PyTorch installation for Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-py312.txt -e ".[lab,dev]"
ir-rec search "ranking documents" --method bm25 --explain
ir-rec recommend --seen D004 D019 --diversity 0.45
ir-rec benchmark --quick
python -m jupyterlab
```

Each notebook has executed outputs and runs independently. NumPy handles indexing, matrix operations, implicit ALS and pairwise reranking. PyTorch trains the dense retriever and pairwise recommendation factors. All examples use the CPU. No external datasets, API keys, vector servers or pretrained downloads are required after setup.

## Pick a path

| Chapter | What you will do |
| --- | --- |
| [01 · Inverted index](notebooks/01_inverted_index.ipynb) | Tokenize text, inspect posting lists and verify Boolean retrieval against a full scan. |
| [02 · Lexical ranking](notebooks/02_lexical_ranking.ipynb) | Decompose TF-IDF cosine and BM25 scores. Change saturation and length normalization. |
| [03 · Evaluation](notebooks/03_evaluation.ipynb) | Work through precision, recall, MRR, MAP and graded NDCG with small examples. |
| [04 · Vectors and fusion](notebooks/04_vectors_and_fusion.ipynb) | Build a latent semantic index with SVD and combine ranked lists. |
| [05 · Dual encoder](notebooks/05_two_towers.ipynb) | Train tied text towers with contrastive learning and in-batch negatives. |
| [06 · Learning to rank](notebooks/06_learning_to_rank.ipynb) | Fit a linear RankNet model and measure the ceiling imposed by the shortlist. |
| [07 · Time splits](notebooks/07_time_splits.ipynb) | Split an event log globally and diagnose future-data leakage and cold starts. |
| [08 · Item neighbors](notebooks/08_item_neighbors.ipynb) | Compare text similarity with collaborative filtering from shared readers. |
| [09 · Implicit ALS](notebooks/09_implicit_als.ipynb) | Derive a weighted least-squares update and fit a new profile with fixed items. |
| [10 · Bayesian personalized ranking](notebooks/10_bpr.ipynb) | Learn pairwise preferences and measure how often a sampled negative becomes a future positive. |
| [11 · Hybrid and diversity](notebooks/11_hybrid_and_diversity.ipynb) | Tune the blend and rerank with maximal marginal relevance, measuring coverage and diversity. |
| [12 · Audit](notebooks/12_audit.ipynb) | Reload saved models, reconstruct rankings and bootstrap paired metric changes. |
| [13 · Retrieval vs reranking](notebooks/13_retrieval_vs_reranking.ipynb) | Detect stale vectors, work through graded NDCG and trace two missed answers from retrieval to the top five. |
| [14 · Cold items](notebooks/14_cold_item_recommendation.ipynb) | Predict a reader’s fifth card, compute a uniform baseline by hand and compare simulated logs. |

## Trace a missed card in v0.2

```bash
python -m ir_recommendation audit --quick
python -m ir_recommendation audit --out runs/my-audit
```

Open `runs/my-audit/report.md` for the full experiment. Follow the links to inspect one candidate’s feature contributions or one reader’s displaced fifth card. Each run creates a fresh directory. The [reproduction guide](docs/reproduce.md#trace-decisions-with-the-audit-command) covers custom CSVs, new seeds and the saved tables.

**Which stage failed?** For Q066, neither retrieval source found either judged answer. For Q055, the direct answer reached the pool but stayed sixth. Widening the pool from 10 to 40 raised mean candidate recall from 0.6944 to 0.8361. All 24 frozen RankNet top fives stayed identical. Check the pool before changing the ranker.

**What did the fifth slot cost?** On simulated logs 121–140, a text-selected replacement raised cold-item recall from 0% to 35.5% for returning readers. Some readers lost a match on a card that others had read. The paired 95% interval for the overall NDCG@5 gain over keeping the list narrowly included zero. Both seed batches are exploratory.

New model bundles check catalog text, order and indexing settings before scoring. The three shipped bundles still work with the original index. After editing indexed text, [rebuild the models](docs/reproduce.md#model-compatibility) before using learned search.

## What the benchmark found

![Mean NDCG at five on the query and recommendation experiments](docs/reference/benchmark.png)

**Search.** On 24 held-out queries, the RankNet reranker averaged 0.735 NDCG@5, rank fusion 0.732 and BM25 0.701. The paired bootstrap interval for RankNet minus BM25 spans zero. The neural retriever learns to match title and body pairs, but those proxy questions transfer poorly to some real phrasings in the written query set.

**Recommendations.** On 198 returning simulated readers, collaborative item similarity reached 0.250 NDCG@5. The 50/50 blend selected in the previous time period reached 0.223, while showing 86.5% of the catalog across readers compared with 77.1% for collaborative similarity alone. The 18 first-time readers are evaluated separately.

The results describe one small, deliberately constructed collection. The three model seeds share the same queries, readers and data splits. These are teaching experiments with manually written relevance judgments and simulated activity. A deployment decision would need independent judgments and observational or experimental evidence from its intended population.

## Use your own CSV data

Try the [sample catalog](examples/catalog.csv) and [event log](examples/events.csv) before substituting your own files.

```bash
ir-rec search "night photography" --catalog examples/catalog.csv --method rrf --json
ir-rec recommend --catalog examples/catalog.csv --method content --seen a1
ir-rec recommend --catalog examples/catalog.csv --events examples/events.csv --user r1 --before 9
```

The catalog requires `item_id,title,summary`. Optional `tags` join the searchable text and `topic` is display metadata. Use unique IDs without whitespace. The events header is `user_id,item_id,time`, with time as an integer. The command line scores custom data locally. The offline page and reference benchmark use the supplied corpus. The implementation uses dense arrays and full-catalog scoring, so keep experiments small.

## Reproduce or extend it

- [Rerun the experiments](docs/reproduce.md) and compare all scores and saved parameters.
- Browse the [package](src/ir_recommendation/), [original datasets](src/ir_recommendation/resources/) and [tests](tests/).
- Inspect [per-reader and per-query lists](docs/reference/rankings.csv), [seed-level metrics](docs/reference/metrics.csv) and [training settings](docs/reference/settings.json).

