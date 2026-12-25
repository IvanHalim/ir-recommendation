# Running and auditing the lab

## Install

Start in the extracted folder containing `pyproject.toml`. The reference environment runs Python 3.12 on Linux CPU. The constraints file pins direct dependencies for that Python version. It is not a complete lockfile. Installation requires a connection to package repositories. The models, reading cards and event data are included in the ZIP.

### macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Linux you can install the CPU build of PyTorch first.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
```

On either platform continue with

```bash
python -m pip install -c constraints-py312.txt -e ".[lab,dev]"
python -m pip check
python -m jupyterlab
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c constraints-py312.txt -e ".[lab,dev]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m jupyterlab
```

The remaining commands use the environment’s Python. If your environment is inactive, replace `python` with `.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on macOS and Linux. Launch JupyterLab from the repository root. If imports fail, verify the selected kernel with `import sys` and `print(sys.executable)` in a cell.

## Query the bundled models

```bash
python -m ir_recommendation search "graphs and communities" --method lsa
python -m ir_recommendation search "ranking documents" --method two_tower --weights docs/reference/weights/models-7.npz
python -m ir_recommendation search "missing links" --method ranknet --weights docs/reference/weights/models-7.npz
python -m ir_recommendation recommend --user U003 --top 4
python -m ir_recommendation recommend --seen D004 D019 --weight 0.5 --diversity 0.45 --json
```

Use `--explain` with any search method to display BM25 evidence separately from the active model's score. Search ignores unidentified tokens. A query with no vocabulary overlap returns an empty list. An output ID identifies a catalog row. Exact ties break by catalog order.

For the supplied event log, recommendations default to ticks below 200. Custom logs default to all available rows. Use `--before N` for an exclusive cutoff. Use `--user` to load a known reader and `--seen` to add extra item IDs. Omit both for the new-reader fallback. `--weight` is the proportion of content similarity in a hybrid score. `--diversity` affects the order after scoring. The printed score remains the original relevance score. CLI recommendation methods are `popular`, `content`, `item_knn` and `hybrid`. ALS and BPR are available through the notebooks, benchmark and saved Python models.

The CSV importer expects UTF-8, a header and standard quoting. The catalog accepts optional topic and tags fields. Include a matching event log for custom collaborative recommendations. To work with text alone use `--method content --seen ITEM_ID`. The code builds dense reader–item and item–item matrices and should be used with small datasets.

## Rebuild the experiment

```bash
python -m ir_recommendation benchmark --quick
python -m ir_recommendation benchmark --seeds 7 19 41 --out runs/reproduction
python tools/compare_runs.py runs/reproduction
python tools/build_demo.py --weights runs/reproduction/weights/models-7.npz --out runs/explorer.html
python tools/make_events.py --out runs/rebuilt-events.csv
```

The benchmark requires a new output directory. Without `--out` it creates a timestamped directory. The quick run shortens training and uses one seed by default. Only a full run with the original seed order is comparable to the shipped tables. The event generator also requires a fresh output path.

For closer numerical reproduction set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 before starting Python. The benchmark uses one PyTorch thread. Floating-point results can differ across hardware and packages. The comparison checks rankings and identifiers exactly, and numeric parameters and scores with absolute tolerance 1e-6 and relative tolerance 1e-5.

| Output | Unit of observation |
| --- | --- |
| [rankings.csv](reference/rankings.csv) | One five-item ranking or shorter per query or reader, method and seed. IDs are space separated. |
| [metrics.csv](reference/metrics.csv) | Macro means by task, cohort, method and seed. Coverage is calculated once over the cohort. |
| [settings.json](reference/settings.json) | Test period, seed list, training mode, validation blend scores and selected reranking epoch. |
| [weights](reference/weights/) | Each seed bundle stores vocabulary, item and warm reader IDs, text embeddings, document vectors, linear weights, ALS and BPR factors and training histories. |
| [benchmark.png](reference/benchmark.png) | Mean NDCG@5 for new queries and returning readers. |

Use the model only with its original vocabulary, item order and text. The loader checks IDs and vocabulary. Editing the text while retaining those IDs could still invalidate the learned representations.

```python
from ir_recommendation.archive import restore
from ir_recommendation.data import catalog
from ir_recommendation.retrieval import Index

index = Index(catalog())
models = restore("docs/reference/weights/models-7.npz", index)
for i in models.reranker.rank(index, "semantic search", k=3):
    print(index.items[i].title)
print(models.als.users.shape, models.bpr.items.shape)
```

## What the numbers mean

### Retrieval

The [catalog](../src/ir_recommendation/resources/catalog.csv) contains 96 original technical reading cards with eight in each of 12 topics. Each term in a title counts twice. Terms from tags and summaries count once. Topic labels are excluded from retrieval. The English tokenizer normalizes Unicode, lowercases words and removes a short function-word list. It performs no stemming. The index is built from the complete catalog, assumed available from the start.

The [72 queries](../src/ir_recommendation/resources/queries.csv) have [190 relevance judgments](../src/ir_recommendation/resources/qrels.csv) written for this project. Grade 3 means a direct answer, 2 useful context and 1 related material. Unlisted cards score zero even though the labels may miss useful answers. There are 36 training, 12 validation and 24 test queries. Queries are disjoint across partitions. Cards can recur.

- TF-IDF uses smoothed inverse frequency and cosine similarity. BM25 uses k1 of 1.4 and b of 0.75. Each distinct query term casts one BM25 vote.
- LSA projects TF-IDF onto 20 right singular directions. RRF fuses up to 20 positive-scoring entries each from BM25 and LSA using 1 / (20 + rank).
- The dual encoder shares a 32-dimensional word table and trains for 70 epochs on title and body pairs, with temperature 0.12. All other documents in the batch are negatives. Related cards may therefore conflict.
- RankNet reranks up to 20 fusion candidates. Training pairs have unequal grades. Features include normalized lexical scores, LSA, title overlap, token coverage and normalized fusion. The model uses validation pair loss for epoch selection over 100 updates.

### Recommendation

The [event log](../src/ir_recommendation/resources/events.csv) contains simulated positive feedback. It has no real identities or measured user behavior. The [generator](../tools/make_events.py) uses seed 2718, two topic preferences per reader, item popularity, period-specific trends and a staggered start for interaction activity. Article text is available before any reads. Training collapses repeated positive events to one binary entry.

| Stage | Visible events | Held-out events | Readers with history | First-time readers |
| --- | ---: | ---: | ---: | ---: |
| Validation, ticks 100–199 | 1,800 | 594 | 180 | 18 |
| Test, ticks 200–299 | 2,394 | 648 | 198 | 18 |

Validation selects a content weight from 0, 0.25, 0.5, 0.75 and 1 using returning-reader NDCG@5. The model then refits on all visible events before tick 200. Every reader receives one list for three future choices. Past reads are masked. No information from a later reader event is required to construct a training example.

Item similarities use cosine on binary reader vectors, shrunk by overlap / (overlap + 5). Content uses TF-IDF cosine. Hybrid scores scale each component by the best unseen score, then mix the two. MMR discounts the highest similarity to already selected cards with a penalty of 0.45 after the first pick. When no history is available, methods start with popularity. MMR can still diversify those results.

Implicit ALS uses 16 factors, confidence increment 15, regularization 0.5 and 12 passes. BPR uses 16 factors, four uniformly sampled unseen alternatives per positive and 55 epochs. Hidden positives may be sampled as alternatives since their future status is unknown during training. These methods score returning readers using their fixed training factors. Items with no interactions receive zero collaborative factor vectors.

### Metrics and limits

All cutoffs are five. Precision divides by five even for short lists. Recall divides by the number of known relevant items. RR is the reciprocal position of the first hit or zero. AP sums precision at each hit and divides by the smaller of five and the number of relevant items. The means of RR and AP are MRR and MAP. NDCG uses gains of two raised to the grade minus one and logarithmic position discounts. It divides by the ideal score under the same judgments. Recommendations have binary gains. List diversity measures mean pairwise cosine distance between TF-IDF vectors. Catalog coverage measures the fraction of cards shown to at least one reader or query.

The reference runs vary model initialization and sampled negatives while keeping the data fixed. The audit first averages across seeds per query or reader, then resamples matched differences. The intervals do not capture new corpora, alternate labeling choices or changes in reader behavior.

## Test and maintain

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python tools/check_notebooks.py
```

The runner starts a fresh IPython process for each notebook. Pass `--match "05*.ipynb"` to target a chapter or `--write` to update outputs. The included GitHub Actions workflow covers code checks, tests and notebook execution. Modify the HTML template in `tools/` and rerun the builder to change the interactive page.
