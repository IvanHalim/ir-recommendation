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

### Model compatibility

In v0.2 each new NPZ has a `format_version`, an `index_digest` and the actual `ranknet_pool`. The digest is SHA-256 over compact UTF-8 JSON with sorted object keys. The ordered rows contain ID, title, tags and summary. Settings cover Unicode normalization, lowercasing, token pattern and flags, sorted stop words, title multiplicity, requested LSA dimensions, ordered features and fusion settings. Topic labels are display metadata for search. The simulator separately uses topics to generate preferences.

The loader disables pickle, checks required arrays, IDs, shapes, finite values and version, and re-encodes the document bodies with the saved embedding table. Swapping the text of D001 and D002 leaves vocabulary and IDs unchanged but invalidates exactly those two document vectors. A title-only edit can leave all body vectors intact, which is why the digest also includes titles.

The loader recognizes the three unversioned files by their exact file hashes and checks against the original training index digest and pool of 20. Unknown or repacked unversioned files are rejected. Keep the originals intact. If you edit the bundled catalog, rebuild with `python -m ir_recommendation benchmark --out runs/rebuilt` in a fresh directory and pass the matching `runs/rebuilt/weights/models-7.npz` to search. For a separate collection use the search-only audit below. Its ranker trains on that collection’s judgments.

Use `benchmark --pool 10` to train and save a different RankNet pool. The explorer builder reads this value independently from the 20-result cap per fusion source. Only a full benchmark with the default pool and seed order should be compared with the shipped reference.

**Checking across platforms.** The comparison validates the new metadata and checks every original array, including training histories. On macOS arm64 with the pinned environment, all 60 metric rows and 4,968 rankings matched the Linux reference within the stated checks. Tower and BPR parameters exceeded the original tolerances, with the largest difference about 0.00960 in seed 19’s embedding. The same difference occurred before v0.2. On that Mac both CSVs and all 14 original arrays per seed matched the pre-change run exactly. A successful ranking check alone does not establish parameter parity.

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

The reference runs vary model initialization and sampled negatives while keeping the data fixed. Notebook 12 first averages across seeds per query or reader, then resamples matched differences. The intervals do not capture new corpora, alternate labeling choices or changes in reader behavior.

## Trace decisions with the audit command

Start with a short run, then choose a fresh directory for each full comparison.

```bash
python -m ir_recommendation audit --quick
python -m ir_recommendation audit --out runs/v02-audit
python -m ir_recommendation audit --pools 5 12 25 --log-seeds 301 302 303 --out runs/new-seeds
python -m ir_recommendation audit --search-only --pools 10 40 --out runs/search
```

The default experiment evaluates the bundled log (seed 2718), seeds 101–120 and seeds 121–140 separately. Quick mode keeps the full search experiment and runs the original plus two logs from each batch. Treat those short intervals as a check that the code runs. Explicit `--log-seeds` replaces the defaults. The two explored ranges and 2718 retain their own groups, and all other seeds form a separate batch. Choose new seeds and decision criteria before looking at results. Recreate any raw log with `python tools/make_events.py --seed 121 --out runs/events-121.csv`.

To compare a second collection, run a separate audit with all three paths. The command below uses the bundled files through the same readers so you can try it before substituting your own.

```bash
python -m ir_recommendation audit --search-only --out runs/csv-search \
  --catalog src/ir_recommendation/resources/catalog.csv \
  --queries src/ir_recommendation/resources/queries.csv \
  --qrels src/ir_recommendation/resources/qrels.csv
```

Supply `query_id,split,query` with unique IDs and disjoint `train`, `valid` and `test` queries. Judgments need `query_id,item_id,grade` with one row per judged pair and at least one grade in 1–3 per query. Pools must be distinct integers of at least two. The training and validation splits each need an unequal-grade pair in the retrieved candidates at every requested depth and at depth 20. Search-only mode builds a fresh index and fits its own rankers. Reusing the same judgments checks the workflow. Independent labels are needed to assess generalization.

### Read the output

Start with `report.md`, `settings.json`, `search.png` and, for reader runs, `readers.png`. Each chart has a corresponding table.

| File | How to trace a decision |
| --- | --- |
| `search_queries.csv` | Filter by query, experiment and requested pool. Inspect actual size, missing positives, top five, scores and both losses. Empty pools retain a row. |
| `search_candidates.csv` | Join on those three keys. Compare grade, one-based fusion and final ranks, RankNet score and six weighted feature contributions. They sum to the score. |
| `search_summary.csv`, `search_deltas.csv` | Inspect training depth, selected epoch, validation loss, weights, size range, test means and paired changes. |
| `reader_validation.csv` | Check the entire validation curve and chosen weight for each seed. |
| `reader_decisions.csv` | Filter by seed and reader. Check history, cold cards, targets, lists, eligibility, displaced and inserted IDs and hits. For an eligible uniform draw, `ranked` contains the guaranteed four, `inserted` lists every equally likely fifth card and `inserted_hit` gives the exact hit probability. |
| `reader_logs.csv`, `reader_summary.csv` | Compare cohorts and policies within one log and then across logs in the same batch. `selected_weight` records the validation winner for the whole log. |
| `reader_intervals.csv` | Compare matched returning-reader log means, including the warm and cold contributions. A one-log result describes only that log. |

### Missing candidates or wrong order?

First, hold fixed the original deterministic RankNet fit trained at depth 20. Its weights are shared by all three benchmark seeds, so count each test query once. Second, fit a separate ranker per pool, selecting the epoch with minimum validation pair loss. Keep the same source lists and never select a pool or model using test grades.

A candidate’s grade is used only after inference. The **oracle** sorts that pool by grade. Use the ideal five from all query judgments as the denominator for both the oracle O and the actual score A. Add and subtract O to obtain `1 − A = (1 − O) + (O − A)`. The first gap is the loss from missing candidates. The second is the cost of their ordering. The audit checks both oracle bounds and the sum for every query.

| Requested | Actual mean (range) | Candidate recall | RRF | Frozen RankNet | Oracle | Missing | Ordering | Refit RankNet |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 5 (5–5) | 0.5854 | 0.7322 | 0.7396 | 0.8156 | 0.1844 | 0.0760 | 0.7283 |
| 10 | 10 (10–10) | 0.6944 | 0.7322 | 0.7347 | 0.8765 | 0.1235 | 0.1418 | 0.7200 |
| 20 | 20 (20–20) | 0.7944 | 0.7322 | 0.7347 | 0.9070 | 0.0930 | 0.1723 | 0.7347 |
| 40 | 23.17 (20–29) | 0.8361 | 0.7322 | 0.7347 | 0.9144 | 0.0856 | 0.1797 | 0.7333 |

At depth 20, frozen RankNet minus RRF was +0.00256 NDCG@5 with a paired 95% interval of [−0.02811, +0.03687]. From 10 to 40 candidates, mean recall rose by 0.14167 [0.07778, 0.20972] while all 24 frozen top fives stayed identical in order. More candidates helped the oracle. The extra ordering loss absorbed the entire gain.

- **Q066** asks about a classifier with rare positives. Neither source returned D060 or D061. At depth 20, O and A are both zero, giving 1.0000 missing and 0.0000 ordering loss. Test vocabulary handling or another retrieval source. A deeper cut of this union cannot recover either card.
- **Q055** asks how to check recommendation quality without using future events. The ideal grades are 3, 2, 1, 1. At depth 20, only grades 3 and 1 made the pool. The one hit displayed is grade 1 at rank 2. O is 0.7768 and A is 0.0642, giving 0.2232 missing and 0.7126 ordering loss. The direct answer D016 stayed sixth. D086 matched *events* in its title and beat D016 by 0.7067, including 0.2838 from BM25 and 0.3484 from TF-IDF. Inspect ranking features when the pool already contains the answer. Check unjudged high scorers too, since their assigned zero may hide good answers.

### Does a cold fifth card help?

A returning reader has visible history. A cold **card** has zero reads across everyone before tick 200. For each simulated log, repeat validation and testing from scratch using the time windows above. The four baseline policies are item neighbors, content, a fixed 50/50 blend and the selected blend. First-time readers receive the popularity fallback and are reported separately.

For returning readers, keep the selected list unless it has five cards, no cold item and at least one positive text match to an unseen cold card. Keep positions 1–4. Text chooses the greatest sum of TF-IDF cosine similarities to history, breaking ties by catalog order. Uniform selects among **all** unseen cold cards, even those with zero similarity. No intervention can introduce a past read.

- With `h` held-out hits among `m` options, the uniform fifth slot adds `h/m` expected hits and `(h/m) / log2(6)` expected DCG. Divide both warm and cold gains by the same ideal DCG for that reader. Their contributions sum to total NDCG.
- Exposure is the fraction of lists with a cold card. `cold_slots` separately averages each list’s fraction of cold slots. Within each log and cohort, divide total cold hits by all held-out cold targets. An empty denominator leaves recall blank and reduces `recall_logs`. The report flags missing logs.
- A card shown to reader `u` with probability `p_u` has probability `1 − product(1 − p_u)` of appearing at least once under independent draws. Average these probabilities over all 96 cards for expected catalog coverage.
- Average within each log first. For every contrast use `metrics.paired_delta` with 3,000 draws and seed 7. Resample matched queries for search and matched logs for recommendation, keeping the two exploratory batches separate.

Seed 2718 exactly regenerated the 3,042 events. The 50/50 blend won narrowly on validation (0.23235 versus 0.23009 for neighbors). Its test NDCG fell to 0.22317 versus 0.24990. A single period’s winner can lose as trends, available cards and reader histories change. In seeds 101–120, validation chose 25% content in 17 logs and zero in three. The selected blend averaged 0.23917 versus 0.23069 for neighbors, a paired difference of +0.00848 [0.00485, 0.01210].

For returning readers in seeds 121–140, validation chose 25% content in 18 logs and zero in two.

| Fifth slot | NDCG@5 | Cold contribution | Warm contribution | Cold exposure | Cold recall | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Keep selected | 0.23636 | 0 | 0.23636 | 0% | 0% | 81.98% |
| Uniform | 0.22845 | 0.01075 | 0.21770 | 100% | 16.67% | 85.52% |
| Text | 0.24099 | 0.02329 | 0.21770 | 100% | 35.53% | 85.42% |

Text gained **0.00463** over keeping the list [−0.00000115, +0.00893956]. That interval narrowly includes zero. Text gained **0.01254** over uniform [+0.00961, +0.01548]. Uniform lost 0.00791 against keeping the list [−0.01039, −0.00578]. On seed 121, U018 would have hit D017 at rank five. Text replaced it with D089, losing 0.18154 NDCG for that reader.

Consider a text-selected slot when cold exposure matters enough to risk losing some warm hits. The simulation draws preferences by topic and staggers item availability, giving some cold cards no earlier chance to attract reads. Both batches have been explored. Showing a card was never randomized in the log and the results cannot establish that exposure caused reading.

## Test and maintain

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python tools/check_notebooks.py --match '1[34]_*.ipynb' --write
python tools/check_notebooks.py
```

The runner starts a fresh IPython process for each notebook. Pass `--match "05*.ipynb"` to target a chapter or `--write` to update outputs. The included GitHub Actions workflow covers code checks, tests and notebook execution. Modify the HTML template in `tools/` and rerun the builder to change the interactive page.
