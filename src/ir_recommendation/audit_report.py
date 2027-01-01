"""Readable views of the same observations written to the audit CSVs."""

from collections import Counter


def _interval(row):
    if row["delta"] is None:
        return "undefined"
    if row.get("logs", row.get("units")) == 1:
        return f"{row['delta']:+.5f} (one observation)"
    return f"{row['delta']:+.5f} [{row['low']:+.8f}, {row['high']:+.8f}]"


def search_report(search, *, custom):
    n = search.summary[0]["units"]
    lines = [
        "# Why did a card miss the top five?",
        "",
        "## Search",
        "",
        f"Each mean covers the held-out set (n = {n}). BM25 and LSA each supply up to 20 "
        "positive results. Overlap reduces the union. Frozen RankNet uses a single "
        "deterministic depth-20 fit. Retraining changes the training pool too. "
        "Only training grades form training pairs and validation loss selects the epoch.",
        "",
        "Add and subtract the best attainable NDCG@5 O from the error of RankNet A. "
        "Then **1 − A = (1 − O) + (O − A)**. The first term measures missing candidates "
        "and the second measures ordering. The oracle sorts only retrieved cards by grade. "
        "All scores use the ideal over the full query judgments.",
        "",
        "| Fit | Pool | Actual mean (range) | Recall | RRF | RankNet | Oracle | Missing | Ordering |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in search.summary:
        lines.append(
            f"| {r['experiment']} | {r['pool']} | {r['actual_size']:.2f} "
            f"({r['min_size']}–{r['max_size']}) | {r['candidate_recall']:.4f} | "
            f"{r['rrf_ndcg']:.4f} | {r['ranknet_ndcg']:.4f} | {r['oracle_ndcg']:.4f} | "
            f"{r['retrieval_loss']:.4f} | {r['ordering_loss']:.4f} |"
        )
    lines.extend(
        [
            "",
            "![Frozen losses and ranking performance](search.png)",
            "",
            "### Paired changes in NDCG@5",
            "",
            "Intervals use 3,000 paired bootstrap draws over queries with seed 7 (95%). "
            "The same RankNet fit across benchmark seeds counts once.",
            "",
        ]
    )
    for d in search.deltas:
        if d["pool"] == d["baseline_pool"] and d["baseline"] in ("frozen", "rrf"):
            lines.append(
                f"- Pool {d['pool']}, {d['experiment']} minus {d['baseline']} {_interval(d)}"
            )
    rows = {
        (r["pool"], r["query_id"]): r for r in search.queries if r["experiment"] == "frozen"
    }
    pools = {p for p, _ in rows}
    if len(pools) > 1:
        a, b = (10, 40) if {10, 40} <= pools else (min(pools), max(pools))
        matched = sum(
            r["ranked"] == rows[b, q]["ranked"] for (p, q), r in rows.items() if p == a
        )
        lines.extend(
            [
                "",
                f"From {a} to {b} candidates, {matched} of {n} frozen top-five "
                "lists stayed identical, including order.",
            ]
        )
    if not custom and 20 in pools:
        lines.extend(["", "### Two traces at depth 20", ""])
        for q in ("Q066", "Q055"):
            r = rows[20, q]
            lines.append(
                f"- **{q}** missed {r['missing'] or 'no judged cards'}. "
                f"O = {r['oracle_ndcg']:.4f}, A = {r['ranknet_ndcg']:.4f}. "
                f"Missing {r['retrieval_loss']:.4f}, ordering {r['ordering_loss']:.4f}."
            )
        cards = {
            r["item_id"]: r
            for r in search.candidates
            if r["experiment"] == "frozen" and r["query_id"] == "Q055" and r["pool"] == 20
        }
        direct = cards.get("D016")
        if direct:
            fifth = next(r for r in cards.values() if r["final_rank"] == 5)
            lines.extend(
                [
                    "",
                    f"Q055’s direct answer D016 went from fusion rank {direct['rrf_rank']} "
                    f"to RankNet rank {direct['final_rank']}. The fifth card {fifth['item_id']} "
                    f"led D016 by {fifth['ranknet_score'] - direct['ranknet_score']:.4f}. "
                    f"Weighted BM25 accounted for {fifth['bm25'] - direct['bm25']:+.4f} "
                    f"and TF-IDF for {fifth['tfidf'] - direct['tfidf']:+.4f} of that gap.",
                ]
            )
    lines.extend(
        [
            "",
            "Improve retrieval when even perfect ordering leaves a large loss. "
            "Inspect feature contributions when the right card is already in the pool. "
            "Unjudged cards score zero, so incomplete labels can penalize useful results. "
            "A claim about a different collection needs independent judgments.",
            "",
            "Inspect [queries](search_queries.csv), [individual candidates](search_candidates.csv), "
            "[fits](search_summary.csv), [all paired differences](search_deltas.csv) "
            "and [settings](settings.json).",
        ]
    )
    return lines


def reader_report(results, *, quick):
    lines = [
        "",
        "## Can the fifth slot help a card with no prior reads?",
        "",
        "Tune on [100, 200) using earlier reads. Rebuild from all reads before 200 "
        "and evaluate unseen choices in [200, 300). Cold means zero prior reads across "
        "all readers. First-time readers use popularity. Only returning readers with "
        "five warm cards and a positive cold match can receive a replacement.",
        "",
        "Text picks the highest summed TF-IDF cosine with history. Uniform averages "
        "over every unseen cold card, including zero matches. Both keep positions 1–4. "
        "Exposure counts lists with a cold card. Recall divides cold hits by all cold "
        "targets within each log. Coverage averages per-card probabilities of appearing "
        "at least once under independent draws. Each log gets equal weight.",
        "",
        "![Accuracy, cold recall and coverage by batch](readers.png)",
    ]
    if quick:
        lines.extend(
            ["", "**Quick run.** Use the full batches to interpret log-level intervals."]
        )
    for result in results:
        selected = [r for r in result.validation if r["selected"]]
        weights = Counter(r["weight"] for r in selected)
        batch = selected[0]["batch"]
        seeds = [r["seed"] for r in selected]
        seed_list = ", ".join(map(str, seeds))
        if len(seeds) > 2 and seeds == list(range(seeds[0], seeds[-1] + 1)):
            seed_list = f"{seeds[0]}–{seeds[-1]}"
        counts = " and ".join(
            f"{w:.0%} content in {count} {'log' if count == 1 else 'logs'}"
            for w, count in sorted(weights.items())
        )
        lines.extend(
            [
                "",
                f"### {batch.replace('_', ' ').capitalize()} · {'Seed' if len(seeds) == 1 else 'Seeds'} {seed_list}",
                "",
                f"Validation selected {counts}.",
                "",
                "| Cohort | Policy | NDCG@5 | Cold part | Warm part | Exposure | Cold recall | Coverage |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in result.summary:
            recall = "undefined" if r["cold_recall"] is None else f"{r['cold_recall']:.2%}"
            if r["recall_logs"] < r["logs"]:
                recall += f" ({r['recall_logs']}/{r['logs']} logs)"
            lines.append(
                f"| {r['cohort']} | {r['policy']} | {r['ndcg']:.5f} | {r['cold_ndcg']:.5f} "
                f"| {r['warm_ndcg']:.5f} | {r['cold_exposure']:.2%} | {recall} "
                f"| {r['coverage']:.2%} |"
            )
        if batch == "original":
            knn = next(r for r in result.validation if r["weight"] == 0)
            lines.extend(
                [
                    "",
                    f"Seed 2718 reproduced the supplied log. Validation NDCG "
                    f"was {selected[0]['validation_ndcg']:.5f} for the selected blend "
                    f"and {knn['validation_ndcg']:.5f} for item neighbors. "
                    "The small validation edge reversed in the next period. "
                    "A single log cannot estimate uncertainty across logs.",
                ]
            )
        lines.extend(
            [
                "",
                "**Returning readers** · paired NDCG@5 changes by log "
                "(95% bootstrap, 3,000 draws, seed 7)",
                "",
            ]
        )
        for d in result.intervals:
            if d["metric"] == "ndcg":
                lines.append(f"- {d['policy']} minus {d['baseline']} {_interval(d)}")
        gain = next(
            d
            for d in result.intervals
            if d["metric"] == "ndcg" and d["policy"] == "text" and d["baseline"] == "selected"
        )
        if gain["logs"] > 1 and gain["low"] <= 0 <= gain["high"]:
            lines.extend(["", "The interval for text versus keeping all five includes zero."])
        loss = next(
            (
                r
                for r in result.decisions
                if r["policy"] == "text" and r["displaced_hit"] and not r["inserted_hit"]
            ),
            None,
        )
        if loss:
            lines.extend(
                [
                    "",
                    f"Seed {loss['seed']}, {loss['user']} lost a hit. "
                    f"Text displaced {loss['displaced']} with {loss['inserted']}. "
                    f"The reader chose {loss['targets']}.",
                ]
            )
    lines.extend(
        [
            "",
            "Cold and warm gains use the same ideal per reader. Compare the cold gains with "
            "the warm hits given up before reserving a slot. Both default seed batches were "
            "explored. Preferences are simulated and availability is staggered, so late "
            "arrivals can be cold by construction. These logs cannot show that displaying "
            "a card caused a read.",
            "",
            "Inspect [validation](reader_validation.csv), [decisions](reader_decisions.csv), "
            "[per-log metrics](reader_logs.csv), [batch means](reader_summary.csv) "
            "and [paired intervals](reader_intervals.csv).",
        ]
    )
    return lines
