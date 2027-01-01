"""Shared figure styling for the notebooks and the command-line report."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

INK = "#1d2b40"
BLUE = "#415ca7"
GREEN = "#08786e"
ORANGE = "#c7692c"
RED = "#b83c56"


def style():
    plt.rcParams.update(
        {
            "figure.figsize": (8.6, 3.5),
            "figure.dpi": 120,
            "figure.constrained_layout.use": True,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": "#e1e7ed",
            "legend.frameon": False,
            "axes.prop_cycle": plt.cycler(color=[GREEN, ORANGE, BLUE, RED, "#924fa0"]),
            **{f"axes.spines.{side}": False for side in ("left", "right", "top", "bottom")},
        }
    )


def bars(ax, labels, values, title, color=GREEN):
    y = np.arange(len(values))
    ax.grid(False, axis="y")
    ax.barh(y, values, color=color, height=0.65)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlim(0, max(0.01, max(values)) * 1.22)
    for i, v in enumerate(values):
        ax.annotate(
            f"{v:.3f}",
            (v, i),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )


def benchmark_figure(metrics, path):
    style()
    fig = Figure(figsize=(10.5, 4.4), dpi=150, layout="constrained")
    fig.suptitle(
        "Where do the most useful results appear?",
        weight="bold",
        fontsize=16,
        x=0.01,
        ha="left",
    )
    names = {
        "tfidf": "TF-IDF",
        "bm25": "BM25",
        "lsa": "LSA",
        "rrf": "Rank fusion",
        "ranknet": "RankNet",
        "two_tower": "Two towers",
        "popular": "Popularity",
        "content": "Content",
        "item_knn": "Co-reads",
        "als": "Implicit ALS",
        "bpr": "BPR",
        "hybrid": "Hybrid",
        "mmr": "Hybrid + MMR",
    }
    for ax, group, title, color in zip(
        fig.subplots(1, 2),
        ["test", "warm"],
        ["Search · 24 test queries", "Recommendations · 198 returning readers"],
        [GREEN, BLUE],
        strict=True,
    ):
        keys = list(dict.fromkeys(r["model"] for r in metrics if r["cohort"] == group))
        means = [
            np.mean([r["ndcg"] for r in metrics if r["cohort"] == group and r["model"] == key])
            for key in keys
        ]
        bars(ax, [names[k] for k in keys], means, title, color)
        ax.set_xlabel("Mean NDCG at 5")
    fig.savefig(path, bbox_inches="tight")


def search_losses(ax, summary):
    """Stack the two gaps to the ideal top five, holding RankNet weights fixed."""
    rows = sorted((r for r in summary if r["experiment"] == "frozen"), key=lambda r: r["pool"])
    x = np.arange(len(rows))
    retrieval = [r["retrieval_loss"] for r in rows]
    ordering = [r["ordering_loss"] for r in rows]
    ax.bar(x, retrieval, width=0.63, color=GREEN, label="Missing candidates")
    ax.bar(x, ordering, width=0.63, bottom=retrieval, color=ORANGE, label="Ordering")
    ax.set_xticks(x, [str(r["pool"]) for r in rows])
    ax.set_xlabel("Requested fusion candidates")
    ax.set_ylabel("Mean loss in NDCG@5")
    ax.set_title("Where does frozen RankNet lose relevance?")
    ax.grid(False, axis="x")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.10), ncol=2, borderaxespad=0)


def search_figure(summary, path):
    style()
    fig = Figure(figsize=(11, 4.5), dpi=140, layout="constrained")
    left, right = fig.subplots(1, 2)
    search_losses(left, summary)
    for experiment, key, label, color in (
        ("frozen", "oracle_ndcg", "Oracle", BLUE),
        ("frozen", "ranknet_ndcg", "Frozen", GREEN),
        ("retrained", "ranknet_ndcg", "Retrained", ORANGE),
        ("frozen", "rrf_ndcg", "Fusion", RED),
    ):
        rows = sorted(
            (r for r in summary if r["experiment"] == experiment), key=lambda r: r["pool"]
        )
        right.plot(
            [str(r["pool"]) for r in rows],
            [r[key] for r in rows],
            label=label,
            color=color,
            marker="o",
            linestyle="--" if label == "Fusion" else "-",
        )
    right.set_title("How close is each list to the oracle?")
    right.set_ylabel("Mean NDCG@5")
    right.set_xlabel("Requested fusion candidates")
    right.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.10),
        ncol=4,
        fontsize=9,
        columnspacing=1,
        borderaxespad=0,
    )
    fig.savefig(path)


def reader_figure(results, path):
    """Show within-log means with one dot per simulated log and a mean tick."""
    style()
    fig = Figure(figsize=(11, 2.6 * len(results) + 0.55), dpi=140, layout="constrained")
    axes = fig.subplots(len(results), 3, squeeze=False, sharex="col")
    labels = ["Item neighbors", "Content", "50/50", "Selected", "Uniform", "Text"]
    keys = ["item_knn", "content", "fixed", "selected", "uniform", "text"]
    for row, (result, panels) in enumerate(zip(results, axes, strict=True)):
        for col, (key, title, color) in enumerate(
            (
                ("ndcg", "NDCG@5", GREEN),
                ("cold_recall", "Cold recall", ORANGE),
                ("coverage", "Catalog coverage", BLUE),
            )
        ):
            ax = panels[col]
            for j, policy in enumerate(keys):
                values = [
                    r[key]
                    for r in result.logs
                    if r["cohort"] == "returning"
                    and r["policy"] == policy
                    and r[key] is not None
                ]
                if values:
                    ax.scatter(values, [j] * len(values), color=color, alpha=0.42, s=20)
                    ax.scatter(np.mean(values), j, marker="|", color=INK, linewidth=2.5, s=110)
            ax.set_yticks(range(len(keys)), labels if col == 0 else [])
            ax.set_ylim(len(keys) - 0.45, -0.55)
            ax.grid(False, axis="y")
            if col == 0:
                ax.set_ylabel(result.logs[0]["batch"].replace("_", " ").capitalize())
            if row == 0:
                ax.set_title(title)
    fig.suptitle(
        "Returning readers  ·  Each dot is a log, each dark tick is the batch mean",
        fontsize=13,
        weight="bold",
    )
    fig.savefig(path)
