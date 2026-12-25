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
