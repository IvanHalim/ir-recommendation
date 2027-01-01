"""Generate a single offline HTML file with the actual rankers and model arrays."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ir_recommendation.archive import restore
from ir_recommendation.data import catalog, events, window
from ir_recommendation.recommend import Shelf
from ir_recommendation.retrieval import RRF_CONSTANT, SOURCE_DEPTH, STOP, Index

ROOT = Path(__file__).resolve().parents[1]


def build(weights, output):
    items = catalog()
    idx = Index(items)
    snapshot = window(events(items), idx.n, 200, 300)
    shelf = Shelf(idx, snapshot.history)
    bundle = restore(weights, idx)
    payload = dict(
        items=[asdict(i) for i in items],
        words=idx.words,
        stop=sorted(STOP),
        titles=idx.titles,
        idf=idx.idf,
        bm=idx.bm_idf,
        lengths=idx.lengths,
        postings=[
            [[int(i), int(idx.counts[i, j]), float(idx.tfidf[i, j])] for i in idx.postings[w]]
            for j, w in enumerate(idx.words)
        ],
        latent=idx.latent,
        basis=idx.basis,
        documents=bundle.towers.documents,
        embedding=bundle.towers.embedding,
        weights=bundle.reranker.weights,
        ranknetPool=bundle.reranker.pool,
        sourceDepth=SOURCE_DEPTH,
        rrfConstant=RRF_CONSTANT,
        similarity=shelf.similarity,
        co=shelf.co,
        pop=shelf.popularity,
    )

    def numbers(value):
        return np.round(value.astype(float), 11).tolist()

    data = json.dumps(
        payload, default=numbers, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    template = Path(__file__).with_name("demo.template.html").read_text(encoding="utf-8")
    assert template.count("__DEMO_DATA__") == 1
    output.write_text(
        template.replace("__DEMO_DATA__", data.replace("<", "\\u003c")), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "docs/reference/weights/models-7.npz"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "docs/explorer.html")
    args = parser.parse_args()
    build(args.weights, args.out)
