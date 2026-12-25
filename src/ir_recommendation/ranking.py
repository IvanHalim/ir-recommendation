"""Two learned retrieval stages with deliberately different sources of supervision."""

from dataclasses import dataclass

import numpy as np

from .metrics import top
from .retrieval import tokenize, unit

FEATURES = ("BM25", "TF-IDF", "LSA", "title overlap", "token coverage", "fusion")


@dataclass
class Towers:
    embedding: np.ndarray
    documents: np.ndarray
    history: np.ndarray

    def scores(self, index, query):
        bow = index.bag([tokenize(query)])[0]
        if len(bow) != len(self.embedding) or len(self.documents) != index.n:
            raise ValueError("Use the same index that trained the towers")
        return self.documents @ unit(bow @ self.embedding)

    def rank(self, index, query, k=5):
        s = self.scores(index, query)
        return top(s, k, s > 1e-10)


def fit_towers(index, seed=7, epochs=70, width=32, temperature=0.12):
    """Tied bag-of-words towers trained on title and body pairs with in-batch negatives."""
    import torch
    from torch.nn import functional as f

    if (
        min(width, epochs) < 1
        or not np.isfinite(temperature)
        or temperature <= 0
        or index.n < 2
    ):
        raise ValueError("Need two documents and positive hyperparameters")
    titles = torch.as_tensor(index.bag(index.titles), dtype=torch.float32)
    bodies = torch.as_tensor(index.bag(index.bodies), dtype=torch.float32)
    rng = torch.Generator().manual_seed(seed)
    table = torch.nn.Parameter(torch.randn(len(index.words), width, generator=rng) * 0.05)
    target = torch.arange(index.n)
    optimizer = torch.optim.Adam([table], lr=0.025)
    history = []
    for _ in range(epochs):
        q = f.normalize(titles @ table)
        d = f.normalize(bodies @ table)
        logits = (q @ d.T) / temperature
        loss = (f.cross_entropy(logits, target) + f.cross_entropy(logits.T, target)) / 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    weights = table.detach().numpy()
    return Towers(weights, unit(index.bag(index.bodies) @ weights), np.array(history))


def candidates(index, query, pool=20):
    """Return a fixed first-stage pool. Rerankers cannot add documents."""
    return index.rank(query, "rrf", pool)


def differences(index, queries, split, pool):
    chunks = []
    for q in queries:
        if q.split != split:
            continue
        ids = candidates(index, q.text, pool)
        features = index.features(q.text)[ids]
        grade = np.array([q.grades.get(i, 0) for i in ids])
        better, worse = np.where(grade[:, None] > grade[None, :])
        if len(better):
            chunks.append(features[better] - features[worse])
    if not chunks:
        raise ValueError(f"No preference pairs available for {split}")
    return np.vstack(chunks)


@dataclass
class Reranker:
    weights: np.ndarray
    history: np.ndarray
    pool: int

    def rank(self, index, query, k=5):
        subset = candidates(index, query, self.pool)
        s = index.features(query)[subset] @ self.weights
        return subset[top(s, k)]


def fit_reranker(index, queries, *, epochs=100, pool=20, step=0.35, l2=0.02):
    """Linear RankNet. Train on ordered pairs and select by validation pair loss."""
    if min(epochs, pool) < 1 or step <= 0 or l2 < 0:
        raise ValueError("Check training parameters")
    train = differences(index, queries, "train", pool)
    valid = differences(index, queries, "valid", pool)
    w = np.zeros(train.shape[1])
    history = []
    best = np.inf
    for _ in range(epochs):
        gradient = l2 * w - train.T @ (1 / (1 + np.exp(np.clip(train @ w, -60, 60)))) / len(
            train
        )
        w -= step * gradient
        tr = np.logaddexp(0, -train @ w).mean()
        val = np.logaddexp(0, -valid @ w).mean()
        history.append([tr, val])
        if val < best:
            best, chosen = val, w.copy()
    return Reranker(chosen, np.array(history), pool)
