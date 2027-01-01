"""An inverted index, lexical rankers, latent semantic analysis and rank fusion."""

import re
import unicodedata
from collections import Counter

import numpy as np

from .metrics import top

STOP = frozenset(
    "a an and are as at be by can do does for from how i in into is it of on or the this to what when which who why with".split()
)
TOKEN = re.compile(r"[^\W_]+(?:\+\+|#)?", re.UNICODE)
NORMALIZATION = "NFKC"
TITLE_WEIGHT = 2
SOURCE_DEPTH = 20
RRF_CONSTANT = 20


def tokenize(text):
    text = unicodedata.normalize(NORMALIZATION, text).lower()
    return [word for word in TOKEN.findall(text) if word not in STOP]


def unit(x):
    """L2 normalization with zero vectors left at zero."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def scale(x):
    """Scale each nonnegative score vector to unit maximum when possible."""
    return x / np.maximum(np.max(x, axis=-1, keepdims=True), 1e-12)


def fuse(rankings, n, constant=RRF_CONSTANT):
    """Reciprocal rank fusion. A missing item contributes zero."""
    if constant < 0:
        raise ValueError("The fusion constant must be nonnegative")
    out = np.zeros(n)
    for ids in rankings:
        ids = np.asarray(ids, dtype=int)
        if np.any(ids < 0) or np.any(ids >= n) or len(np.unique(ids)) != len(ids):
            raise ValueError("Invalid ranking in fusion")
        out[ids] += 1 / (constant + np.arange(1, len(ids) + 1))
    return out


class Index:
    """Rows follow catalog order. Title tokens count twice in the indexed field."""

    def __init__(self, items, dimensions=20):
        self.items = tuple(items)
        self.n = len(items)
        if not self.n or dimensions < 1:
            raise ValueError("Supply items and a positive latent dimension")
        self.dimensions = dimensions
        self.titles = [tokenize(i.title) for i in items]
        self.bodies = [tokenize(i.tags + " " + i.summary) for i in items]
        docs = [t * TITLE_WEIGHT + b for t, b in zip(self.titles, self.bodies, strict=True)]
        self.words = sorted({term for doc in docs for term in doc})
        if not self.words:
            raise ValueError("The catalog has no indexable words")
        self.vocab = {word: i for i, word in enumerate(self.words)}
        self.counts = self.bag(docs)
        self.lengths = self.counts.sum(1)
        self.df = np.count_nonzero(self.counts, axis=0)
        self.postings = {
            word: np.flatnonzero(self.counts[:, j]) for word, j in self.vocab.items()
        }
        self.idf = np.log((self.n + 1) / (self.df + 1)) + 1
        self.bm_idf = np.log1p((self.n - self.df + 0.5) / (self.df + 0.5))
        self.tfidf = unit(self.counts * self.idf)
        # Work on the smaller document Gram matrix. V = X.T U / singular_values.
        values, vectors = np.linalg.eigh(self.tfidf @ self.tfidf.T)
        keep = np.flatnonzero(values > 1e-10)[::-1][:dimensions]
        self.basis = (self.tfidf.T @ vectors[:, keep]) / np.sqrt(values[keep])
        self.latent = unit(self.tfidf @ self.basis)

    def bag(self, docs):
        matrix = np.zeros((len(docs), len(self.vocab)))
        for i, doc in enumerate(docs):
            for term, count in Counter(doc).items():
                j = self.vocab.get(term)
                if j is not None:
                    matrix[i, j] = count
        return matrix

    def matching(self, query, *, require_all=False):
        terms = set(tokenize(query))
        result = np.full(self.n, bool(terms) and require_all, dtype=bool)
        for term in terms:
            mask = np.zeros(self.n, dtype=bool)
            if term in self.postings:
                mask[self.postings[term]] = True
            if require_all:
                result &= mask
            else:
                result |= mask
        return np.flatnonzero(result)

    def bm25_parts(self, query, k1=1.4, b=0.75):
        """Per-term contributions, using one vote per distinct query token."""
        if not np.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Use k1 > 0 and b in [0,1]")
        norm = k1 * (1 - b + b * self.lengths / self.lengths.mean())
        result = {}
        for term in dict.fromkeys(tokenize(query)):
            if term in self.postings:
                ids = self.postings[term]
                j = self.vocab[term]
                freq = self.counts[ids, j]
                values = np.zeros(self.n)
                values[ids] = self.bm_idf[j] * (1 + k1) * freq / (freq + norm[ids])
                result[term] = values
        return result

    def bm25(self, query, k1=1.4, b=0.75):
        return sum(self.bm25_parts(query, k1, b).values(), start=np.zeros(self.n))

    def scores(self, query, method="bm25"):
        if method == "bm25":
            return self.bm25(query)
        vector = unit(self.bag([tokenize(query)])[0] * self.idf)
        if method == "tfidf":
            return self.tfidf @ vector
        if method == "lsa":
            return self.latent @ unit(vector @ self.basis)
        if method == "rrf":
            return fuse(
                [self.rank(query, key, SOURCE_DEPTH) for key in ("bm25", "lsa")], self.n
            )
        raise ValueError(f"Unknown retrieval method {method}")

    def rank(self, query, method="bm25", k=5):
        s = self.scores(query, method)
        return top(s, k, s > 1e-10)

    def explain(self, query, i):
        return {
            term: float(vals[i]) for term, vals in self.bm25_parts(query).items() if vals[i] > 0
        }

    def features(self, query):
        """Per-query features for the pairwise reranker. No relevance labels here."""
        words = set(tokenize(query))
        size = max(1, len(words))
        coverage = np.array([len(words.intersection(t)) / size for t in self.titles])
        matched = (
            self.counts[:, [self.vocab[t] for t in sorted(words) if t in self.vocab]] > 0
        ).sum(1) / size
        return np.column_stack(
            [
                scale(self.bm25(query)),
                scale(self.scores(query, "tfidf")),
                self.scores(query, "lsa"),
                coverage,
                matched,
                scale(self.scores(query, "rrf")),
            ]
        )
