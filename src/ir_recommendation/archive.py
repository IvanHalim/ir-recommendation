"""Portable model arrays tied to the exact index used for training."""

import hashlib
import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import retrieval
from .ranking import FEATURES, Reranker, Towers
from .recommend import Factors

FORMAT_VERSION = 1
METADATA = {"format_version", "index_digest", "ranknet_pool"}
ARRAYS = {
    "vocab",
    "item_ids",
    "user_ids",
    "embedding",
    "documents",
    "ranknet",
    "als_users",
    "als_items",
    "bpr_users",
    "bpr_items",
    "tower_loss",
    "ranknet_loss",
    "als_loss",
    "bpr_loss",
}

# Byte hashes of the three unversioned files at c77a64c. Their training index
# and pool are known independently of the catalog presented by the caller.
LEGACY_FILES = {
    "361d6d2e730eee6e035cc85a89a6189a0055af67cd4dc3f6e4ad42152313ec62",
    "7a4eb6cd6c60302dd4cdd42544daf20a3d53e36cd453bcca8761feaff040ee81",
    "f79ed4566744ab84a907e7fa20b8f6113eb0ab44a2c51b6ddab537e909a7e36f",
}
LEGACY_INDEX = "da7f364193cd16151e1f877a6ac11c1f107c22776f7c5e58736da45e9bc0247d"


def index_digest(index):
    """Canonical UTF-8 JSON, retaining card order and excluding display metadata."""
    description = {
        "cards": [(i.item_id, i.title, i.tags, i.summary) for i in index.items],
        "tokenizer": {
            "normalization": retrieval.NORMALIZATION,
            "case": "lower",
            "pattern": retrieval.TOKEN.pattern,
            "flags": retrieval.TOKEN.flags,
            "stop": sorted(retrieval.STOP),
        },
        "title_weight": retrieval.TITLE_WEIGHT,
        "lsa_dimensions": int(index.dimensions),
        "features": FEATURES,
        "rrf": [retrieval.SOURCE_DEPTH, retrieval.RRF_CONSTANT],
    }
    encoded = json.dumps(description, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass
class Bundle:
    towers: Towers
    reranker: Reranker
    als: Factors
    bpr: Factors
    users: tuple[str, ...]


def save(path, index, bundle):
    """Write a newly trained bundle, including the reranker's inference depth."""
    np.savez_compressed(
        path,
        format_version=FORMAT_VERSION,
        index_digest=index_digest(index),
        ranknet_pool=bundle.reranker.pool,
        vocab=index.words,
        item_ids=[i.item_id for i in index.items],
        user_ids=bundle.users,
        embedding=bundle.towers.embedding,
        documents=bundle.towers.documents,
        ranknet=bundle.reranker.weights,
        als_users=bundle.als.users,
        als_items=bundle.als.items,
        bpr_users=bundle.bpr.users,
        bpr_items=bundle.bpr.items,
        tower_loss=bundle.towers.history,
        ranknet_loss=bundle.reranker.history,
        als_loss=bundle.als.history,
        bpr_loss=bundle.bpr.history,
    )


def _array(d, name):
    value = d[name]
    if not isinstance(value, np.ndarray):
        raise ValueError(f"Expected a NumPy array for {name}")
    return value


def _integer(d, name):
    value = _array(d, name)
    if value.shape or value.dtype.kind not in "iu" or value.item() < 1:
        raise ValueError(f"Expected a positive integer for {name}")
    return value.item()


def _read(path, index):
    with Path(path).open("rb") as stream:
        archive = np.load(stream, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("Expected an NPZ archive")
        with archive as d:
            names = set(d.files)
            if len(d.files) != len(names):
                raise ValueError("Duplicate checkpoint fields")
            if names == ARRAYS:
                stream.seek(0)
                if hashlib.sha256(stream.read()).hexdigest() not in LEGACY_FILES:
                    raise ValueError("Unknown unversioned checkpoint")
                digest, pool = LEGACY_INDEX, 20
            else:
                if names != ARRAYS | METADATA:
                    raise ValueError(
                        f"Unexpected or missing fields {sorted(names ^ (ARRAYS | METADATA))}"
                    )
                version = _integer(d, "format_version")
                if version != FORMAT_VERSION:
                    raise ValueError(f"Unsupported checkpoint version {version}")
                pool = _integer(d, "ranknet_pool")
                identity = _array(d, "index_digest")
                if identity.shape or identity.dtype.kind != "U":
                    raise ValueError("Expected a single index_digest string")
                digest = identity.item()
            if digest != index_digest(index):
                raise ValueError("The catalog text, order or indexing settings have changed")
            return {name: _array(d, name) for name in ARRAYS}, pool


def _validate(d, index):
    for key in ("vocab", "item_ids", "user_ids"):
        ids = d[key]
        if ids.ndim != 1 or ids.dtype.kind != "U" or not ids.size:
            raise ValueError(f"Expected a nonempty string vector for {key}")
        if len(set(ids)) != len(ids) or not all(s.strip() for s in ids):
            raise ValueError(f"Duplicate or blank {key}")
    if d["vocab"].tolist() != index.words or d["item_ids"].tolist() != [
        i.item_id for i in index.items
    ]:
        raise ValueError("Checkpoint vocabulary or item order does not match the catalog")

    def check(key, *shape):
        a = d[key]
        if (
            a.ndim != len(shape)
            or not a.size
            or any(
                size is not None and a.shape[axis] != size for axis, size in enumerate(shape)
            )
        ):
            raise ValueError(f"Invalid shape for {key}")
        if a.dtype.kind != "f" or not np.isfinite(a).all():
            raise ValueError(f"Expected finite floating-point values for {key}")

    check("embedding", len(index.words), None)
    check("documents", index.n, d["embedding"].shape[1])
    check("ranknet", len(FEATURES))
    check("ranknet_loss", None, 2)
    check("tower_loss", None)
    for name in ("als", "bpr"):
        check(f"{name}_users", len(d["user_ids"]), None)
        check(f"{name}_items", index.n, d[f"{name}_users"].shape[1])
        check(f"{name}_loss", None)
    fresh = retrieval.unit(index.bag(index.bodies) @ d["embedding"])
    if not np.allclose(fresh, d["documents"], rtol=1e-5, atol=1e-7):
        raise ValueError("Saved document vectors disagree with the catalog and embedding")


def restore(path, index):
    """Reject incompatible or damaged checkpoints before any scores are computed."""
    try:
        d, pool = _read(path, index)
        _validate(d, index)
    except (
        ValueError,
        KeyError,
        EOFError,
        BadZipFile,
        OSError,
        zlib.error,
        RuntimeError,
    ) as error:
        raise ValueError(
            f"Cannot load {path}. {error}. Use matching weights or rebuild the bundled "
            "models with 'python -m ir_recommendation benchmark' in a fresh directory."
        ) from error
    return Bundle(
        Towers(d["embedding"], d["documents"], d["tower_loss"]),
        Reranker(d["ranknet"], d["ranknet_loss"], pool),
        Factors(d["als_users"], d["als_items"], d["als_loss"]),
        Factors(d["bpr_users"], d["bpr_items"], d["bpr_loss"]),
        tuple(d["user_ids"].tolist()),
    )
