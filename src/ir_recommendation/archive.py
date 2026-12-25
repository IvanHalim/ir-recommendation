"""Read the portable arrays from a full or quick benchmark."""

from dataclasses import dataclass

import numpy as np

from .ranking import Reranker, Towers
from .recommend import Factors


@dataclass
class Bundle:
    towers: Towers
    reranker: Reranker
    als: Factors
    bpr: Factors
    users: tuple[str, ...]


def restore(path, index):
    """Load inference weights. The matching catalog is part of the model contract."""
    with np.load(path, allow_pickle=False) as d:
        if list(d["vocab"]) != index.words or list(d["item_ids"]) != [
            i.item_id for i in index.items
        ]:
            raise ValueError("Checkpoint vocabulary or item order does not match the index")
        return Bundle(
            Towers(d["embedding"], d["documents"], d["tower_loss"]),
            Reranker(d["ranknet"], d["ranknet_loss"], 20),
            Factors(d["als_users"], d["als_items"], d["als_loss"]),
            Factors(d["bpr_users"], d["bpr_items"], d["bpr_loss"]),
            tuple(d["user_ids"].tolist()),
        )
