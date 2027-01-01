from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ir_recommendation.archive import restore
from ir_recommendation.retrieval import Index, unit

REFERENCE = Path(__file__).resolve().parents[1] / "docs/reference/weights/models-7.npz"


def swap_fields(index):
    items = list(index.items)
    for i in (0, 1):
        other = index.items[1 - i]
        items[i] = replace(items[i], title=other.title, tags=other.tags, summary=other.summary)
    return Index(items)


def test_swapping_text_keeps_ids_and_vocabulary_but_invalidates_vectors(index):
    edited = swap_fields(index)
    assert edited.words == index.words
    assert [x.item_id for x in edited.items] == [x.item_id for x in index.items]
    towers = restore(REFERENCE, index).towers
    fresh = unit(edited.bag(edited.bodies) @ towers.embedding)
    stale = ~np.isclose(fresh, towers.documents).all(axis=1)
    assert [edited.items[i].item_id for i in np.flatnonzero(stale)] == ["D001", "D002"]
    with pytest.raises(ValueError, match="catalog"):
        restore(REFERENCE, edited)


@pytest.fixture(scope="module")
def checkpoint(index, tmp_path_factory):
    from ir_recommendation.archive import save

    path = tmp_path_factory.mktemp("models") / "saved.npz"
    save(path, index, restore(REFERENCE, index))
    return path


def test_new_and_legacy_catalog_contract(index, checkpoint):
    from ir_recommendation.archive import index_digest

    changed = Index([replace(card, topic="Display only") for card in index.items])
    assert index_digest(changed) == index_digest(index)
    # Rearranging title words leaves both the vocabulary and all body vectors unchanged.
    title = " ".join(reversed(index.items[0].title.split()))
    different_title = Index([replace(index.items[0], title=title), *index.items[1:]])
    for path in (REFERENCE, checkpoint):
        assert restore(path, changed).reranker.pool == 20
        for edited in (
            swap_fields(index),
            different_title,
            Index(index.items[::-1]),
            Index(index.items, dimensions=12),
        ):
            with pytest.raises(ValueError, match="catalog"):
                restore(path, edited)


def test_digest_covers_settings(index, monkeypatch):
    from ir_recommendation import archive, retrieval

    original = archive.index_digest(index)
    for module, name, value in [
        (retrieval, "STOP", retrieval.STOP | {"extra"}),
        (retrieval, "TITLE_WEIGHT", 3),
        (retrieval, "NORMALIZATION", "NFC"),
        (archive, "FEATURES", archive.FEATURES[::-1]),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(module, name, value)
            assert archive.index_digest(index) != original


def test_nondefault_pool_reaches_explorer(index, tmp_path):
    from ir_recommendation.benchmark import run
    from tools.build_demo import build

    folder = tmp_path / "run"
    run(folder, seeds=(7,), quick=True, pool=8)
    path = folder / "weights/models-7.npz"
    model = restore(path, index)
    assert model.reranker.pool == 8
    assert len(model.reranker.rank(index, "graph embeddings", k=40)) == 8
    build(path, folder / "demo.html")
    html = (folder / "demo.html").read_text(encoding="utf-8")
    assert '"ranknetPool":8' in html and "slice(0,db.ranknetPool)" in html
    assert '"sourceDepth":20' in html and "slice(0,db.sourceDepth)" in html


@pytest.mark.parametrize(
    "field,value",
    [
        ("format_version", 99),
        ("format_version", 1.0),
        ("index_digest", "wrong"),
        ("ranknet_pool", -1),
        ("ranknet_pool", [10]),
        ("ranknet_pool", True),
        ("embedding", None),
        ("user_ids", ["a", "a"]),
        ("ranknet", [0.0] * 5),
        ("ranknet_loss", [1.0]),
        ("als_items", np.zeros((96, 2))),
        ("bpr_users", np.zeros((1, 16))),
        ("bpr_loss", np.array([np.inf])),
        ("tower_loss", np.array([np.nan])),
        ("als_loss", np.array(["unsafe"], dtype=object)),
        ("documents", np.zeros((96, 32))),
    ],
)
def test_reject_bad_archives(index, checkpoint, tmp_path, field, value):
    with np.load(checkpoint, allow_pickle=False) as arrays:
        data = dict(arrays)
    if value is None:
        del data[field]
    else:
        data[field] = value
    path = tmp_path / "bad.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match="rebuild"):
        restore(path, index)


def test_unknown_legacy_file_and_cli_error(index, tmp_path, capsys):
    from ir_recommendation.cli import main

    path = tmp_path / REFERENCE.name
    with np.load(REFERENCE, allow_pickle=False) as arrays:
        np.savez(path, **dict(arrays))
    with pytest.raises(ValueError, match="unversioned"):
        restore(path, index)
    path.write_bytes(REFERENCE.read_bytes()[:500])
    with pytest.raises(SystemExit) as exc:
        main(["search", "data", "--method", "ranknet", "--weights", str(path)])
    assert exc.value.code == 2
    assert "python -m ir_recommendation benchmark" in capsys.readouterr().err


def test_compare_runs_checks_new_metadata_and_old_parameters(index, tmp_path):
    from shutil import copyfile

    from ir_recommendation.archive import save
    from tools.compare_runs import compare

    # Hold hardware constant. The only differences should be the new metadata.
    for name in ["metrics.csv", "rankings.csv"]:
        copyfile(REFERENCE.parents[1] / name, tmp_path / name)
    (tmp_path / "weights").mkdir()
    for original in REFERENCE.parent.glob("*.npz"):
        save(tmp_path / "weights" / original.name, index, restore(original, index))
    compare(tmp_path)
    bundle = restore(REFERENCE, index)
    path = tmp_path / "weights" / REFERENCE.name
    save(path, index, replace(bundle, reranker=replace(bundle.reranker, pool=7)))
    with pytest.raises(ValueError, match="pool"):
        compare(tmp_path)
    bundle.bpr.users[0, 0] += 1
    save(path, index, bundle)
    with pytest.raises(AssertionError, match="bpr_users"):
        compare(tmp_path)


@pytest.mark.parametrize("member", ["format_version.npy", "embedding.npy"])
def test_damaged_npz_member(index, checkpoint, tmp_path, member):
    from zipfile import ZipFile

    path = tmp_path / "damaged.npz"
    with ZipFile(checkpoint) as src, ZipFile(path, "w") as dest:
        for name in src.namelist():
            dest.writestr(name, b"broken" if name == member else src.read(name))
    with pytest.raises(ValueError, match="rebuild"):
        restore(path, index)
