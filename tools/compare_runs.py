"""Audit all ranking IDs, scores, histories and trained parameters."""

import argparse
import csv
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "reference"


def compare(folder):
    strings = {"task", "cohort", "unit", "seed", "model", "ranked", "units"}
    for filename in ["metrics.csv", "rankings.csv"]:
        with (
            (REFERENCE / filename).open(encoding="utf-8", newline="") as a,
            (folder / filename).open(encoding="utf-8", newline="") as b,
        ):
            count = 0
            for line, (x, y) in enumerate(
                zip(csv.DictReader(a), csv.DictReader(b), strict=True), 2
            ):
                if x.keys() != y.keys():
                    raise ValueError(f"Columns differ in {filename}")
                for k in x:
                    same = (
                        x[k] == y[k]
                        if k in strings
                        else np.isclose(float(x[k]), float(y[k]), atol=1e-6, rtol=1e-5)
                    )
                    if not same:
                        raise ValueError(
                            f"{filename} line {line}, {k} differs. Expected {x[k]}, found {y[k]}"
                        )
                count += 1
            print(f"{count} matching rows in {filename}")
    for original in sorted((REFERENCE / "weights").glob("*.npz")):
        with (
            np.load(original, allow_pickle=False) as a,
            np.load(folder / "weights" / original.name, allow_pickle=False) as b,
        ):
            if set(a.files) != set(b.files):
                raise ValueError(f"Different parameter sets in {original.name}")
            for name in a.files:
                if a[name].dtype.kind == "U":
                    np.testing.assert_array_equal(a[name], b[name])
                else:
                    np.testing.assert_allclose(
                        a[name], b[name], atol=1e-6, rtol=1e-5, err_msg=name
                    )
        print(f"Verified {original.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    compare(parser.parse_args().folder)
