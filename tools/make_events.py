"""Regenerate the fictional reader log. Uses topics only, never search judgments."""

import argparse
import csv
from pathlib import Path

from ir_recommendation.simulation import simulate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2718)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["user_id", "item_id", "time"])
        writer.writerows(simulate(args.seed))
