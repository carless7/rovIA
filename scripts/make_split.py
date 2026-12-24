"""Write splits/msl_ncam.csv, the train / validation / test split used everywhere.

Usage: python scripts/make_split.py            # checks that the committed split can be reproduced
       python scripts/make_split.py --write    # writes it

- test: the 322 photos labelled by experts, untouched.
- excluded: training photos taken at a rover stop that also appears in the test, or practically at the same place
  (same site, drive counter within 10: the rover had hardly moved).
- val: whole sites, so that no place is in both train and validation.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from rovia.files import CACHE, SPLITS, parse_msl

VAL_SHARE = 0.12
SAME_PLACE = 10
CLASSES = ["soil", "bedrock", "sand", "big_rock"]


def choose_validation(table: pd.DataFrame) -> list[str]:
    """Whole sites with about VAL_SHARE of the photos and a class mix close to the overall one."""
    pool = table[table.split == "train"]
    sites = pool.groupby("site")[CLASSES].sum()
    photos = pool.groupby("site").size()
    overall = sites.sum() / sites.sum().sum()
    rng, best = np.random.default_rng(0), (np.inf, [])
    for _ in range(5000):
        chosen, total = [], 0
        for site in rng.permutation(sites.index):
            if total >= VAL_SHARE * len(pool):
                break
            chosen.append(site)
            total += photos[site]
        if total > (VAL_SHARE + 0.03) * len(pool):
            continue
        mix = sites.loc[chosen].sum() / sites.loc[chosen].sum().sum()
        distance = float(np.abs(np.log((mix + 1e-6) / (overall + 1e-6))).sum())
        if distance < best[0]:
            best = distance, chosen
    return best[1]


def build() -> pd.DataFrame:
    def read(name: str, target: str) -> tuple[list[str], np.ndarray]:
        names = (CACHE / f"{name}_names.txt").read_text(encoding="utf-8").split()
        return names, np.load(CACHE / f"{name}_{target}_counts.npy")

    test_names, test_counts = read("msl_test", "min1")
    test_drives: dict[str, set[int]] = {}
    for name in test_names:
        _, site, drive = parse_msl(name)
        test_drives.setdefault(site, set()).add(int(drive))

    rows = []
    for name, count in zip(*read("msl_train", "targets"), strict=True):
        clock, site, drive = parse_msl(name)
        near = any(abs(int(drive) - d) <= SAME_PLACE for d in test_drives.get(site, ()))
        rows.append((name, clock, site, drive, "excluded" if near else "train", *count[:4]))
    for name, count in zip(test_names, test_counts, strict=True):
        rows.append((name, *parse_msl(name), "test", *count[:4]))
    table = pd.DataFrame(rows, columns=["name", "clock", "site", "drive", "split", *CLASSES])
    chosen = choose_validation(table)
    table.loc[(table.split == "train") & table.site.isin(chosen), "split"] = "val"
    return table.sort_values(["split", "name"]).reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    table = build()
    share = table.groupby("split")[CLASSES].sum()
    share = (share.div(share.sum(axis=1), axis=0) * 100).round(3)
    share.insert(0, "photos", table.groupby("split").size())
    share.insert(1, "sites", table.groupby("split").site.nunique())
    share["photos_with_rock"] = table[table.big_rock > 0].groupby("split").size()
    print(share.to_string())
    if args.write:
        SPLITS.parent.mkdir(exist_ok=True)
        table.to_csv(SPLITS, index=False, lineterminator="\n")
        print(f"written {SPLITS}")
    else:
        same = pd.read_csv(SPLITS, dtype={"site": str, "drive": str}).equals(table)
        print("the committed split is reproduced" if same else "DIFFERENT from the committed split")
        sys.exit(not same)


if __name__ == "__main__":
    main()
