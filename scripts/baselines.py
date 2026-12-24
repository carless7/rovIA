"""The two simplest baselines, scored on validation exactly like the networks.

1. Always answer the most common class.
2. Random forest on hand-made features of each pixel: brightness, texture at three scales and height in the photo.

Usage: python scripts/baselines.py [--expert-sets]

--expert-sets also scores the expert labels. Use it only once, together with the final models.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch.nn import functional as F

from rovia.data import CachedTerrain, MarsData
from rovia.evaluate import dataset
from rovia.metrics import confusion, scores
from rovia.models import TERRAIN

GRID = 128  # features and predictions are made on 128 x 128 cells, then enlarged to 512 x 512
FEATURES = (
    ["brightness", "row"]
    + [f"{kind} {k}px" for k in (4, 12, 36) for kind in ("mean", "texture")]
    + ["vertical edges", "horizontal edges"]
)


def features(image: torch.Tensor) -> np.ndarray:
    """One row of features per cell, from a byte image of 512 x 512."""
    x = image.float()[None] / 255
    x = (x - x.mean()) / (x.std() + 1e-3)  # the same per-photo normalisation as the networks
    small = F.avg_pool2d(x, 4)
    maps = [small, torch.linspace(0, 1, GRID).view(1, 1, GRID, 1).expand(1, 1, GRID, GRID)]
    for size in (1, 3, 9):
        kernel, pad = size, size // 2
        mean = F.avg_pool2d(small, kernel, 1, pad, count_include_pad=False)
        square = F.avg_pool2d(F.avg_pool2d(x * x, 4), kernel, 1, pad, count_include_pad=False)
        maps += [mean, (square - mean * mean).clamp_min(0).sqrt()]
    dx = F.avg_pool2d((x[..., 1:] - x[..., :-1]).abs(), (4, 4), ceil_mode=True)
    dy = F.avg_pool2d((x[..., 1:, :] - x[..., :-1, :]).abs(), (4, 4), ceil_mode=True)
    maps += [dx[..., :GRID, :GRID], dy[..., :GRID, :GRID]]
    return torch.cat(maps, dim=1)[0].flatten(1).T.numpy()


def cells(target: torch.Tensor) -> np.ndarray:
    return target[2::4, 2::4].flatten().numpy()


def score(data: CachedTerrain, rows: np.ndarray, predict) -> dict:
    total = torch.zeros(TERRAIN, TERRAIN, dtype=torch.long)
    for i in rows:
        image, target = data[int(i)]
        guess = torch.from_numpy(predict(image)).view(GRID, GRID).repeat_interleave(4, 0).repeat_interleave(4, 1)
        total += confusion(guess, torch.where(target < TERRAIN, target, 255), TERRAIN)
    return scores(total)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-photos", type=int, default=1500)
    p.add_argument("--val-photos", type=int, default=0, help="0 means all")
    p.add_argument("--expert-sets", action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    module = MarsData()
    module.setup()

    start, x, y = time.time(), [], []
    for i in rng.choice(len(module.train_set), args.train_photos, replace=False):
        image, target = module.train_set[int(i)]
        labels = cells(target)
        known = np.flatnonzero(labels < TERRAIN)
        if len(known):
            pick = rng.choice(known, min(80, len(known)), replace=False)
            x.append(features(image)[pick])
            y.append(labels[pick])
    x, y = np.concatenate(x), np.concatenate(y)
    print(f"{len(y)} training cells, {time.time() - start:.0f}s", flush=True)
    forest = RandomForestClassifier(
        80,
        min_samples_leaf=10,
        max_depth=18,
        max_samples=0.5,
        class_weight="balanced_subsample",
        n_jobs=args.jobs,
        random_state=0,
    ).fit(x, y)
    print(f"forest trained, {time.time() - start:.0f}s", flush=True)
    common = int(np.bincount(y).argmax())
    models = {
        "majority": lambda image: np.full(GRID * GRID, common, dtype=np.uint8),
        "random_forest": lambda image: forest.predict(features(image)).astype(np.uint8),
    }
    sets = {"val": module.val_set}
    if args.expert_sets:
        sets |= {name: dataset(name) for name in ("msl_min1", "msl_min3", "mer_min1", "mer_min3")}
    results: dict[str, dict] = {}
    for name, data in sets.items():
        rows = np.arange(len(data))
        if name == "val" and args.val_photos:
            rows = rng.choice(rows, args.val_photos, replace=False)
        for model, predict in models.items():
            result = score(data, rows, predict)
            results.setdefault(model, {})[name] = {**result, "photos": len(rows)}
            print(
                model, name, f"miou={result['miou']:.3f} accuracy={result['accuracy']:.3f}", result["iou"], flush=True
            )
    order = np.argsort(-forest.feature_importances_)
    results["random_forest"]["importance"] = {
        FEATURES[i]: round(float(forest.feature_importances_[i]), 4) for i in order
    }
    name = "baselines_expert" if args.expert_sets else "baselines"
    out = Path("results") / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
