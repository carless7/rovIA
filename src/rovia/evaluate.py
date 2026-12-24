"""Score a trained model on one data set, photo by photo.

Usage: python -m rovia.evaluate --checkpoint logs/runs/<name>/best.ckpt --set val

Sets: val, msl_min1, msl_min2, msl_min3, mer_min1, mer_min2, mer_min3. The number after "min" is how many experts
must have labelled a pixel (they must always agree). The expert sets are the test: open them once, with the
model already chosen on validation.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import CachedTerrain, resize
from .files import SPLITS
from .metrics import Reliability, confusion, scores
from .models import TERRAIN, decode
from .planner import (
    BIG_ROCK,
    GRID,
    OUT,
    SAND,
    Camera,
    PlannerConfig,
    Route,
    cost_grid,
    estimate_horizon,
    hazard_on_route,
    nearest_free,
    plan,
    straight_line,
)
from .train import EVAL_SIZE, LitSegmenter
from .uncertainty import draws, interval, summary

SETS = ("val", "msl_min1", "msl_min2", "msl_min3", "mer_min1", "mer_min2", "mer_min3")


def load(checkpoint: str | Path) -> LitSegmenter:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    module = LitSegmenter(**{**saved["hyper_parameters"], "pretrained": False})
    module.load_state_dict(saved["state_dict"])
    return module.eval()


def dataset(name: str) -> CachedTerrain:
    if name == "val":
        table = pd.read_csv(SPLITS, dtype={"site": str, "drive": str})
        position = {n: i for i, n in enumerate(CachedTerrain("msl_train").names)}
        return CachedTerrain("msl_train", np.array([position[n] for n in table[table.split == "val"].name]))
    source, agreement = name.split("_")
    return CachedTerrain(f"{source}_test", target=agreement)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(
    modules: list[LitSegmenter], data: CachedTerrain, batch: int = 8, flip: bool = False
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Logits at 512 x 512 and targets, batch by batch. Several models are averaged as probabilities."""
    where = device()
    for module in modules:
        module.to(where)
    for images, targets in DataLoader(data, batch_size=batch):
        images, targets = images.to(where), targets.to(where)
        terrain, out, n = 0.0, 0.0, 0
        for module in modules:
            small, _ = resize(images, targets, module.hparams.size)
            for mirrored in (False, True) if flip else (False,):
                with torch.autocast(where.type, torch.bfloat16, enabled=where.type == "cuda"):
                    logits = module(small.flip(-1) if mirrored else small)
                logits = logits.float().flip(-1) if mirrored else logits.float()
                logits = F.interpolate(logits, size=(EVAL_SIZE, EVAL_SIZE), mode="bilinear", align_corners=False)
                terrain = terrain + logits[:, :TERRAIN].softmax(dim=1)
                out = out + logits[:, TERRAIN:].sigmoid()
                n += 1
        terrain = (terrain / n).clamp_min(1e-8).log()
        out = torch.logit((out / n).clamp(1e-6, 1 - 1e-6))
        yield torch.cat([terrain, out], dim=1), targets


def route_requests(
    target: np.ndarray, seed: int, goals: int = 4
) -> tuple[tuple[int, int], list[tuple[int, int]]] | None:
    """Start and goals on ground that the experts call safe. They depend only on the labels, never on the model."""
    step = EVAL_SIZE // GRID
    blocks = target.reshape(GRID, step, GRID, step)
    labelled = (blocks < TERRAIN).mean(axis=(1, 3)) > 0.5
    safe = labelled & ~np.isin(blocks, (SAND, BIG_ROCK)).any(axis=(1, 3))
    start = nearest_free(np.where(safe, 1.0, np.inf), GRID - 1, GRID // 2, GRID)
    if start is None:
        return None
    rows, cols = np.nonzero(safe)
    far = np.hypot(rows - start[0], cols - start[1]) > GRID / 3
    candidates = np.stack([rows[far], cols[far]], axis=1)
    if not len(candidates):
        return None
    chosen = np.random.default_rng(seed).choice(len(candidates), size=min(goals, len(candidates)), replace=False)
    return start, [(int(candidates[i][0]), int(candidates[i][1])) for i in chosen]


def planned(
    mask: np.ndarray, confidence: np.ndarray | None, target: np.ndarray, start: tuple[int, int], goals: list
) -> list[tuple[str, dict | None]]:
    """Plan every trip on one map, then look at the labels to see what each route really crosses.

    Trips start at the edge of the rover's body, which the network may draw a little larger. As in the web app, the
    route then starts at the closest free cell, and the straight stretch up to there also counts.
    """
    camera = Camera(EVAL_SIZE, estimate_horizon(mask))
    cost = cost_grid(mask, camera, PlannerConfig(), confidence)
    free = nearest_free(cost, *start, GRID)
    results = []
    for goal in goals:
        route = plan(cost, camera, goal, free) if free else Route("no_start")
        crossed = None
        if route.status == "ok":
            crossed = hazard_on_route(straight_line(start, free)[:-1] + route.cells, target)
        results.append((route.status, crossed))
    return results


def route_check(prediction: np.ndarray, confidence: np.ndarray, target: np.ndarray, seed: int) -> list[dict]:
    """The same trips in three ways: planned on the prediction, in a straight line, and planned on the labels.

    The last one tells whether a clean way exists at all. Often it does not: sand fills the whole width of the photo.
    """
    requests = route_requests(target, seed)
    if requests is None:
        return []
    start, goals = requests
    labels = np.where(target < TERRAIN, target, OUT).astype(np.uint8)
    return [
        {
            "status": status,
            "route": crossed,
            "straight": hazard_on_route(straight_line(start, goal), target),
            "ideal": ideal,
        }
        for goal, (status, crossed), (_, ideal) in zip(
            goals,
            planned(prediction, confidence, target, start, goals),
            planned(labels, None, target, start, goals),
            strict=True,
        )
    ]


def summarise_routes(trips: list[dict]) -> dict:
    """How often a route touches sand or rock, according to the labels. Every trip carries the "name" of its photo.

    A route that is not found counts as a failure, so a model cannot look safe by blocking everything. Cells without
    labels are not counted, so the labelled share is reported next to the result.
    """

    def clean(crossed: dict | None) -> bool:
        return crossed is not None and crossed["sand"] == 0 and crossed["big rock"] == 0

    def danger(crossed: dict) -> float:
        return crossed["sand"] + crossed["big rock"]

    def share(values: list) -> float | None:
        return round(float(np.mean(values)), 4) if values else None

    risky = [t for t in trips if not clean(t["straight"])]
    avoidable = [t for t in risky if clean(t["ideal"])]
    found = [t for t in trips if t["route"]]
    solvable = [t for t in avoidable if t["route"]]
    result = {
        "requested": len(trips),
        "found": len(found),
        "clean_straight": share([clean(t["straight"]) for t in trips]),
        "clean_route": share([clean(t["route"]) for t in trips]),
        "labelled_share": share([t["route"]["labelled_cells"] / t["route"]["cells"] for t in found]),
        "risky": len(risky),  # going straight touches sand or rock
        "avoidable": len(avoidable),  # and a clean way exists on the labels
        "avoidable_photos": len({t["name"] for t in avoidable}),
        "avoidable_solved": share([clean(t["route"]) for t in avoidable]),
        "danger_share_straight": share([danger(t["straight"]) for t in solvable]),
        "danger_share_route": share([danger(t["route"]) for t in solvable]),
    }
    if avoidable:
        group, times = draws([t["name"] for t in avoidable])
        solved = np.bincount(group, [clean(t["route"]) for t in avoidable])
        with np.errstate(invalid="ignore"):
            result["avoidable_solved_95"] = interval(times @ solved / (times @ np.bincount(group)))
    return result


def evaluate(modules: list[LitSegmenter], name: str, routes: bool = False, flip: bool = False) -> dict:
    data = dataset(name)
    total = torch.zeros(TERRAIN, TERRAIN, dtype=torch.long)
    reliability, photos, found = Reliability(), [], []
    hidden = torch.zeros(TERRAIN, dtype=torch.long)  # labelled terrain that the app would show as out of range
    i = 0
    for logits, targets in predict(modules, data, flip=flip):
        terrain = torch.where(targets < TERRAIN, targets, 255)
        confidence, guess = logits[:, :TERRAIN].softmax(dim=1).max(dim=1)
        reliability.update(confidence, guess, terrain)
        classes, doubt = decode(logits)
        for k in range(len(targets)):
            matrix = confusion(guess[k], terrain[k], TERRAIN).cpu()
            total += matrix
            covered = terrain[k][(classes[k] == TERRAIN) & (terrain[k] != 255)]
            hidden += torch.bincount(covered.long(), minlength=TERRAIN).cpu()
            one = scores(matrix)
            photos.append(
                {
                    "name": data.names[data.rows[i]],
                    "accuracy": one["accuracy"],
                    "miou": one["miou"],
                    "labelled": int(matrix.sum()),
                    "matrix": matrix.flatten().tolist(),
                    "confidence": float(confidence[k][terrain[k] != 255].mean()) if matrix.sum() else None,
                }
            )
            if routes:
                trips = route_check(
                    classes[k].byte().cpu().numpy(), doubt[k].cpu().numpy(), terrain[k].byte().cpu().numpy(), i
                )
                found += [{"name": photos[-1]["name"], **t} for t in trips]
            i += 1
    result = {"set": name, "photos": len(data), **scores(total), "matrix": total.tolist()}
    result["shown_as_out"] = [round(float(h / max(t, 1)), 4) for h, t in zip(hidden, total.sum(dim=1), strict=True)]
    result["reliability"] = reliability.result()
    if routes:
        result["routes"] = summarise_routes(found)
        result["trips"] = found
    matrices = np.array([p["matrix"] for p in photos]).reshape(-1, TERRAIN, TERRAIN)
    result["uncertainty"] = summary(matrices, [p["name"] for p in photos])
    result["per_photo"] = photos
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", nargs="+", required=True, help="several checkpoints are averaged")
    p.add_argument("--set", choices=SETS, nargs="+", default=["val"])
    p.add_argument("--routes", action="store_true")
    p.add_argument("--flip", action="store_true", help="also average with the mirrored photo")
    p.add_argument("--out", type=Path, help="folder for the full JSON results")
    args = p.parse_args()
    modules = [load(c) for c in args.checkpoint]
    for name in args.set:
        result = evaluate(modules, name, args.routes, args.flip)
        short = {k: result[k] for k in ("set", "photos", "accuracy", "miou", "iou", "pixels", "shown_as_out")}
        print(
            json.dumps(
                {
                    **short,
                    "ece": result["reliability"]["ece"],
                    "uncertainty": result["uncertainty"],
                    "routes": result.get("routes"),
                }
            ),
            flush=True,
        )
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
