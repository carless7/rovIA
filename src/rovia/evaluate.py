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
    GRID,
    Camera,
    PlannerConfig,
    cost_grid,
    default_start,
    estimate_horizon,
    hazard_on_route,
    plan,
    straight_line,
)
from .train import EVAL_SIZE, LitSegmenter
from .uncertainty import summary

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


def route_check(
    prediction: np.ndarray, confidence: np.ndarray, target: np.ndarray, rng: np.random.Generator, goals: int = 4
) -> list[dict]:
    """Plan on the prediction, then look at the experts' labels to see what each route really crosses."""
    camera = Camera(EVAL_SIZE, estimate_horizon(prediction))
    cost = cost_grid(prediction, camera, PlannerConfig(), confidence)
    start = default_start(cost)
    if start is None:
        return []
    step = EVAL_SIZE // GRID
    labelled = (target.reshape(GRID, step, GRID, step) < TERRAIN).mean(axis=(1, 3)) > 0.5
    # Goals sit on safe ground according to the experts, far enough for the route to mean something.
    safe = labelled & (np.isin(target, (2, 3)).reshape(GRID, step, GRID, step).sum(axis=(1, 3)) == 0)
    rows, cols = np.nonzero(safe)
    far = np.hypot(rows - start[0], cols - start[1]) > GRID / 3
    candidates = np.stack([rows[far], cols[far]], axis=1)
    if not len(candidates):
        return []
    results = []
    for index in rng.choice(len(candidates), size=min(goals, len(candidates)), replace=False):
        goal = (int(candidates[index][0]), int(candidates[index][1]))
        route = plan(cost, camera, goal, start)
        direct = hazard_on_route(straight_line(start, goal), target)
        found = hazard_on_route(route.cells, target) if route.status == "ok" else None
        results.append({"status": route.status, "length_m": route.length_m, "route": found, "straight": direct})
    return results


def summarise_routes(routes: list[dict]) -> dict:
    """Share of routes that touch sand or rock at least once, only where the experts labelled the ground."""
    done = [r for r in routes if r["status"] == "ok" and r["route"]["labelled_cells"] >= 10]

    def unsafe(kind: str, hazard: str) -> float:
        return float(np.mean([r[kind][hazard] > 0 for r in done])) if done else float("nan")

    # The interesting cases: going straight would have crossed sand or rock.
    risky = [r for r in done if r["straight"]["sand"] + r["straight"]["big rock"] > 0]
    return {
        "requested": len(routes),
        "found": sum(r["status"] == "ok" for r in routes),
        "scored": len(done),
        "straight_touches_sand": unsafe("straight", "sand"),
        "route_touches_sand": unsafe("route", "sand"),
        "straight_touches_rock": unsafe("straight", "big rock"),
        "route_touches_rock": unsafe("route", "big rock"),
        "risky": len(risky),
        "risky_solved": (
            float(np.mean([r["route"]["sand"] + r["route"]["big rock"] == 0 for r in risky])) if risky else None
        ),
        "sand_share_straight": float(np.mean([r["straight"]["sand"] for r in done])) if done else None,
        "sand_share_route": float(np.mean([r["route"]["sand"] for r in done])) if done else None,
    }


def evaluate(modules: list[LitSegmenter], name: str, routes: bool = False, flip: bool = False) -> dict:
    data = dataset(name)
    total = torch.zeros(TERRAIN, TERRAIN, dtype=torch.long)
    reliability, photos, found = Reliability(), [], []
    rng, i = np.random.default_rng(0), 0
    for logits, targets in predict(modules, data, flip=flip):
        terrain = torch.where(targets < TERRAIN, targets, 255)
        confidence, guess = logits[:, :TERRAIN].softmax(dim=1).max(dim=1)
        reliability.update(confidence, guess, terrain)
        classes, doubt = decode(logits)
        for k in range(len(targets)):
            matrix = confusion(guess[k], terrain[k], TERRAIN).cpu()
            total += matrix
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
                found += route_check(
                    classes[k].byte().cpu().numpy(), doubt[k].cpu().numpy(), terrain[k].byte().cpu().numpy(), rng
                )
            i += 1
    result = {"set": name, "photos": len(data), **scores(total), "matrix": total.tolist()}
    result["reliability"] = reliability.result()
    if routes:
        result["routes"] = summarise_routes(found)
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
        short = {k: result[k] for k in ("set", "photos", "accuracy", "miou", "iou", "pixels")}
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
