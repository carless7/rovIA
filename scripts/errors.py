"""Where does a model fail? By distance, near the edges between classes, and rock by rock.

Usage: python scripts/errors.py --run <name> --set val [--sheet 12]

Writes results/errors_<set>.json. --sheet also draws the worst and best photos in logs/errors/, to look at them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from rovia.evaluate import EVAL_SIZE, SETS, dataset, load, predict
from rovia.models import TERRAIN, decode
from rovia.planner import BIG_ROCK, Camera, estimate_horizon

BANDS = (0, 3, 6, 10, 15, 30)  # metres
ROCK_SIZES = (0, 100, 400, 1600, EVAL_SIZE**2)  # pixels at 512 x 512
CLASSES = ("soil", "bedrock", "sand", "big rock")


def share(part: float, whole: float) -> float | None:
    return round(float(part / whole), 4) if whole else None


def near_edges(label: np.ndarray, reach: int = 8) -> np.ndarray:
    """Pixels within a few pixels of two different terrain classes."""
    touched = np.zeros((TERRAIN, *label.shape), bool)
    for k in range(TERRAIN):
        touched[k] = ndimage.maximum_filter(label == k, size=2 * reach + 1)
    return touched.sum(axis=0) > 1


def sheet(photos: list[dict], path: Path) -> None:
    from matplotlib import pyplot as plt

    from figures import paint

    fig, axes = plt.subplots(3, len(photos), figsize=(2.4 * len(photos), 7.8), squeeze=False)
    for column, photo in enumerate(photos):
        image = photo["image"].astype(float)
        low, high = np.percentile(image, (0.5, 99.5))
        image = np.clip((image - low) / max(high - low, 1), 0, 1) * 255
        shown = [
            np.repeat(image[..., None] / 255, 3, axis=2),
            paint(image, photo["guess"]),
            paint(image, photo["label"]),
        ]
        for ax, picture in zip(axes[:, column], shown, strict=True):
            ax.imshow(picture)
            ax.axis("off")
        axes[0, column].set_title(f"{photo['name'][:27]}\n{photo['accuracy']:.2f}", fontsize=7)
    fig.subplots_adjust(left=0, right=1, top=0.94, bottom=0, wspace=0.02, hspace=0.02)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--set", choices=SETS, default="val")
    p.add_argument("--sheet", type=int, default=0)
    args = p.parse_args()
    data = dataset(args.set)
    by_distance = np.zeros((len(BANDS) - 1, 2))  # right, total
    edges = np.zeros((2, 2))  # far from an edge or near it, by right or total
    rocks = np.zeros((len(ROCK_SIZES) - 1, 3))  # total, at least half found, not touched at all
    taken_as = np.zeros(TERRAIN + 1)  # what the big rocks were taken for
    alarms = []  # per photo: bedrock taken for big rock, then hits and union of big rock
    photos, i = [], 0
    for logits, targets in predict([load(f"logs/runs/{args.run}/best.ckpt")], data):
        classes, confidence = decode(logits)
        best = logits[:, :TERRAIN].argmax(dim=1)
        for k in range(len(targets)):
            label = torch.where(targets[k] < TERRAIN, targets[k], 255).byte().cpu().numpy()
            guess, shown = best[k].byte().cpu().numpy(), classes[k].byte().cpu().numpy()
            known, right = label != 255, guess == label
            camera = Camera(EVAL_SIZE, estimate_horizon(shown))
            distance = [camera.ground(row + 0.5, EVAL_SIZE / 2)[1] for row in range(EVAL_SIZE)]
            band = np.digitize(distance, BANDS[1:-1])
            for row_band in range(len(BANDS) - 1):
                rows = band == row_band
                by_distance[row_band] += right[rows][known[rows]].sum(), known[rows].sum()
            edge = near_edges(label)
            for near in (0, 1):
                part = known & (edge == bool(near))
                edges[near] += right[part].sum(), part.sum()
            objects, count = ndimage.label(label == BIG_ROCK)
            for rock in range(1, count + 1):
                inside = objects == rock
                found = (shown[inside] == BIG_ROCK).mean()
                rocks[np.digitize(inside.sum(), ROCK_SIZES[1:-1])] += 1, found >= 0.5, found == 0
            taken_as += np.bincount(shown[label == BIG_ROCK], minlength=TERRAIN + 1)
            is_rock, said_rock = label == BIG_ROCK, known & (guess == BIG_ROCK)
            alarms.append(((said_rock & (label == 1)).sum(), (is_rock & said_rock).sum(), (is_rock | said_rock).sum()))
            if known.sum() > 0.05 * known.size:
                photos.append(
                    {
                        "name": data.names[data.rows[i]],
                        "row": i,
                        "accuracy": float(right[known].mean()),
                        "confidence": float(confidence[k].cpu().numpy()[known].mean()),
                    }
                )
            i += 1
    photos.sort(key=lambda photo: photo["accuracy"])
    alarms = np.array(sorted(alarms, key=lambda a: -a[0]))
    wrong = edges[:, 1] - edges[:, 0]
    accuracy, sure = (np.array([p[key] for p in photos]) for key in ("accuracy", "confidence"))
    result = {
        "run": args.run,
        "set": args.set,
        "accuracy_by_distance_m": {
            f"{low}-{high}": {"accuracy": share(*by_distance[k]), "pixels": int(by_distance[k][1])}
            for k, (low, high) in enumerate(zip(BANDS, BANDS[1:], strict=False))
        },
        "edges": {
            "accuracy_far": share(*edges[0]),
            "accuracy_near": share(*edges[1]),
            "pixels_near": share(edges[1, 1], edges[:, 1].sum()),
            "errors_near": share(wrong[1], wrong.sum()),
        },
        "rocks_by_pixels": {
            f"{low}-{high}": {"rocks": int(n), "half_found": share(half, n), "missed": share(missed, n)}
            for (n, half, missed), low, high in zip(rocks, ROCK_SIZES, ROCK_SIZES[1:], strict=False)
        },
        "big_rock_taken_as": {
            name: share(n, taken_as.sum()) for name, n in zip((*CLASSES, "out of range"), taken_as, strict=True)
        },
        "bedrock_taken_for_big_rock": {
            "pixels": int(alarms[:, 0].sum()),
            "share_in_5_photos": share(alarms[:5, 0].sum(), alarms[:, 0].sum()),
            "share_in_10_photos": share(alarms[:10, 0].sum(), alarms[:, 0].sum()),
            "big_rock_iou": share(alarms[:, 1].sum(), alarms[:, 2].sum()),
            "big_rock_iou_without_10_photos": share(alarms[10:, 1].sum(), alarms[10:, 2].sum()),
        },
        "photos": {
            "median_accuracy": round(float(np.median(accuracy)), 4),
            "below_80": share((accuracy < 0.8).sum(), len(photos)),
            "correlation_confidence_accuracy": round(float(np.corrcoef(accuracy, sure)[0, 1]), 3),
            "worst": [{k: p[k] for k in ("name", "accuracy", "confidence")} for p in photos[:20]],
        },
    }
    out = Path("results") / f"errors_{args.set}.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({**result, "photos": {k: v for k, v in result["photos"].items() if k != "worst"}}, indent=1))

    if args.sheet:
        middle = len(photos) // 2 - args.sheet // 2
        groups = {"worst": photos[: args.sheet], "middle": photos[middle:][: args.sheet], "best": photos[-args.sheet :]}
        module = [load(f"logs/runs/{args.run}/best.ckpt")]
        rows = data.rows
        for name, group in groups.items():
            for photo in group:
                data.rows = rows[[photo["row"]]]
                logits, targets = next(predict(module, data))
                photo["image"] = data[0][0][0].numpy()
                photo["guess"] = decode(logits)[0][0].byte().cpu().numpy()
                photo["label"] = torch.where(targets[0] < TERRAIN, targets[0], 255).byte().cpu().numpy()
            for start in range(0, len(group), 6):
                sheet(group[start : start + 6], Path(f"logs/errors/{args.run}/{args.set}_{name}_{start // 6 + 1}.png"))


if __name__ == "__main__":
    main()
