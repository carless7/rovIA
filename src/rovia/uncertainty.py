"""How much a score could change with other photos.

Photos from the same rover stop look alike, so they are not independent. The bootstrap therefore draws whole stops,
not single photos: intervals come out wider, and more honest.
"""

from __future__ import annotations

import re

import numpy as np

from .files import MSL_NAME

MER_NAME = re.compile(r"([12])n\d{9}[a-z]{3}([0-9a-z]{4})")


def stop_of(name: str) -> str:
    """Rover stop of a photo, from its file name."""
    if match := MSL_NAME.match(name):
        return f"msl-{match[2]}-{match[3]}"
    if match := MER_NAME.match(name.lower()):
        return f"mer{match[1]}-{match[2]}"
    raise ValueError(f"unexpected file name: {name}")


def iou(matrices: np.ndarray) -> np.ndarray:
    """IoU per class for confusion matrices shaped (..., classes, classes). NaN for absent classes."""
    hit = np.diagonal(matrices, axis1=-2, axis2=-1).astype(np.float64)
    union = matrices.sum(-1) + matrices.sum(-2) - hit
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, hit / union, np.nan)


def draws(names: list[str], samples: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Group index of every photo, and how many times each group is drawn in every sample."""
    _, group = np.unique([stop_of(n) for n in names], return_inverse=True)
    groups = group.max() + 1
    return group, np.random.default_rng(seed).multinomial(groups, np.full(groups, 1 / groups), size=samples)


def resample(matrices: np.ndarray, names: list[str], samples: int = 2000, seed: int = 0) -> np.ndarray:
    """Confusion matrices of the resampled data sets, shaped (samples, classes, classes)."""
    group, times = draws(names, samples, seed)
    per_group = np.zeros((group.max() + 1, *matrices.shape[1:]))
    np.add.at(per_group, group, matrices)
    return np.tensordot(times, per_group, axes=1)


def interval(values: np.ndarray, level: float = 0.95) -> list[float]:
    tail = (1 - level) / 2 * 100
    return [round(float(v), 4) for v in np.nanpercentile(values, [tail, 100 - tail])]


def summary(matrices: np.ndarray, names: list[str], samples: int = 2000) -> dict:
    """Point estimates with 95 % intervals. miou_3 leaves out big rock, which is very rare in the expert sets."""
    matrices = np.asarray(matrices, dtype=np.float64)
    total, many = iou(matrices.sum(axis=0)), iou(resample(matrices, names, samples))
    result = {
        "stops": len({stop_of(n) for n in names}),
        "miou": round(float(np.nanmean(total)), 4),
        "miou_95": interval(np.nanmean(many, axis=1)),
        "miou_3": round(float(np.nanmean(total[:3])), 4),
        "miou_3_95": interval(np.nanmean(many[:, :3], axis=1)),
    }
    for k, name in enumerate(("soil", "bedrock", "sand", "big_rock")):
        result[name] = None if np.isnan(total[k]) else round(float(total[k]), 4)
        result[f"{name}_95"] = None if np.isnan(many[:, k]).all() else interval(many[:, k])
    return result


def difference(a: np.ndarray, b: np.ndarray, names: list[str], samples: int = 2000) -> dict:
    """mIoU of model a minus model b on the same photos. If the interval contains zero, there is no clear winner."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    point = np.nanmean(iou(a.sum(axis=0))) - np.nanmean(iou(b.sum(axis=0)))
    many = np.nanmean(iou(resample(a, names, samples)), axis=1) - np.nanmean(iou(resample(b, names, samples)), axis=1)
    low, high = interval(many)
    return {"difference": round(float(point), 4), "interval_95": [low, high], "clear": bool(low > 0 or high < 0)}
