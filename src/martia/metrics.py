"""Segmentation metrics computed from a confusion matrix added up over the whole dataset.

Pixels without a label (255) never count. Averaging per image would give images with few labelled pixels the same
weight as fully labelled ones, so everything is accumulated first and divided once.
"""

from __future__ import annotations

import numpy as np
import torch

IGNORE = 255


def confusion(prediction: torch.Tensor, target: torch.Tensor, classes: int) -> torch.Tensor:
    """classes x classes matrix of pixel counts: rows are the truth, columns the prediction."""
    keep = target != IGNORE
    index = target[keep].long() * classes + prediction[keep].long()
    return torch.bincount(index, minlength=classes * classes).reshape(classes, classes)


def scores(matrix: torch.Tensor | np.ndarray) -> dict[str, object]:
    """Accuracy, IoU, precision, recall and F1. Classes absent from truth and prediction give NaN and are skipped."""
    m = np.asarray(matrix, dtype=np.float64)
    hit, truth, predicted = np.diag(m), m.sum(axis=1), m.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = hit / (truth + predicted - hit)
        recall = hit / truth
        precision = hit / predicted
        f1 = 2 * hit / (truth + predicted)
    return {
        "accuracy": float(hit.sum() / m.sum()) if m.sum() else float("nan"),
        "miou": float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan"),
        "macro_f1": float(np.nanmean(f1)) if np.isfinite(f1).any() else float("nan"),
        "iou": iou.tolist(),
        "recall": recall.tolist(),
        "precision": precision.tolist(),
        "f1": f1.tolist(),
        "pixels": truth.astype(np.int64).tolist(),
    }


class Reliability:
    """Calibration of the confidence: does 80 % confident mean right 80 % of the time?"""

    def __init__(self, bins: int = 15) -> None:
        self.bins = bins
        self.count = np.zeros(bins)
        self.correct = np.zeros(bins)
        self.confidence = np.zeros(bins)

    def update(self, confidence: torch.Tensor, prediction: torch.Tensor, target: torch.Tensor) -> None:
        keep = target != IGNORE
        conf = confidence[keep].double()
        right = (prediction[keep] == target[keep]).double()
        index = (conf * self.bins).long().clamp(0, self.bins - 1)
        self.count += torch.bincount(index, minlength=self.bins).cpu().numpy()
        self.correct += torch.bincount(index, weights=right, minlength=self.bins).cpu().numpy()
        self.confidence += torch.bincount(index, weights=conf, minlength=self.bins).cpu().numpy()

    def result(self) -> dict[str, object]:
        n = np.maximum(self.count, 1)
        accuracy, confidence = self.correct / n, self.confidence / n
        ece = float((self.count * np.abs(accuracy - confidence)).sum() / max(self.count.sum(), 1))
        # What happens if a person reviews everything below each confidence level.
        kept = self.count[::-1].cumsum()[::-1]
        right = self.correct[::-1].cumsum()[::-1]
        return {
            "ece": ece,
            "bins": [
                {
                    "from": i / self.bins,
                    "pixels": int(self.count[i]),
                    "confidence": float(confidence[i]),
                    "accuracy": float(accuracy[i]),
                }
                for i in range(self.bins)
            ],
            "coverage": [
                {
                    "min_confidence": i / self.bins,
                    "coverage": float(kept[i] / max(self.count.sum(), 1)),
                    "accuracy": float(right[i] / kept[i]) if kept[i] else None,
                }
                for i in range(self.bins)
            ],
        }
