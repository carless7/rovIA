"""Made-up terrain, only to test the code before (and without) real data. Never used to report results."""

from __future__ import annotations

import numpy as np

from .planner import BEDROCK, BIG_ROCK, OUT, SAND, SOIL


def smooth_noise(rng: np.random.Generator, size: int, cells: int) -> np.ndarray:
    """Noise between 0 and 1 with blobs of roughly size / cells pixels."""
    coarse = rng.random((cells + 1, cells + 1))
    t = np.linspace(0, cells, size, endpoint=False)
    i, f = t.astype(int), t - t.astype(int)
    f = f * f * (3 - 2 * f)
    top = coarse[i][:, i] * (1 - f) + coarse[i][:, i + 1] * f
    bottom = coarse[i + 1][:, i] * (1 - f) + coarse[i + 1][:, i + 1] * f
    return top * (1 - f[:, None]) + bottom * f[:, None]


def terrain(seed: int, size: int = 512, rocks: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """A grey image between 0 and 1 and its mask, with a sky band marked as out of range."""
    rng = np.random.default_rng(seed)
    mask = np.full((size, size), SOIL, dtype=np.uint8)
    mask[smooth_noise(rng, size, 5) > 0.62] = SAND
    mask[smooth_noise(rng, size, 6) > 0.68] = BEDROCK
    horizon = int(size * rng.uniform(0.15, 0.3))
    rows, cols = np.mgrid[:size, :size]
    for _ in range(rocks):
        r, c = rng.uniform(horizon, size), rng.uniform(0, size)
        radius = 3 + (r - horizon) / size * 28 * rng.uniform(0.5, 1.2)
        mask[((rows - r) / (radius * 0.8)) ** 2 + ((cols - c) / radius) ** 2 < 1] = BIG_ROCK
    mask[:horizon] = OUT
    shade = np.array([0.45, 0.62, 0.36, 0.22, 0.85])[mask]
    grain = rng.normal(0, 0.04, mask.shape) + 0.08 * (smooth_noise(rng, size, 24) - 0.5)
    return np.clip(shade + grain, 0, 1).astype(np.float32), mask
