"""Data loading.

scripts/build_cache.py turns the raw files into arrays of 512 x 512 bytes, so training never decodes a JPEG.
Targets are one byte per pixel: 0-3 terrain, 4 out of range (sky, rover, further than 30 m), 255 no label.
"""

from __future__ import annotations

import re
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

CACHE = Path("data/cache")
SPLITS = Path("splits/msl_ncam.csv")
MSL_NAME = re.compile(r"N[LR][AB]_(\d{9})EDR_[A-Z](\d{3})(\d{4})")


def parse_msl(name: str) -> tuple[int, str, str]:
    """Spacecraft clock, site and drive. Site and drive together are one stop of the rover."""
    match = MSL_NAME.match(name)
    if not match:
        raise ValueError(f"unexpected file name: {name}")
    return int(match[1]), match[2], match[3]


class CachedTerrain(Dataset):
    """Pairs of (image, target) as uint8 tensors, read from memory-mapped arrays."""

    def __init__(self, name: str, rows: np.ndarray | None = None, cache: Path = CACHE, target: str = "targets"):
        self.images_path = cache / f"{name}_images.npy"
        self.targets_path = cache / f"{name}_{target}.npy"
        self.names = (cache / f"{name}_names.txt").read_text(encoding="utf-8").split()
        self.rows = np.arange(len(self.names)) if rows is None else np.asarray(rows)
        self._arrays: tuple[np.ndarray, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._arrays is None:  # opened lazily so that each worker process has its own handle
            self._arrays = np.load(self.images_path, mmap_mode="r"), np.load(self.targets_path, mmap_mode="r")
        row = self.rows[i]
        image, target = (torch.from_numpy(np.array(a[row])) for a in self._arrays)
        return image[None], target

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_arrays": None}


def resize(images: torch.Tensor, targets: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Float images between 0 and 1 and byte targets, both at the requested size."""
    images = images.float() / 255
    if images.shape[-1] != size:
        images = F.interpolate(images, size=(size, size), mode="area")
        targets = F.interpolate(targets[:, None].float(), size=(size, size), mode="nearest")[:, 0].byte()
    return images, targets


def augment(images: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Flips, zoom, small tilts and light changes, on the GPU. No vertical flips: the sky is always up."""
    n, device = len(images), images.device

    def uniform(low: float, high: float) -> torch.Tensor:
        return torch.empty(n, device=device).uniform_(low, high)

    zoom, tilt = uniform(0.6, 1.0), uniform(-0.12, 0.12)
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 0, 1] = flip * zoom * tilt.cos(), -zoom * tilt.sin()
    theta[:, 1, 0], theta[:, 1, 1] = flip * zoom * tilt.sin(), zoom * tilt.cos()
    theta[:, 0, 2] = uniform(-1, 1) * (1 - zoom)
    theta[:, 1, 2] = uniform(-1, 1) * (1 - zoom)
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    images = F.grid_sample(images, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # Shift by one so that everything sampled outside the frame becomes 0, which then turns into "no label".
    shifted = (targets.float() + 1)[:, None]
    moved = F.grid_sample(shifted, grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]
    targets = torch.where(moved == 0, 255.0, moved - 1).byte()

    shape = (n, 1, 1, 1)
    images = images.clamp(0, 1) ** uniform(0.7, 1.4).view(shape)
    images = images * uniform(0.7, 1.4).view(shape) + uniform(-0.08, 0.08).view(shape)
    images = images + torch.randn_like(images) * uniform(0, 0.02).view(shape)
    return images.clamp(0, 1), targets


class MarsData(L.LightningDataModule):
    def __init__(
        self,
        size: int = 256,
        batch_size: int = 16,
        workers: int = 4,
        train_fraction: float = 1.0,
        extra_overlap: bool = False,
        rock_boost: float = 0.0,
    ):
        super().__init__()
        self.size, self.batch_size, self.workers = size, batch_size, workers
        self.train_fraction, self.extra_overlap, self.rock_boost = train_fraction, extra_overlap, rock_boost

    def setup(self, stage: str | None = None) -> None:
        table = pd.read_csv(SPLITS, dtype={"site": str, "drive": str})
        position = {name: i for i, name in enumerate(CachedTerrain("msl_train").names)}
        kinds = ["train", "excluded"] if self.extra_overlap else ["train"]
        train = table[table.split.isin(kinds)]
        if self.train_fraction < 1:
            train = train.sample(frac=self.train_fraction, random_state=0)
        self.train_rows = np.array([position[n] for n in train.name])
        self.val_rows = np.array([position[n] for n in table[table.split == "val"].name])
        self.weights = np.where(train.big_rock.to_numpy() > 0, 1.0 + self.rock_boost, 1.0)
        self.train_set = CachedTerrain("msl_train", self.train_rows)
        self.val_set = CachedTerrain("msl_train", self.val_rows)

    def _loader(self, dataset: Dataset, train: bool) -> DataLoader:
        sampler = None
        if train and self.rock_boost > 0:
            sampler = torch.utils.data.WeightedRandomSampler(self.weights, len(self.weights))
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=train and sampler is None,
            sampler=sampler,
            drop_last=train,
            num_workers=self.workers,
            persistent_workers=self.workers > 0,
            pin_memory=True,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_set, train=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, train=False)
