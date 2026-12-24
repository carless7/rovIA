"""Turn the raw AI4Mars files into 512 x 512 arrays.

Usage: python scripts/build_cache.py

The split is made apart, by scripts/make_split.py.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from rovia.files import CACHE

RAW = Path("data/raw")
SIZE = 512
WORKERS, BLOCK = 8, 512


def read_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        grey = image.convert("L")
        if grey.size[0] != grey.size[1]:
            raise ValueError(f"not square: {path}")
        return np.asarray(grey.resize((SIZE, SIZE), Image.Resampling.BOX))


def read_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST))


def msl_example(job: tuple[str, str]) -> tuple[np.ndarray, np.ndarray, bool]:
    """Image, target and whether both masks exist. `job` is the image stem and the label path."""
    stem, label_path = job
    target = read_mask(Path(label_path)).copy()
    masks = [
        RAW / "msl/rover_mask" / f"{stem.replace('EDR', 'MXY')}.png",
        RAW / "msl/range_mask" / f"{stem.replace('EDR', 'RNG')}.png",
    ]
    complete = all(m.exists() for m in masks)
    if complete:
        for mask in masks:
            target[(read_mask(mask) > 0) & (target == 255)] = 4
    return read_image(RAW / "msl/images" / f"{stem}.JPG"), target, complete


def mer_example(job: tuple[str, str]) -> tuple[np.ndarray, np.ndarray, bool]:
    image, label = job
    return read_image(Path(image)), read_mask(Path(label)), False


def save(name: str, jobs: list[tuple[str, str]], names: list[str], reader, target: str = "targets") -> np.ndarray:
    """Write the arrays and return the number of pixels of each value (0-4, none) for every photo."""
    CACHE.mkdir(parents=True, exist_ok=True)
    counts, incomplete = np.zeros((len(jobs), 6), dtype=np.int64), 0
    header = {"descr": "|u1", "fortran_order": False, "shape": (len(jobs), SIZE, SIZE)}
    with (
        ProcessPoolExecutor(WORKERS) as pool,
        open(CACHE / f"{name}_images.npy", "wb") as images,
        open(CACHE / f"{name}_{target}.npy", "wb") as targets,
    ):
        for file in (images, targets):
            np.lib.format.write_array_header_1_0(file, header)
        # Block by block: otherwise the workers get ahead of the disk and the results pile up in memory.
        for start in range(0, len(jobs), BLOCK):
            block = pool.map(reader, jobs[start : start + BLOCK], chunksize=16)
            for i, (image, mask, complete) in enumerate(block, start):
                images.write(image.tobytes())
                targets.write(mask.tobytes())
                histogram = np.bincount(mask.ravel(), minlength=256)
                counts[i, :5], counts[i, 5] = histogram[:5], histogram[255]
                if counts[i].sum() != mask.size:
                    raise ValueError(f"unexpected label values in {jobs[i]}")
                incomplete += not complete
            if start // BLOCK % 5 == 0:
                print(f"  {start + BLOCK} / {len(jobs)}", flush=True)
    (CACHE / f"{name}_names.txt").write_text("\n".join(names), encoding="utf-8")
    np.save(CACHE / f"{name}_{target}_counts.npy", counts)
    print(f"{name}/{target}: {len(jobs)} photos, {incomplete} without range or rover mask", flush=True)
    return counts


def main() -> None:
    labels = sorted((RAW / "msl/labels_train").glob("*.png"))
    names = [p.stem for p in labels]
    save("msl_train", [(p.stem, str(p)) for p in labels], names, msl_example)

    for k in (3, 2, 1):
        files = sorted((RAW / f"msl/labels_test_min{k}").glob("*.png"))
        stems = [p.stem.removesuffix("_merged") for p in files]
        save("msl_test", [(s, str(p)) for s, p in zip(stems, files, strict=True)], stems, msl_example, f"min{k}")

    images = {p.stem.lower(): p for p in (RAW / "mer/images").iterdir()}
    for k in (3, 2, 1):
        jobs, stems = [], []
        for path in sorted((RAW / f"mer/labels_test_min{k}").glob("*.png")):
            stem = path.stem.split("_")[0].lower()
            if stem in images:
                jobs.append((str(images[stem]), str(path)))
                stems.append(stem)
        save("mer_test", jobs, stems, mer_example, f"min{k}")


if __name__ == "__main__":
    main()
