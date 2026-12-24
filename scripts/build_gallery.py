"""Write the web gallery described in docs/contract.md.

Usage: python scripts/build_gallery.py --checkpoint logs/runs/<name>/best.ckpt --items web/gallery-items.json

The items file is a list of {"id", "set", "name", "kind", "title", "note"}. Without it, a first version is picked
automatically, only good for development.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from rovia.data import CachedTerrain
from rovia.evaluate import dataset, load, predict
from rovia.metrics import confusion, scores
from rovia.models import TERRAIN, decode
from rovia.planner import estimate_horizon

RAW = Path("data/raw")
OUT = Path("web/public/gallery")


def original(source: str, name: str) -> Path:
    if source == "mer":
        return next(p for p in (RAW / "mer/images").iterdir() if p.stem.lower() == name)
    return RAW / "msl/images" / f"{name}.JPG"


def rover(source: str, name: str) -> str:
    return {"1": "Opportunity", "2": "Spirit"}[name[0]] if source == "mer" else "Curiosity"


def brighten(image: Image.Image) -> Image.Image:
    """Many photos are very dark. Stretch them for display only; the network receives the original values."""
    values = np.asarray(image.convert("L"), dtype=np.float32)
    low, high = np.percentile(values, (0.5, 99.5))
    values = np.clip((values - low) / max(high - low, 1), 0, 1) ** 0.85
    return Image.fromarray((values * 255).round().astype(np.uint8))


def automatic(count: int = 12) -> list[dict]:
    items = []
    for name, n in (("msl_min1", count - 3), ("mer_min1", 3)):
        names = dataset(name).names
        for i, k in enumerate(np.linspace(5, len(names) - 5, n).astype(int)):
            kind = "other_rover" if name.startswith("mer") else "success"
            text = {"en": "", "ca": ""}
            items.append(
                {
                    "id": f"{name[:3]}-{i + 1:03d}",
                    "set": name,
                    "name": names[k],
                    "kind": kind,
                    "title": text,
                    "note": text,
                }
            )
    return items


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--items", type=Path)
    args = p.parse_args()
    items = json.loads(args.items.read_text(encoding="utf-8")) if args.items else automatic()
    module = load(args.checkpoint)
    if OUT.exists():
        shutil.rmtree(OUT)
    result = []
    for item in items:
        full: CachedTerrain = dataset(item["set"])
        position = [full.names[r] for r in full.rows].index(item["name"])
        full.rows = full.rows[[position]]
        logits, target = next(predict([module], full))
        prediction, confidence = (t[0].cpu() for t in decode(logits))
        label = target[0].cpu()
        terrain = torch.where(label < TERRAIN, label, 255)
        score = scores(confusion(logits[0, :TERRAIN].argmax(dim=0).cpu(), terrain, TERRAIN))
        source = item["set"].split("_")[0]
        folder = OUT / item["id"]
        folder.mkdir(parents=True)
        with Image.open(original(source, item["name"])) as photo:
            shown = brighten(photo)
        shown.resize((768, 768), Image.Resampling.LANCZOS).save(folder / "image.jpg", quality=80, optimize=True)
        shown.resize((160, 160), Image.Resampling.LANCZOS).save(folder / "thumb.jpg", quality=78, optimize=True)
        for name, values in (
            ("input", full[0][0][0].numpy()),
            ("prediction", prediction.byte().numpy()),
            ("confidence", (confidence * 255).round().byte().numpy()),
            ("label", terrain.byte().numpy()),
        ):
            Image.fromarray(values).save(folder / f"{name}.png", optimize=True)
        entry = {k: item[k] for k in ("id", "kind", "title", "note")}
        entry |= {
            "rover": rover(source, item["name"]),
            "source": item["name"],
            "split": "val" if item["set"] == "val" else "test",
            "horizon": estimate_horizon(prediction.numpy()),
            "scores": {"accuracy": round(score["accuracy"], 4), "miou": round(score["miou"], 4)},
        }
        entry |= {n: f"{item['id']}/{n}.png" for n in ("input", "prediction", "confidence", "label")}
        entry["image"] = f"{item['id']}/image.jpg"
        entry["thumb"] = f"{item['id']}/thumb.jpg"
        result.append(entry)
        print(entry["id"], entry["rover"], entry["scores"], flush=True)
    text = json.dumps({"size": 512, "items": result}, indent=1, ensure_ascii=False)
    (OUT / "gallery.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"{sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6:.1f} MB in total")


if __name__ == "__main__":
    main()
