"""Three checks before a long training: first loss, memorising one batch, and a learning rate sweep.

Usage: python scripts/sanity.py --model mobilenet_v3_large --loss dice

1. With an untrained last layer the loss must be close to that of guessing at random.
2. A network that cannot memorise 8 photos has a bug in the data, the loss or the gradients.
3. Raising the learning rate a little at each step shows from where it learns and from where it breaks.

Writes results/sanity.json.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import lightning as L
import numpy as np
import torch

from rovia.data import MarsData, augment, resize
from rovia.metrics import confusion, scores
from rovia.models import TERRAIN
from rovia.train import EVAL_SIZE, LitSegmenter, segmentation_loss

SIZE, OUT = 256, Path("results/sanity.json")


def build(args: argparse.Namespace, where: torch.device) -> LitSegmenter:
    L.seed_everything(0, verbose=False)
    return LitSegmenter(args.model, SIZE, args.loss).to(where)


def optimiser(module: LitSegmenter, lr: float) -> torch.optim.Optimizer:
    """The encoder starts from ImageNet, so it moves five times slower, as in the real trainings."""
    h = module.hparams
    return torch.optim.AdamW(
        [
            {"params": list(module.model.decoder_parameters()), "lr": lr},
            {"params": list(module.model.encoder_parameters()), "lr": lr * h.encoder_lr / h.lr},
        ],
        weight_decay=0.0,
    )


def step(module: LitSegmenter, optimizer: torch.optim.Optimizer, images: torch.Tensor, targets: torch.Tensor) -> float:
    with torch.autocast(images.device.type, torch.bfloat16, enabled=images.device.type == "cuda"):
        logits = module(images)
    loss = segmentation_loss(logits, targets, module.hparams.loss)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
    optimizer.step()
    return float(loss)


def first_loss(args: argparse.Namespace, batch: tuple, where: torch.device) -> dict:
    """Random guessing costs ln 4 for the terrain and 0.3 ln 2 for the range channel (Dice has no simple formula)."""
    module = build(args, where)
    images, targets = resize(*(t.to(where) for t in batch), SIZE)
    with torch.no_grad():
        return {
            "expected": round(math.log(TERRAIN) + 0.3 * math.log(2), 3),
            "measured": round(float(segmentation_loss(module(images), targets, "ce")), 3),
        }


def memorise(args: argparse.Namespace, batch: tuple, where: torch.device, steps: int = 300) -> dict:
    module = build(args, where)
    optimizer = optimiser(module, 1e-3)
    images, targets = resize(*(t[:8].to(where) for t in batch), SIZE)
    losses = [step(module, optimizer, images, targets) for _ in range(steps)]
    with torch.no_grad():
        guess = module(images)[:, :TERRAIN].argmax(dim=1)
    result = scores(confusion(guess, torch.where(targets < TERRAIN, targets, 255), TERRAIN).cpu())
    return {
        "photos": len(images),
        "steps": steps,
        "loss": [round(v, 4) for v in losses[:: steps // 30]] + [round(losses[-1], 4)],
        "accuracy": round(result["accuracy"], 4),
        "miou": round(result["miou"], 4),
    }


def sweep(args: argparse.Namespace, loader, where: torch.device, steps: int = 200) -> dict:
    """The loss is smoothed, because each batch has other photos."""
    module = build(args, where)
    rates = np.geomspace(1e-6, 1.0, steps)
    optimizer = optimiser(module, rates[0])
    ratio = module.hparams.encoder_lr / module.hparams.lr
    average, points = 0.0, []
    for i, (rate, batch) in enumerate(zip(rates, loader, strict=False)):
        for group, scale in zip(optimizer.param_groups, (1.0, ratio), strict=True):
            group["lr"] = rate * scale
        images, targets = (t.to(where) for t in batch)
        images, targets = resize(*augment(*resize(images, targets, EVAL_SIZE)), SIZE)
        loss = step(module, optimizer, images, targets)
        average = 0.9 * average + 0.1 * loss
        smooth = average / (1 - 0.9 ** (i + 1))
        points.append((float(rate), smooth))
        if not math.isfinite(loss) or smooth > 3 * min(p[1] for p in points):
            break
    best = min(points, key=lambda p: p[1])
    return {
        "lowest_loss_at": float(f"{best[0]:.2g}"),
        "used": 1e-3,
        "points": [[float(f"{r:.3g}"), round(v, 4)] for r, v in points[::2]],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="mobilenet_v3_large")
    p.add_argument("--loss", default="dice")
    args = p.parse_args()
    where = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L.seed_everything(0, verbose=False)
    data = MarsData(SIZE, 16, workers=0)
    data.setup()
    loader = data.train_dataloader()
    batch = next(iter(loader))
    result = {"model": args.model, "loss": args.loss}
    for name, check in (("first_loss", first_loss), ("memorise", memorise)):
        result[name] = check(args, batch, where)
        print(name, {k: v for k, v in result[name].items() if k != "loss"}, flush=True)
    result["sweep"] = sweep(args, loader, where)
    print("sweep", {k: v for k, v in result["sweep"].items() if k != "points"}, flush=True)
    OUT.write_text(json.dumps(result) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
