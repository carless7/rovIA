"""Train one model.

Usage: python -m rovia.train --name unet_scratch --model scratch --size 256 --epochs 12

Each run writes logs/runs/<name>/ (curves and best checkpoint, not committed) and results/experiments/<name>.json
(configuration and validation scores, committed, whether the result is good or bad).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.nn import functional as F

from .data import MarsData, augment, resize
from .metrics import confusion, scores
from .models import ENCODERS, TERRAIN, Segmenter

EVAL_SIZE = 512
LOSSES = ("ce", "weighted", "dice")
# Share of each terrain class among the labelled training pixels, measured by scripts/make_split.py.
FREQUENCY = (0.3764, 0.5023, 0.1120, 0.0093)


def soft_dice(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - Dice, averaged over the classes present in the batch. Pixels without a terrain label do not count."""
    known = target < TERRAIN
    probability = logits.softmax(dim=1) * known[:, None]
    truth = F.one_hot(torch.where(known, target, 0).long(), TERRAIN).movedim(-1, 1) * known[:, None]
    overlap = (probability * truth).sum(dim=(0, 2, 3))
    total = probability.sum(dim=(0, 2, 3)) + truth.sum(dim=(0, 2, 3))
    present = truth.sum(dim=(0, 2, 3)) > 0
    if not present.any():
        return logits.sum() * 0
    return (1 - (2 * overlap + 1) / (total + 1))[present].mean()


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor, kind: str = "ce") -> torch.Tensor:
    logits = logits.float()
    terrain = torch.where(target < TERRAIN, target, 255).long()
    weight = None
    if kind == "weighted":
        weight = logits.new_tensor([f**-0.5 for f in FREQUENCY])
        weight = weight / (weight * logits.new_tensor(FREQUENCY)).sum()
    if (terrain != 255).any():
        loss = F.cross_entropy(logits[:, :TERRAIN], terrain, weight=weight, ignore_index=255)
    else:
        loss = logits.sum() * 0
    if kind == "dice":
        loss = loss + soft_dice(logits[:, :TERRAIN], target)
    # Many photos show sky but have no range mask, so a pixel without a label may well be out of range: only
    # pixels known to be terrain, or known to be out of range, teach this channel.
    known = target != 255
    if known.any():
        out = F.binary_cross_entropy_with_logits(logits[:, TERRAIN][known], (target[known] == TERRAIN).float())
        loss = loss + 0.3 * out
    return loss


class LitSegmenter(L.LightningModule):
    def __init__(
        self,
        model: str = "scratch",
        size: int = 256,
        loss: str = "ce",
        lr: float = 1e-3,
        encoder_lr: float = 2e-4,
        weight_decay: float = 1e-2,
        freeze_encoder: bool = False,
        pretrained: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = Segmenter(model, pretrained)
        if freeze_encoder:
            for p in self.model.encoder_parameters():
                p.requires_grad = False
        self.register_buffer("matrix", torch.zeros(TERRAIN, TERRAIN, dtype=torch.long), persistent=False)
        self.register_buffer("out_matrix", torch.zeros(2, 2, dtype=torch.long), persistent=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images)

    def on_train_epoch_start(self) -> None:
        if self.hparams.freeze_encoder:
            self.model.net.encoder.eval()  # otherwise batch norm statistics would still drift

    def training_step(self, batch, _):
        # Moved at full resolution and shrunk afterwards, so that zooming in does not blur the training photos.
        images, targets = resize(*augment(*resize(*batch, EVAL_SIZE)), self.hparams.size)
        loss = segmentation_loss(self(images), targets, self.hparams.loss)
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=len(images))
        return loss

    def validation_step(self, batch, _):
        images, targets = batch
        small, small_targets = resize(images, targets, self.hparams.size)
        logits = self(small)
        loss = segmentation_loss(logits, small_targets, self.hparams.loss)
        self.log("val_loss", loss, batch_size=len(images))
        # Always scored at the same resolution, whatever the size the network works at.
        logits = F.interpolate(logits.float(), size=(EVAL_SIZE, EVAL_SIZE), mode="bilinear", align_corners=False)
        terrain = torch.where(targets < TERRAIN, targets, 255)
        self.matrix += confusion(logits[:, :TERRAIN].argmax(dim=1), terrain, TERRAIN)
        out = torch.where(targets == 255, 255, (targets == TERRAIN).byte())
        self.out_matrix += confusion((logits[:, TERRAIN] > 0).long(), out, 2)

    def on_validation_epoch_start(self) -> None:
        self.matrix.zero_()
        self.out_matrix.zero_()

    def on_validation_epoch_end(self) -> None:
        result = scores(self.matrix.cpu())
        values = {"val_miou": result["miou"], "val_accuracy": result["accuracy"], "val_f1": result["macro_f1"]}
        for name, iou in zip(("soil", "bedrock", "sand", "rock"), result["iou"], strict=True):
            values[f"val_iou_{name}"] = iou
        values["val_iou_out"] = scores(self.out_matrix.cpu())["iou"][1]
        self.log_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in values.items()})

    def configure_optimizers(self):
        h = self.hparams
        head = [p for p in self.model.decoder_parameters() if p.requires_grad]
        body = [p for p in self.model.encoder_parameters() if p.requires_grad]
        groups = [{"params": head, "lr": h.lr}]
        if body:
            groups.append({"params": body, "lr": h.encoder_lr if self.model.pretrained else h.lr})
        optimizer = torch.optim.AdamW(groups, weight_decay=h.weight_decay)
        total = int(self.trainer.estimated_stepping_batches)
        warmup = max(1, min(500, total // 20))

        def factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": schedule, "interval": "step"}}


class Deadline(Callback):
    """Stop before a given time: never start an epoch that would not finish."""

    def __init__(self, stop_at: datetime | None) -> None:
        self.stop_at, self.started, self.hit = stop_at, 0.0, False

    def on_train_epoch_start(self, trainer, module) -> None:
        self.started = time.time()

    def on_train_epoch_end(self, trainer, module) -> None:
        epoch = time.time() - self.started
        if self.stop_at and time.time() + epoch * 1.1 > self.stop_at.timestamp():
            self.hit = trainer.should_stop = True


class Report(Callback):
    """One short line per epoch, easy to follow in a log file."""

    def on_train_epoch_end(self, trainer, module) -> None:
        m = {k: float(v) for k, v in trainer.callback_metrics.items()}
        keys = ("val_miou", "val_accuracy", "val_iou_soil", "val_iou_bedrock", "val_iou_sand", "val_iou_rock")
        text = " ".join(f"{k.removeprefix('val_')}={m.get(k, float('nan')):.3f}" for k in keys)
        print(
            f"[{datetime.now():%H:%M:%S}] epoch {trainer.current_epoch + 1}/{trainer.max_epochs} "
            f"loss={m.get('train_loss', float('nan')):.3f}/{m.get('val_loss', float('nan')):.3f} {text} "
            f"out={m.get('val_iou_out', float('nan')):.3f}",
            flush=True,
        )


def run(args: argparse.Namespace) -> dict:
    L.seed_everything(args.seed, workers=True, verbose=False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    folder = Path("logs/runs") / args.name
    data = MarsData(args.size, args.batch, args.workers, args.fraction, args.extra_overlap, args.rock_boost)
    module = LitSegmenter(
        args.model,
        args.size,
        args.loss,
        args.lr,
        args.encoder_lr,
        args.weight_decay,
        args.freeze,
        not args.no_pretrained,
    )
    if args.init:
        module.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True)["state_dict"])
    best = ModelCheckpoint(folder, filename="best", monitor="val_miou", mode="max", enable_version_counter=False)
    stop_at = datetime.fromisoformat(args.stop_at) if args.stop_at else None
    deadline = Deadline(stop_at)
    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
        accumulate_grad_batches=args.accumulate,
        gradient_clip_val=1.0,
        logger=CSVLogger("logs/runs", name=args.name, version=""),
        callbacks=[best, deadline, Report(), EarlyStopping("val_miou", mode="max", patience=args.patience)],
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_train_batches=args.limit or 1.0,
        limit_val_batches=args.limit or 1.0,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.fit(module, datamodule=data)
    minutes = (time.time() - start) / 60
    module.load_state_dict(torch.load(best.best_model_path, map_location="cpu", weights_only=True)["state_dict"])
    final = {k: float(v) for k, v in trainer.validate(module, datamodule=data, verbose=False)[0].items()}
    result = {
        "name": args.name,
        "config": {k: v for k, v in vars(args).items() if k not in ("name", "workers", "stop_at", "limit")},
        "parameters": sum(p.numel() for p in module.model.parameters()),
        "trainable": sum(p.numel() for p in module.model.parameters() if p.requires_grad),
        "train_photos": len(data.train_rows),
        "val_photos": len(data.val_rows),
        "epochs_run": trainer.current_epoch,
        "stopped_by_deadline": deadline.hit,
        "minutes": round(minutes, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "validation": {k.removeprefix("val_"): round(v, 5) for k, v in final.items()},
    }
    if not args.limit:
        out = Path("results/experiments")
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{args.name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("RESULT", json.dumps(result), flush=True)
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--model", choices=ENCODERS, default="scratch")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=99, help="off by default: the schedule needs its last epochs")
    p.add_argument("--loss", choices=LOSSES, default="ce")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--encoder-lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--freeze", action="store_true", help="keep the pretrained encoder fixed")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--fraction", type=float, default=1.0, help="share of the training photos to use")
    p.add_argument("--rock-boost", type=float, default=0.0, help="extra sampling weight for photos with big rocks")
    p.add_argument("--extra-overlap", action="store_true", help="add the photos that overlap with the test (E9 only)")
    p.add_argument("--init", help="checkpoint to start from")
    p.add_argument("--workers", type=int, default=0, help="the arrays are fast enough to read without workers")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stop-at", help="do not start an epoch that would end after this time (ISO format)")
    p.add_argument("--limit", type=int, default=0, help="only this many batches, to test the code")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
