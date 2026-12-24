"""Hyperparameter search with Optuna, on part of the training photos.

Usage: python scripts/search.py --model mobilenet_v3_large --trials 16 --stop-at 2026-12-24T06:00

Trials are compared on validation only. Unpromising ones are pruned after each epoch.
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import lightning as L
import optuna
import torch
from lightning.pytorch.callbacks import Callback

from rovia.data import MarsData
from rovia.train import LOSSES, LitSegmenter

warnings.filterwarnings("ignore")


class Prune(Callback):
    def __init__(self, trial: optuna.Trial) -> None:
        self.trial, self.best = trial, 0.0

    def on_validation_end(self, trainer: L.Trainer, module: L.LightningModule) -> None:
        value = float(trainer.callback_metrics["val_miou"])
        self.best = max(self.best, value)
        self.trial.report(value, trainer.current_epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--trials", type=int, default=16)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--fraction", type=float, default=0.35)
    p.add_argument("--stop-at", required=True)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    stop_at = datetime.fromisoformat(args.stop_at)

    def objective(trial: optuna.Trial) -> float:
        if datetime.now() > stop_at:
            trial.study.stop()
            raise optuna.TrialPruned
        L.seed_everything(0, verbose=False)
        module = LitSegmenter(
            args.model,
            loss=trial.suggest_categorical("loss", LOSSES),
            lr=trial.suggest_float("lr", 3e-4, 5e-3, log=True),
            encoder_lr=trial.suggest_float("encoder_lr", 3e-5, 2e-3, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
        )
        boost = trial.suggest_categorical("rock_boost", [0.0, 1.0, 3.0])
        prune = Prune(trial)
        trainer = L.Trainer(
            max_epochs=args.epochs,
            devices=1,
            precision="bf16-mixed",
            gradient_clip_val=1.0,
            logger=False,
            enable_checkpointing=False,
            callbacks=[prune],
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(module, datamodule=MarsData(256, 16, 0, args.fraction, rock_boost=boost))
        print(f"[{datetime.now():%H:%M}] trial {trial.number}: {prune.best:.4f} {trial.params}", flush=True)
        return prune.best

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=6),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=1),
    )
    # The configuration used so far goes first, so the search can only improve on it.
    study.enqueue_trial({"loss": "dice", "lr": 1e-3, "encoder_lr": 2e-4, "weight_decay": 1e-2, "rock_boost": 0.0})
    study.optimize(objective, n_trials=args.trials, catch=(torch.OutOfMemoryError,))
    result = {
        "model": args.model,
        "epochs": args.epochs,
        "fraction": args.fraction,
        "best": {"val_miou": study.best_value, **study.best_params},
        "trials": [
            {"number": t.number, "state": t.state.name, "value": t.value, "params": t.params} for t in study.trials
        ],
    }
    out = Path("results") / f"search_{args.model}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("BEST", json.dumps(result["best"]), flush=True)


if __name__ == "__main__":
    main()
