"""Open the expert sets, once, with the model that validation already chose.

Usage: python scripts/final_test.py

results/selection.json must exist first: {"selected": "<run>", "reason": "...", "others": ["<run>", ...]}. The other
runs are only scored to fill the comparison table; nothing is chosen here. The script refuses to run a second time.

Writes results/test.json. The full results, photo by photo, stay in logs/test/<run>/<set>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rovia.evaluate import evaluate, load
from rovia.uncertainty import difference

SELECTION, OUT, FULL = Path("results/selection.json"), Path("results/test.json"), Path("logs/test")
SETS = ("msl_min1", "msl_min2", "msl_min3", "mer_min1", "mer_min3")
COMPARED = ("msl_min1", "mer_min1")


def score(name: str, checkpoints: list[str], sets: tuple[str, ...], routes: bool) -> dict:
    folder = FULL / name
    folder.mkdir(parents=True, exist_ok=True)
    result = {}
    for data in sets:
        full = evaluate([load(c) for c in checkpoints], data, routes=routes)
        (folder / f"{data}.json").write_text(json.dumps(full) + "\n", encoding="utf-8")
        result[data] = {k: v for k, v in full.items() if k != "per_photo"}
        print(f"{name:32s} {data:9s} mIoU {full['miou']:.3f} {full['uncertainty']['miou_95']}", flush=True)
    return result


def matrices(name: str, data: str) -> tuple[np.ndarray, list[str]]:
    photos = json.loads((FULL / name / f"{data}.json").read_text(encoding="utf-8"))["per_photo"]
    return np.array([p["matrix"] for p in photos]).reshape(-1, 4, 4), [p["name"] for p in photos]


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the test was already opened")
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    chosen = selection["selected"]
    runs = {name: [f"logs/runs/{name}/best.ckpt"] for name in [chosen, *selection["others"]]}
    if missing := [c for checkpoints in runs.values() for c in checkpoints if not Path(c).exists()]:
        raise SystemExit(f"missing: {missing}")
    result = {"selected": chosen, "runs": {}}
    for name, checkpoints in runs.items():
        result["runs"][name] = score(name, checkpoints, SETS if name == chosen else COMPARED, name == chosen)
    for name in selection["others"]:
        for data in COMPARED:
            (a, names), (b, _) = matrices(name, data), matrices(chosen, data)
            result["runs"][name][data]["minus_selected"] = difference(a, b, names)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
