"""Score every trained model on validation with 95 % intervals, and compare each one with the chosen model.

Usage: python scripts/compare.py            # all runs with a checkpoint
       python scripts/compare.py e1 e2      # only runs whose name starts like this

Writes results/validation.json. Runs already scored are not repeated. The chosen model comes from
results/selection.json; without that file each run is compared with the best one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from rovia.evaluate import evaluate, load
from rovia.uncertainty import difference, summary

FULL = Path("logs/validation")
OUT, SELECTION = Path("results/validation.json"), Path("results/selection.json")


def main() -> None:
    FULL.mkdir(parents=True, exist_ok=True)
    prefixes = tuple(sys.argv[1:]) or ("",)
    done = []
    for report in sorted(Path("results/experiments").glob("*.json")):
        name = report.stem
        checkpoint = Path("logs/runs") / name / "best.ckpt"
        cached = FULL / f"{name}.json"
        if not cached.exists() and name.startswith(prefixes) and checkpoint.exists():
            cached.write_text(json.dumps(evaluate([load(checkpoint)], "val")), encoding="utf-8")
            print("scored", name, flush=True)
        if cached.exists():
            done.append((name, json.loads(report.read_text()), json.loads(cached.read_text())))

    def matrices(result: dict) -> np.ndarray:
        return np.array([p["matrix"] for p in result["per_photo"]]).reshape(-1, 4, 4)

    done.sort(key=lambda item: -item[2]["miou"])
    names = [p["name"] for p in done[0][2]["per_photo"]]
    reference = json.loads(SELECTION.read_text(encoding="utf-8"))["selected"] if SELECTION.exists() else done[0][0]
    chosen = matrices(next(result for name, _, result in done if name == reference))
    rows = []
    for name, report, result in done:
        rows.append(
            {
                "name": name,
                "model": report["config"]["model"],
                "size": report["config"]["size"],
                "loss": report["config"]["loss"],
                "parameters": report["parameters"],
                "minutes": report["minutes"],
                "accuracy": round(result["accuracy"], 4),
                "ece": round(result["reliability"]["ece"], 4),
                "shown_as_out": result["shown_as_out"],
                **summary(matrices(result), names),
                "minus_selected": difference(matrices(result), chosen, names),
            }
        )
    OUT.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{'run':32s} mIoU  95 % interval    3-class  rock   vs {reference}")
    for r in rows:
        d = r["minus_selected"]
        mark = "no clear difference" if not d["clear"] else "better" if d["difference"] > 0 else "worse"
        low, high = r["miou_95"]
        print(
            f"{r['name']:32s} {r['miou']:.3f} [{low:.3f}, {high:.3f}]  {r['miou_3']:.3f}   {r['big_rock']:.3f}  {mark}"
        )


if __name__ == "__main__":
    main()
