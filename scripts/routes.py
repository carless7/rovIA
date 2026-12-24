"""Score the routes of the chosen model on validation and on the expert sets.

Usage: python scripts/routes.py

The first version of this measure ran when the test was opened, and results/test.json keeps it. It had two faults, both
found and corrected on validation afterwards, without touching the model or the planner:

1. Trips start at the edge of the rover's body. If the network drew the body more than 3 cells larger, the trip
   counted as failed, although the web app simply starts at the closest free cell. Now the check does the same.
2. It did not say when no clean way exists. Now every trip is also planned on the labels themselves.

Writes results/routes.json. Every trip stays in logs/routes/<set>.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from rovia.evaluate import evaluate, load

SETS = ("val", "msl_min1", "msl_min2", "msl_min3", "mer_min1", "mer_min3")
OUT, FULL = Path("results/routes.json"), Path("logs/routes")


def main() -> None:
    chosen = json.loads(Path("results/selection.json").read_text(encoding="utf-8"))["selected"]
    model = load(f"logs/runs/{chosen}/best.ckpt")
    FULL.mkdir(parents=True, exist_ok=True)
    result = {"model": chosen, "sets": {}}
    for name in SETS:
        full = evaluate([model], name, routes=True)
        (FULL / f"{name}.json").write_text(json.dumps(full["trips"]) + "\n", encoding="utf-8", newline="\n")
        result["sets"][name] = full["routes"]
        print(name, json.dumps(full["routes"]), flush=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
