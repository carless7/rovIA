"""Write the cases that keep the Python and TypeScript planners in agreement."""

import json
import math
from pathlib import Path

import numpy as np

from martia.planner import Camera, PlannerConfig, cost_grid, default_start, estimate_horizon, plan
from martia.synthetic import terrain

OUT = Path(__file__).parent.parent / "tests" / "fixtures" / "planner"


def run_lengths(values: np.ndarray) -> list[int]:
    """Row-major [value, count, value, count, ...]."""
    flat = values.ravel()
    edges = np.flatnonzero(np.diff(flat)) + 1
    starts = np.concatenate([[0], edges])
    counts = np.diff(np.concatenate([starts, [flat.size]]))
    return np.stack([flat[starts], counts], axis=1).ravel().tolist()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [
        (0, 25, (45, 64), PlannerConfig(), False),
        (1, 18, (50, 20), PlannerConfig(), True),
        (2, 40, (60, 110), PlannerConfig(sand=1.0, clearance_m=0.0), False),
        (5, 22, (60, 90), PlannerConfig(sand=20.0, clearance_m=0.6), True),
        (4, 25, (2, 64), PlannerConfig(), False),
    ]
    for seed, rocks, goal, config, doubt in cases:
        _, mask = terrain(seed, size=256, rocks=rocks)
        if seed == 4:
            mask[120:124] = 3  # a wall of rock across the whole image
            goal = (45, 64)
        # Confidence is stored as bytes, exactly as the web app receives it.
        ramp = np.tile(np.linspace(90, 255, 8).round().astype(np.uint8).repeat(32), (256, 1))
        confidence = ramp if doubt else None
        camera = Camera(size=256, horizon=estimate_horizon(mask))
        cost = cost_grid(mask, camera, config, None if confidence is None else confidence / 255.0)
        route = plan(cost, camera, goal)
        case = {
            "size": 256,
            "mask_rle": run_lengths(mask),
            "confidence_rle": None if confidence is None else run_lengths(confidence),
            "config": config.__dict__,
            "goal": goal,
            "expected": {
                "horizon": camera.horizon,
                "start": default_start(cost),
                "blocked_cells": int(np.isinf(cost).sum()),
                "cost_sum": float(cost[np.isfinite(cost)].sum()),
                "status": route.status,
                "route_cost": None if math.isinf(route.cost) else route.cost,
                "route_length_m": route.length_m,
                "route_cells": route.cells,
            },
        }
        (OUT / f"case_{seed}.json").write_text(json.dumps(case) + "\n", encoding="utf-8", newline="\n")
        print(seed, route.status, round(route.cost, 3), round(route.length_m, 2), len(route.cells), camera.horizon)


if __name__ == "__main__":
    main()
