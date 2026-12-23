"""Route planning on top of a terrain mask.

The web app ports this file to TypeScript, and both versions are checked against the same fixtures in
tests/fixtures/planner. Change both together.

Geometry is approximate on purpose: we assume flat ground and a level camera. A pixel at row y below the horizon
yh is at depth Z = h * f / (y - yh) and lateral position X = (x - cx) * h / (y - yh), where h is the camera height
in metres and f the focal length in pixels. Good enough to give far pixels more weight than near ones; not good
enough to drive a rover.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

SOIL, BEDROCK, SAND, BIG_ROCK, OUT = 0, 1, 2, 3, 4
UNKNOWN = 255
CLASS_NAMES = ("soil", "bedrock", "sand", "big rock")

GRID = 128
MAX_RANGE_M = 30.0


@dataclass(frozen=True)
class Camera:
    """Camera model in units of the square mask it belongs to (rows and columns, not original pixels)."""

    size: int
    horizon: float
    height_m: float = 2.0
    fov_deg: float = 45.0

    @property
    def focal(self) -> float:
        return self.size / 2 / math.tan(math.radians(self.fov_deg) / 2)

    def ground(self, row: float, col: float) -> tuple[float, float]:
        """Lateral position and depth in metres. Rows at or above the horizon are clamped just below it."""
        below = max(row - self.horizon, 1.0)
        return (col - self.size / 2) * self.height_m / below, self.height_m * self.focal / below


@dataclass(frozen=True)
class PlannerConfig:
    """Costs are multipliers of distance: sand at 8 means one metre of sand is as bad as eight metres of soil."""

    soil: float = 1.0
    bedrock: float = 1.3
    sand: float = 8.0
    unknown: float = 4.0
    doubt: float = 4.0  # extra cost where the network is unsure: doubt * (1 - confidence)
    rock_fraction: float = 0.12  # a cell with more rock than this is blocked
    out_fraction: float = 0.5  # a cell mostly out of range is blocked
    clearance_m: float = 0.3  # margin kept around rocks


@dataclass
class Route:
    status: str  # "ok", "goal_blocked", "no_path" or "no_start"
    cells: list[tuple[int, int]] = field(default_factory=list)  # (row, col) in the grid, from start to goal
    cost: float = math.inf
    length_m: float = 0.0


def estimate_horizon(mask: np.ndarray, height_m: float = 2.0, fov_deg: float = 45.0) -> float:
    """Horizon row, from where the usable terrain starts (30 metres away) in the central half of the image."""
    size = mask.shape[0]
    focal = size / 2 / math.tan(math.radians(fov_deg) / 2)
    middle = mask[:, size // 4 : size - size // 4]
    valid = middle != OUT
    starts = np.where(valid.any(axis=0), valid.argmax(axis=0), -1)
    starts = np.sort(starts[starts >= 0])
    first = float(starts[(len(starts) - 1) // 2]) if len(starts) else size / 2
    # When terrain fills the frame the camera looks down and this gives a horizon just above the image.
    return first - height_m * focal / MAX_RANGE_M


def cost_grid(
    mask: np.ndarray, camera: Camera, config: PlannerConfig, confidence: np.ndarray | None = None
) -> np.ndarray:
    """GRID x GRID cost per metre. Blocked cells are infinite."""
    size = mask.shape[0]
    if mask.shape != (size, size) or size % GRID:
        raise ValueError(f"the mask must be square with a side multiple of {GRID}")
    step = size // GRID

    def cells(values: np.ndarray) -> np.ndarray:
        return values.reshape(GRID, step, GRID, step).mean(axis=(1, 3), dtype=np.float64)

    pixel = np.full(mask.shape, config.unknown, dtype=np.float64)
    pixel[mask == SOIL] = config.soil
    pixel[mask == BEDROCK] = config.bedrock
    pixel[mask == SAND] = config.sand
    if confidence is not None:
        pixel += config.doubt * (1.0 - confidence.astype(np.float64))
    cost = cells(pixel)

    rock = cells(mask == BIG_ROCK) > config.rock_fraction
    blocked = rock | (cells(mask == OUT) > config.out_fraction)
    for r, c in np.argwhere(rock):
        below = max((r + 0.5) * step - camera.horizon, 1.0)
        rx = min(config.clearance_m * below / camera.height_m / step, 6.0)
        ry = min(config.clearance_m * below * below / (camera.height_m * camera.focal) / step, 6.0)
        for dr in range(-int(ry), int(ry) + 1):
            for dc in range(-int(rx), int(rx) + 1):
                inside = (dr / max(ry, 1e-9)) ** 2 + (dc / max(rx, 1e-9)) ** 2 <= 1.0
                rr, cc = r + dr, c + dc
                if inside and 0 <= rr < GRID and 0 <= cc < GRID:
                    blocked[rr, cc] = True
    cost[blocked] = math.inf
    return cost


def nearest_free(cost: np.ndarray, row: int, col: int, radius: int) -> tuple[int, int] | None:
    """Closest free cell within a radius. Ties go to the lowest row, then the lowest column."""
    best, best_distance = None, radius * radius + 1
    for r in range(max(0, row - radius), min(GRID, row + radius + 1)):
        for c in range(max(0, col - radius), min(GRID, col + radius + 1)):
            distance = (r - row) ** 2 + (c - col) ** 2
            if distance < best_distance and math.isfinite(cost[r, c]):
                best, best_distance = (r, c), distance
    return best


def default_start(cost: np.ndarray) -> tuple[int, int] | None:
    """Where the rover is: the free cell closest to the bottom centre (the rover itself may fill the bottom)."""
    return nearest_free(cost, GRID - 1, GRID // 2, GRID)


def plan(cost: np.ndarray, camera: Camera, goal: tuple[int, int], start: tuple[int, int] | None = None) -> Route:
    """Cheapest route with A*, moving in eight directions and never cutting the corner of a blocked cell."""
    start = start or default_start(cost)
    if start is None:
        return Route("no_start")
    snapped = nearest_free(cost, goal[0], goal[1], 3)
    if snapped is None:
        return Route("goal_blocked")
    goal = snapped

    step = camera.size / GRID
    ground = [[camera.ground((r + 0.5) * step, (c + 0.5) * step) for c in range(GRID)] for r in range(GRID)]

    def distance(a: tuple[int, int], b: tuple[int, int]) -> float:
        (xa, za), (xb, zb) = ground[a[0]][a[1]], ground[b[0]][b[1]]
        return math.hypot(xa - xb, za - zb)

    cheapest = float(cost[np.isfinite(cost)].min())  # keeps the heuristic admissible
    best = {start: 0.0}
    previous: dict[tuple[int, int], tuple[int, int]] = {}
    queue = [(distance(start, goal) * cheapest, start)]
    closed: set[tuple[int, int]] = set()
    while queue:
        _, cell = heapq.heappop(queue)
        if cell in closed:
            continue
        if cell == goal:
            path = [cell]
            while path[-1] in previous:
                path.append(previous[path[-1]])
            path.reverse()
            length = sum(distance(a, b) for a, b in zip(path, path[1:], strict=False))
            return Route("ok", path, best[goal], length)
        closed.add(cell)
        r, c = cell
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if (dr == 0 and dc == 0) or not (0 <= rr < GRID and 0 <= cc < GRID):
                    continue
                if not math.isfinite(cost[rr, cc]) or (rr, cc) in closed:
                    continue
                if dr and dc and not (math.isfinite(cost[r, cc]) and math.isfinite(cost[rr, c])):
                    continue
                total = best[cell] + distance(cell, (rr, cc)) * float(cost[r, c] + cost[rr, cc]) / 2
                if total < best.get((rr, cc), math.inf):
                    best[(rr, cc)] = total
                    previous[(rr, cc)] = cell
                    heapq.heappush(queue, (total + distance((rr, cc), goal) * cheapest, (rr, cc)))
    return Route("no_path")


def straight_line(start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    """Baseline route: go straight to the goal in the image, whatever is in between."""
    steps = max(abs(goal[0] - start[0]), abs(goal[1] - start[1]), 1)
    return [
        (
            math.floor(start[0] + (goal[0] - start[0]) * i / steps + 0.5),
            math.floor(start[1] + (goal[1] - start[1]) * i / steps + 0.5),
        )
        for i in range(steps + 1)
    ]


def hazard_on_route(cells: list[tuple[int, int]], truth: np.ndarray) -> dict[str, float]:
    """What a route really crosses, according to the reference labels. Cells without labels are not counted."""
    step = truth.shape[0] // GRID
    seen = {name: 0 for name in CLASS_NAMES}
    labelled = 0
    for r, c in cells:
        patch = truth[r * step : (r + 1) * step, c * step : (c + 1) * step]
        values = patch[patch < len(CLASS_NAMES)]
        if values.size:
            labelled += 1
            for index in np.unique(values):
                seen[CLASS_NAMES[index]] += 1
    return {
        "labelled_cells": labelled,
        "cells": len(cells),
        **{name: seen[name] / labelled if labelled else 0.0 for name in CLASS_NAMES},
    }
