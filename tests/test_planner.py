import json
import math
from pathlib import Path

import numpy as np
import pytest

from martia.planner import (
    BIG_ROCK,
    GRID,
    OUT,
    SAND,
    SOIL,
    Camera,
    PlannerConfig,
    cost_grid,
    default_start,
    estimate_horizon,
    hazard_on_route,
    plan,
    straight_line,
)

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "planner").glob("*.json"))
CAMERA = Camera(size=256, horizon=20.0)


def expand(runs: list[int], size: int) -> np.ndarray:
    return np.repeat(runs[::2], runs[1::2]).astype(np.uint8).reshape(size, size)


def path_cost(cells, cost, camera) -> float:
    step = camera.size / GRID
    total = 0.0
    for (r, c), (rr, cc) in zip(cells, cells[1:], strict=False):
        xa, za = camera.ground((r + 0.5) * step, (c + 0.5) * step)
        xb, zb = camera.ground((rr + 0.5) * step, (cc + 0.5) * step)
        total += math.hypot(xa - xb, za - zb) * (cost[r, c] + cost[rr, cc]) / 2
    return total


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_fixtures(path):
    case = json.loads(path.read_text(encoding="utf-8"))
    mask = expand(case["mask_rle"], case["size"])
    confidence = case["confidence_rle"]
    confidence = None if confidence is None else expand(confidence, case["size"]) / 255.0
    expected = case["expected"]
    camera = Camera(case["size"], estimate_horizon(mask))
    assert camera.horizon == pytest.approx(expected["horizon"], abs=1e-9)
    cost = cost_grid(mask, camera, PlannerConfig(**case["config"]), confidence)
    assert int(np.isinf(cost).sum()) == expected["blocked_cells"]
    route = plan(cost, camera, tuple(case["goal"]))
    assert route.status == expected["status"]
    if route.status == "ok":
        assert route.cost == pytest.approx(expected["route_cost"], rel=1e-9)
        assert path_cost(route.cells, cost, camera) == pytest.approx(route.cost, rel=1e-9)
        assert all(math.isfinite(cost[cell]) for cell in route.cells)
        steps = [max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(route.cells, route.cells[1:], strict=False)]
        assert set(steps) == {1}


def test_there_are_fixtures():
    assert len(FIXTURES) >= 5


def test_route_goes_around_sand():
    mask = np.full((256, 256), SOIL, np.uint8)
    mask[120:160, 60:256] = SAND  # soil is free only on the left
    cost = cost_grid(mask, CAMERA, PlannerConfig())
    route = plan(cost, CAMERA, (45, 64))
    assert route.status == "ok"
    assert hazard_on_route(route.cells, mask)["sand"] == 0
    direct = straight_line(route.cells[0], route.cells[-1])
    assert hazard_on_route(direct, mask)["sand"] > 0


def test_clearance_blocks_more_ground():
    mask = np.full((256, 256), SOIL, np.uint8)
    mask[150:170, 120:140] = BIG_ROCK
    tight = np.isinf(cost_grid(mask, CAMERA, PlannerConfig(clearance_m=0.0))).sum()
    wide = np.isinf(cost_grid(mask, CAMERA, PlannerConfig(clearance_m=0.5))).sum()
    assert wide > tight > 0


def test_doubt_makes_ground_more_expensive():
    mask = np.full((256, 256), SOIL, np.uint8)
    sure = cost_grid(mask, CAMERA, PlannerConfig(), np.ones((256, 256)))
    unsure = cost_grid(mask, CAMERA, PlannerConfig(), np.full((256, 256), 0.5))
    assert (unsure > sure).all()


def test_messages_for_impossible_routes():
    mask = np.full((256, 256), SOIL, np.uint8)
    mask[:100] = OUT
    cost = cost_grid(mask, CAMERA, PlannerConfig())
    assert plan(cost, CAMERA, (10, 64)).status == "goal_blocked"
    mask[140:150] = BIG_ROCK
    cost = cost_grid(mask, CAMERA, PlannerConfig())
    assert plan(cost, CAMERA, (52, 64)).status == "no_path"
    assert plan(np.full((GRID, GRID), math.inf), CAMERA, (52, 64)).status == "no_start"


def test_start_skips_the_rover_body():
    mask = np.full((256, 256), SOIL, np.uint8)
    mask[200:, 64:192] = OUT
    row, col = default_start(cost_grid(mask, CAMERA, PlannerConfig()))
    assert mask[row * 2, col * 2] == SOIL
