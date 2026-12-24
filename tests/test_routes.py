import numpy as np

from rovia.evaluate import route_check, route_requests, summarise_routes

SURE = np.ones((512, 512))


def scene() -> np.ndarray:
    """Soil with a band of sand that leaves a way through on the left."""
    truth = np.zeros((512, 512), dtype=np.uint8)
    truth[:120] = 255
    truth[260:320, 120:] = 2
    return truth


def shown(truth: np.ndarray) -> np.ndarray:
    return np.where(truth == 255, 4, truth).astype(np.uint8)


def test_requests_do_not_depend_on_the_model():
    truth = scene()
    start, goals = route_requests(truth, seed=3)
    assert (start, goals) == route_requests(truth, seed=3)
    assert all(truth[r * 4, c * 4] == 0 for r, c in [start, *goals])


def test_a_perfect_mask_avoids_sand():
    truth = scene()
    routes = [r for seed in range(8) for r in route_check(shown(truth), SURE, truth, seed)]
    result = summarise_routes(routes)
    assert result["clean_route"] == 1.0
    assert result["clean_straight"] < 1.0
    assert result["risky_solved"] == 1.0


def test_blocking_everything_is_not_safe():
    truth = scene()
    everything_is_rock = np.full((512, 512), 3, dtype=np.uint8)
    result = summarise_routes(route_check(everything_is_rock, SURE, truth, 0))
    assert result["found"] == 0 and result["clean_route"] == 0.0


def test_a_blind_model_does_not_solve_risky_cases():
    truth = scene()
    blind = shown(np.where(truth == 2, 0, truth))
    routes = [r for seed in range(8) for r in route_check(blind, SURE, truth, seed)]
    assert summarise_routes(routes)["risky_solved"] < 0.5
