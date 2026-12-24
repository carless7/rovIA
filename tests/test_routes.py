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


def named(trips: list[dict], photo: int) -> list[dict]:
    """Every trip with a photo of its own rover stop."""
    return [{"name": f"NLB_4{photo:08d}EDR_F{photo:03d}0000NCAM00200M1", **t} for t in trips]


def test_requests_do_not_depend_on_the_model():
    truth = scene()
    start, goals = route_requests(truth, seed=3)
    assert (start, goals) == route_requests(truth, seed=3)
    assert all(truth[r * 4, c * 4] == 0 for r, c in [start, *goals])


def test_a_perfect_mask_avoids_sand():
    truth = scene()
    routes = [r for seed in range(8) for r in named(route_check(shown(truth), SURE, truth, seed), seed)]
    result = summarise_routes(routes)
    assert result["clean_route"] == 1.0
    assert result["clean_straight"] < 1.0
    assert result["avoidable_solved"] == 1.0


def test_blocking_everything_is_not_safe():
    truth = scene()
    everything_is_rock = np.full((512, 512), 3, dtype=np.uint8)
    result = summarise_routes(named(route_check(everything_is_rock, SURE, truth, 0), 0))
    assert result["found"] == 0 and result["clean_route"] == 0.0


def test_a_blind_model_does_not_solve_risky_cases():
    truth = scene()
    blind = shown(np.where(truth == 2, 0, truth))
    routes = [r for seed in range(8) for r in named(route_check(blind, SURE, truth, seed), seed)]
    assert summarise_routes(routes)["avoidable_solved"] < 0.5


def test_a_rover_drawn_too_large_is_not_a_failure():
    """The trip starts at the edge of the rover. A network that draws it 40 px larger still gives a route."""
    truth = scene()
    truth[440:] = 255
    larger = shown(truth)
    larger[400:] = 4
    result = summarise_routes(named(route_check(larger, SURE, truth, 0), 0))
    assert result["found"] == result["requested"]


def test_the_stretch_up_to_the_first_free_cell_counts():
    """If sand fills what the network calls rover, the route has crossed it."""
    truth = scene()
    truth[400:424] = 2
    hidden = shown(truth)
    hidden[400:] = 4
    trips = [t for t in route_check(hidden, SURE, truth, 0) if t["route"]]
    assert trips and all(t["route"]["sand"] > 0 for t in trips)


def test_a_wall_of_sand_is_not_avoidable():
    truth = scene()
    truth[260:320] = 2
    result = summarise_routes(named(route_check(shown(truth), SURE, truth, 1), 1))
    assert result["risky"] > 0 and result["avoidable"] == 0 and result["avoidable_solved"] is None
