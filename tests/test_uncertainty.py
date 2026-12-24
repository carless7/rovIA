import numpy as np
import pytest

from rovia.uncertainty import difference, stop_of, summary

NAMES = [f"NLB_{400000000 + i}EDR_F{i // 4:03d}0010NCAM00348M1" for i in range(40)]


def matrices(accuracy: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((40, 4, 4))
    for m in out:
        for k in range(4):
            right = int(1000 * np.clip(accuracy + rng.normal(0, 0.05), 0, 1))
            m[k, k], m[k, (k + 1) % 4] = right, 1000 - right
    return out


def test_stops():
    assert stop_of("NLA_409036068EDR_F0051606NCAM00348M1") == "msl-005-1606"
    assert stop_of("1n129697839eff0338p1931l0m1") == "mer1-0338"
    with pytest.raises(ValueError):
        stop_of("cat.jpg")


def test_interval_contains_the_estimate():
    result = summary(matrices(0.8, 0), NAMES)
    low, high = result["miou_95"]
    assert result["stops"] == 10
    assert low < result["miou"] < high
    assert high - low < 0.2


def test_difference_between_models():
    good, bad = matrices(0.9, 1), matrices(0.6, 2)
    assert difference(good, bad, NAMES)["clear"]
    assert not difference(good, good, NAMES)["clear"]
    assert difference(good, good, NAMES)["difference"] == 0


def test_absent_class_is_left_out():
    m = matrices(0.8, 3)
    m[:, 3], m[:, :, 3] = 0, 0
    result = summary(m, NAMES)
    assert result["big_rock"] is None and result["miou"] == result["miou_3"]
