"""The committed split must not leak: no place may be on both sides."""

import pandas as pd
import pytest

from rovia.files import SPLITS, parse_msl


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return pd.read_csv(SPLITS, dtype={"site": str, "drive": str})


def test_sizes(table):
    assert table.split.value_counts().to_dict() == {"train": 13500, "val": 2070, "excluded": 494, "test": 322}
    assert table.name.is_unique


def test_columns_match_the_file_names(table):
    sample = table.sample(200, random_state=0)
    for row in sample.itertuples():
        parsed = parse_msl(row.name)
        assert (str(row.clock), row.site, row.drive) == tuple(str(v) for v in parsed)


def test_no_rover_stop_is_in_two_parts(table):
    used = table[table.split != "excluded"]
    assert (used.groupby(["site", "drive"]).split.nunique() == 1).all()


def test_validation_uses_whole_sites(table):
    train, val = (set(table[table.split == part].site) for part in ("train", "val"))
    assert not train & val


def test_training_stays_away_from_test_stops(table):
    """Same site and a drive counter within 10 means that the rover had hardly moved."""
    test = table[table.split == "test"]
    for site, group in table[table.split.isin(["train", "val"])].groupby("site"):
        stops = test[test.site == site].drive
        numbers = [int(d) for d in stops if d.isdigit()]
        for drive in group.drive.unique():
            if drive.isdigit():
                assert all(abs(int(drive) - n) > 10 for n in numbers), (site, drive)
