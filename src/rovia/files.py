"""File names and locations. Kept free of heavy imports so that worker processes start quickly."""

from __future__ import annotations

import re
from pathlib import Path

CACHE = Path("data/cache")
SPLITS = Path("splits/msl_ncam.csv")
MSL_NAME = re.compile(r"N[LR][AB]_(\d{9})EDR_[A-Z](\d{3})(\d{4})")


def parse_msl(name: str) -> tuple[int, str, str]:
    """Spacecraft clock, site and drive. Site and drive together are one stop of the rover."""
    match = MSL_NAME.match(name)
    if not match:
        raise ValueError(f"unexpected file name: {name}")
    return int(match[1]), match[2], match[3]
