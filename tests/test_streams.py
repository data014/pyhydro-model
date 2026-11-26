"""Stream threshold, Strahler order at the Y-junction, vector reaches."""

import numpy as np
from conftest import CRS, JUNCTION, TRANSFORM

from pyhydro import streams
from pyhydro.conditioning import condition
from pyhydro.io import flwdir_from_d8


def _hydro(ydem):
    c = condition(ydem, TRANSFORM, -9999.0)
    return flwdir_from_d8(c.d8, TRANSFORM), c.uparea_km2


def test_threshold_and_strahler(ydem):
    flw, up = _hydro(ydem)
    mask = streams.stream_mask(up, 1.0)
    assert mask.sum() > 0 and (up[mask] >= 1.0).all()
    order = streams.strahler(flw, mask)
    r, c = JUNCTION
    below = order[r + 20, c - 2:c + 3].max()
    above = max(order[r - 30, :c].max(), order[r - 30, c:].max())
    assert below == above + 1  # two equal-order tributaries meet


def test_reaches_vectorised(ydem):
    flw, up = _hydro(ydem)
    mask = streams.stream_mask(up, 1.0)
    gdf = streams.reaches_gdf(flw, mask, up, CRS)
    assert len(gdf) >= 3 and (gdf["length_m"] > 0).all()
    assert gdf["strahler_order"].max() >= 2


def test_stream_length(ydem):
    flw, up = _hydro(ydem)
    mask = streams.stream_mask(up, 1.0)
    total = streams.stream_length_km(flw, np.ones(mask.shape, bool), mask)
    n = int(mask.sum())
    assert 0.03 * (n - 1) <= total <= 0.03 * np.sqrt(2) * n
