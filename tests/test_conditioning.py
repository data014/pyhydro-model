"""Synthetic DEMs: no pits remain; accumulation at the outlet = the whole grid."""

import numpy as np
from conftest import CELL, TRANSFORM, tilted_plane_with_pit, y_junction_dem

from pyhydro.conditioning import condition, n_pits_inside
from pyhydro.io import flwdir_from_d8


def test_fill_removes_the_pit():
    dem = tilted_plane_with_pit()
    c = condition(dem, TRANSFORM, -9999.0)
    flw = flwdir_from_d8(c.d8, TRANSFORM)
    assert n_pits_inside(flw, dem != -9999.0) == 0
    assert c.dem[15, 15] >= dem[15, 15] + 19.0  # the pit was filled to its spill level
    assert (c.dem >= dem - 1e-6).all()  # filling never lowers a cell


def test_accumulation_at_outlet_is_the_basin():
    dem = y_junction_dem()
    c = condition(dem, TRANSFORM, -9999.0)
    total = dem.size * CELL * CELL / 1e6
    assert abs(c.uparea_km2.max() - total) / total < 1e-4
    r, col = np.unravel_index(np.argmax(c.uparea_km2), dem.shape)
    assert r == dem.shape[0] - 1 and abs(col - 100) <= 1  # the outlet is on the south edge


def test_nodata_stays_nodata():
    dem = y_junction_dem(60)
    dem[:5, :5] = -9999.0
    c = condition(dem, TRANSFORM, -9999.0)
    assert (c.dem[:5, :5] == -9999.0).all() and (c.slope_deg[:5, :5] == -9999.0).all()


def test_burn_lowers_only_the_burnt_cells():
    dem = y_junction_dem(60)
    burn = np.zeros(dem.shape, bool)
    burn[:, 30] = True
    plain = condition(dem, TRANSFORM, -9999.0)
    burnt = condition(dem, TRANSFORM, -9999.0, burn=burn, burn_depth_m=10.0)
    assert (burnt.dem[burn] < plain.dem[burn]).all()
