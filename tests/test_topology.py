"""DAG, ordering, closures, accumulation, cycle detection."""

import numpy as np
import pandas as pd
import pytest

from pyhydro import topology
from pyhydro.checks import Gate

#   4 -> 2 -> 1 <- 3 <- 5
UNITS = pd.DataFrame({"unit_id": [1, 2, 3, 4, 5], "down_id": [-1, 1, 1, 2, 3],
                      "full_area_km2": [15.0, 6.0, 7.0, 4.0, 5.0]})


def test_topological_order_upstream_first():
    src, tgt = topology.edges(UNITS)
    order = topology.topological_order(src, tgt, UNITS["unit_id"]).tolist()
    assert order.index(4) < order.index(2) < order.index(1)
    assert order.index(5) < order.index(3) < order.index(1)


def test_cycle_raises():
    with pytest.raises(AssertionError):
        topology.topological_order([1, 2], [2, 1], [1, 2])


def test_accumulate_and_closures():
    src, tgt = topology.edges(UNITS)
    area = np.array([1.0, 2.0, 2.0, 4.0, 5.0])
    assert topology.accumulate_upstream(area, src, tgt, UNITS["unit_id"]).tolist() == [14.0, 6.0, 7.0, 4.0, 5.0]
    up = topology.accumulate_upstream(area, src, tgt, UNITS["unit_id"], include_self=False)
    assert up.tolist() == [13.0, 4.0, 5.0, 0.0, 0.0]
    clos = topology.closures(src, tgt, UNITS["unit_id"])
    assert clos[2] == {2, 4} and clos[1] == {1, 2, 3, 4, 5}


def test_upstream_of_and_chains():
    src, tgt = topology.edges(UNITS)
    assert sorted(topology.upstream_of(3, src, tgt, UNITS["unit_id"])) == [3, 5]
    chains = topology.downstream_chains(dict(zip(UNITS["unit_id"], UNITS["down_id"])))
    assert chains[4] == [4, 2, 1]


def test_check_graph():
    g = Gate("t")
    topology.check_graph(UNITS, g, uparea_at_outlet=[15.0, 6.0, 7.0, 4.0, 5.001])
    assert not g.failures()
    g = Gate("t")
    topology.check_graph(UNITS, g, uparea_at_outlet=[30.0, 6.0, 7.0, 4.0, 5.0])
    assert [r["check"] for r in g.failures()] == ["graph_area_matches_d8_accumulation"]
