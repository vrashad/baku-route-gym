"""Street-level trace, path queries, the courier demo and order times in partly open hours."""
import json

import numpy as np
import pytest

from baku_route_gym.city import build_grid_city
from baku_route_gym.demand import generate_orders, hhmm
from baku_route_gym.demo import DemoConfig, demo_payload, run_demo
from baku_route_gym.deviations import RandomDeviation
from baku_route_gym.oracle import TravelTimeOracle
from baku_route_gym.traffic import SyntheticTraffic
from baku_route_gym.types import CAR, MOPED
from baku_route_gym.viz import write_demo_html


@pytest.fixture(scope="module")
def city():
    return build_grid_city(size=25, spacing=150, n_hubs=2, seed=0)


def test_path_queries_agree_with_travel_time(city):
    o = TravelTimeOracle(city, SyntheticTraffic())
    u, v, t = 0, city.n_nodes - 1, 18 * 3600
    nodes, secs = o.path(u, v, t, CAR)
    assert nodes[0] == u and nodes[-1] == v and np.all(np.diff(secs) > 0)
    assert secs[-1] == pytest.approx(o.travel_time(u, v, t, CAR))
    np.testing.assert_allclose(o.path_seconds(nodes, t, CAR), secs, rtol=1e-9)
    assert o.path_metres(nodes) == pytest.approx(o.path_length(u, v, t, CAR))
    short = o.shortest_path(u, v)
    assert o.path_metres(short) <= o.path_metres(nodes) + 1e-6
    assert o.path_seconds(short, t, CAR)[-1] >= secs[-1] - 1e-6     # fastest is never slower


def test_orders_spread_over_partly_open_hours(city):
    rng = np.random.default_rng(0)
    cfg = {"on_demand": {"orders_per_day": 2000, "sla_min": 30, "hourly_profile": [1.0] * 24}}
    orders = generate_orders(city, cfg, "on_demand", hhmm("17:30"), hhmm("19:30"), rng)
    t = np.array([o.release for o in orders])
    assert t.min() >= hhmm("17:30") and t.max() <= hhmm("19:00")
    assert (t < hhmm("17:31")).mean() < 0.03                  # no burst at the start
    counts = np.histogram(t, bins=[hhmm("17:30"), hhmm("18:00"), hhmm("18:30"), hhmm("19:00")])[0]
    assert counts.min() > 0.8 * counts.max()


def test_demo_trace_and_page(city, tmp_path):
    cfg = DemoConfig(hub=1, radius_m=1500, start="17:30", end="18:30", mopeds=3, cars=1,
                     orders_per_hour=12, strategy="insertion", seed=2)
    env, res = run_demo(city, SyntheticTraffic(), cfg, RandomDeviation())
    hub = city.hubs[1].node
    d = np.hypot(city.node_x - city.node_x[hub], city.node_y - city.node_y[hub])
    assert res.orders and all(d[o.node] <= 1500 for o in res.orders)
    assert {c.profile for c in res.couriers} == {MOPED, CAR} and all(c.hub_id == 1 for c in res.couriers)
    legs = [e for e in env.trace if e["type"] == "leg"]
    assert legs and any(e["type"] == "dispatch" for e in env.trace)
    pairs = set(zip(city.edge_src.tolist(), city.edge_dst.tolist()))
    for e in legs:
        assert all((a, b) in pairs for a, b in zip(e["nodes"], e["nodes"][1:]))
        assert e["times"][0] == pytest.approx(e["t0"]) and np.all(np.diff(e["times"]) >= 0)
    p = demo_payload(env, res, cfg)
    assert len(p["legs"]) == len(legs) and p["meta"]["orders"] == len(res.orders)
    for l in p["legs"]:
        assert min(l["nodes"]) >= 0 and l["alt_s"] >= l["times"][-1] - 1e-6
    out = write_demo_html(p, tmp_path / "demo.html")
    html = out.read_text(encoding="utf-8")
    start = html.index("const P = ") + len("const P = ")
    assert json.loads(html[start:html.index(";\n", start)])["hub"]["n"] == p["hub"]["n"]
