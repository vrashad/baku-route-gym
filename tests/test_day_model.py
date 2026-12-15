"""Saved day model: round trip, generated days; hubs and zones of a graph file from the config."""
import numpy as np
import pytest

from baku_route_gym.city import build_grid_city
from baku_route_gym.config import load_city
from baku_route_gym.day_model import DayModel
from baku_route_gym.deviations import ActualTraffic, FittedDeviation, make_deviation
from baku_route_gym.traffic import SyntheticTraffic

TICKS = [f"{h:02d}:{m:02d}" for h in range(7, 24) for m in (0, 30)][:33]


@pytest.fixture(scope="module")
def city():
    return build_grid_city(size=13, spacing=200.0, arterial_every=4)


@pytest.fixture(scope="module")
def model(city):
    mx, _ = city.edge_midpoints()
    west = mx < mx.mean()
    hour = np.log([1.10 if 17 <= int(t[:2]) < 20 else 1.03 for t in TICKS])
    street = np.tile(np.where(west, np.log(1.25), np.log(1.05)), (len(TICKS), 1))
    return DayModel(TICKS, {"weekday": hour, "saturday": hour + np.log(1.05)},
                    {"weekday": street, "saturday": street}, city_sd=0.015, city_phi=0.9,
                    slow_cell_m=2000.0, slow_sd=0.03, slow_phi=0.7, fast_cell_m=500.0, fast_sd=0.1, fast_phi=0.2)


def test_roundtrip_and_fixed_part(city, model, tmp_path):
    m = DayModel.load(model.save(tmp_path / "days.npz"))
    assert m.ticks == TICKS and m.fast_sd == 0.1
    np.testing.assert_allclose(m.hour["saturday"], model.hour["saturday"], atol=1e-6)
    d = FittedDeviation(m, "weekday", random=False)
    d.reset(city, 0, 900)
    mx, _ = city.edge_midpoints()
    west = mx < mx.mean()
    f = d.factors(city, int(18.25 * 4))
    np.testing.assert_allclose(1 / f[west], 1.10 * 1.25, rtol=2e-3)
    np.testing.assert_allclose(1 / f[~west], 1.10 * 1.05, rtol=2e-3)
    with pytest.raises(ValueError, match="sunday"):
        FittedDeviation(m, "sunday")


def test_generated_days(city, model, tmp_path):
    dev = make_deviation("fitted", model=model.save(tmp_path / "days.npz"), day_type="weekday")
    b = int(18.25 * 4)
    dev.reset(city, 1, 900); a1 = dev.factors(city, b)
    dev.reset(city, 1, 900); a2 = dev.factors(city, b)
    dev.reset(city, 2, 900); a3 = dev.factors(city, b)
    np.testing.assert_array_equal(a1, a2)
    assert not np.allclose(a1, a3)
    assert np.isfinite(dev.factors(city, 2)).all() and np.isfinite(dev.factors(city, 110)).all()   # night, drain
    m = ActualTraffic(SyntheticTraffic(), dev).multipliers(city, b)
    assert ((m >= 0.05) & (m <= 1.0)).all()
    # the random part leaves the mean travel time unchanged
    fixed = FittedDeviation(model, "weekday", random=False)
    fixed.reset(city, 0, 900)
    mean = []
    for s in range(200):
        dev.reset(city, s, 900)
        mean.append((1 / dev.factors(city, b)).mean())
    assert np.mean(mean) == pytest.approx((1 / fixed.factors(city, b)).mean(), rel=0.01)
    with pytest.raises(ValueError, match="different graph"):
        dev.reset(build_grid_city(size=10), 0, 900)


def test_hubs_and_zones_from_config(tmp_path):
    g = build_grid_city(size=13, spacing=200.0)
    g.node_lat = 40.4 + g.node_y / 111_000
    g.node_lon = 49.8 + g.node_x / 84_500
    g.save(tmp_path / "g.npz")
    cfg = {"_dir": tmp_path, "city": {
        "type": "graph", "file": "g.npz",
        "hubs": [{"name": "a", "lat": float(g.node_lat[30]), "lon": float(g.node_lon[30])}],
        "zones": [{"name": "center", "lat": float(g.node_lat[84]), "lon": float(g.node_lon[84]), "radius_m": 500}]}}
    c = load_city(cfg)
    assert [(h.name, h.node) for h in c.hubs] == [("a", 30)] and list(c.zones) == ["center"]
    assert np.hypot(c.zones["center"].x - g.node_x[84], c.zones["center"].y - g.node_y[84]) < 1
    assert c.edges_in_zone("center").any()
