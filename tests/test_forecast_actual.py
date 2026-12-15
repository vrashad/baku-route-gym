"""Forecast (what the planner sees) vs actual (what couriers drive) and day-type selection."""
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from baku_route_gym.city import build_grid_city
from baku_route_gym.cli import forecast_snapshot
from baku_route_gym.days import day_type
from baku_route_gym.demand import hhmm
from baku_route_gym.deviations import ActualTraffic, DayDeviation, RandomDeviation, make_deviation
from baku_route_gym.env import DeliveryEnv, SimConfig
from baku_route_gym.metrics import summarize
from baku_route_gym.scenarios import SCENARIOS
from baku_route_gym.strategies import make_strategy
from baku_route_gym.traffic import SyntheticTraffic

DEMAND = {"on_demand": {"orders_per_day": 60, "sla_min": 30}}
FLEET = [{"hub": h, "vehicle": "moped", "count": 3, "shift": ["09:00", "13:30"]} for h in range(3)]
SIM = SimConfig(day_start=hhmm("09:00"), day_end=hhmm("12:30"), drain=2 * 3600)


@pytest.fixture(scope="module")
def city():
    return build_grid_city(size=30, spacing=150, n_hubs=3, seed=0)


class Slower(DayDeviation):
    """Everything 20% slower than forecast."""
    def reset(self, city, seed, bucket_seconds):
        self.seeds = getattr(self, "seeds", []) + [seed]

    def factors(self, city, bucket):
        return np.full(city.n_edges, 0.8)


def test_random_deviation_is_reproducible_and_centred(city):
    d = RandomDeviation()
    d.reset(city, 1, 900); a = d.factors(city, 40)
    d.reset(city, 1, 900); b = d.factors(city, 40)
    d.reset(city, 2, 900); c = d.factors(city, 40)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
    days = []
    for s in range(40):
        d = RandomDeviation(incidents_per_hour=0)
        d.reset(city, s, 900)
        days.append(np.median(d.factors(city, 40)))
    assert 0.97 < np.median(days) < 1.03 and np.std(np.log(days)) > 0.008


def test_area_part_is_smooth_in_space_and_time(city):
    d = RandomDeviation(day_sigma=0, street_sigma=0, incidents_per_hour=0, area_sigma=0.2, cell_m=1500)
    d.reset(city, 0, 900)
    f = np.log(d.factors(city, 40))
    mx, my = city.edge_midpoints()
    near = np.hypot(mx - mx[0], my - my[0]) < 200
    far = np.hypot(mx - mx[0], my - my[0]) > 3000
    assert np.abs(f[near] - f[0]).mean() < 0.5 * np.abs(f[far] - f[0]).mean()
    step = np.abs(np.log(d.factors(city, 41)) - f).mean()
    jump = np.abs(np.log(d.factors(city, 70)) - f).mean()
    assert step < jump


def test_incident_slows_its_area_only_while_active(city):
    d = RandomDeviation(day_sigma=0, area_sigma=0, street_sigma=0, incidents_per_hour=0.5)
    d.reset(city, 3, 900)
    assert d.incidents
    inc = d.incidents[0]
    mx, my = city.edge_midpoints()
    centre = np.argmin(np.hypot(mx - inc.x, my - inc.y))
    during = d.factors(city, int((inc.start + inc.end) / 2 // 900))
    assert during[centre] <= inc.factor + 1e-9               # the centre is an edge midpoint
    quiet = [b for b in range(d.n_buckets)
             if all(not (i.start < (b + 1) * 900 and i.end > b * 900) for i in d.incidents)]
    assert quiet and np.allclose(d.factors(city, quiet[0]), 1.0)


def test_actual_traffic_multiplies_and_clips(city):
    fc = SyntheticTraffic()
    m = ActualTraffic(fc, Slower()).multipliers(city, 4)
    np.testing.assert_allclose(m, np.clip(fc.multipliers(city, 4) * 0.8, 0.05, 1.0))
    assert make_deviation("none") is None and isinstance(make_deviation("random"), RandomDeviation)
    with pytest.raises(ValueError):
        make_deviation("bogus")


def test_planner_sees_forecast_couriers_drive_actual(city):
    dev = Slower()
    env = DeliveryEnv(city, DEMAND, FLEET, mode="on_demand", sim_cfg=SIM, deviation=dev)
    assert env.actual_oracle is not env.oracle
    obs = env.reset(5)
    assert obs.oracle is env.oracle and dev.seeds == [5]
    res = env.run(make_strategy("fifo"), seed=5)
    s = summarize(res)
    assert res.trips and s["trip_actual_vs_plan"] > 1.05      # slower than the plan said
    assert s["deviation"] == "Slower"
    base = DeliveryEnv(city, DEMAND, FLEET, mode="on_demand", sim_cfg=SIM)
    assert base.actual_oracle is base.oracle
    sb = summarize(base.run(make_strategy("fifo"), seed=5))
    assert sb["trip_actual_vs_plan"] == pytest.approx(1.0, abs=0.05)
    assert sb["deviation"] == "none"


def test_scenarios_on_top_of_real_traffic(city):
    base = SyntheticTraffic()
    m = base.multipliers(city, 40)
    assert SCENARIOS["normal"].on_top_of(base) is base and SCENARIOS["evening_peak"].on_top_of(base) is base
    np.testing.assert_allclose(SCENARIOS["storm"].on_top_of(base).multipliers(city, 40), m * 0.8)
    f1 = SCENARIOS["f1_closure"].on_top_of(base).multipliers(city, 40)
    zone = city.edges_in_zone("center")
    assert zone.any() and (f1[zone] <= 0.12).all()
    np.testing.assert_array_equal(f1[~zone], m[~zone])


def test_random_days_repeat_with_the_seed(city):
    env = DeliveryEnv(city, DEMAND, FLEET, mode="on_demand", sim_cfg=SIM, deviation=RandomDeviation())
    a = summarize(env.run(make_strategy("fifo"), seed=7))
    b = summarize(env.run(make_strategy("fifo"), seed=8))
    c = summarize(env.run(make_strategy("fifo"), seed=7))
    keys = ["on_time_rate", "fleet_km", "trip_actual_vs_plan"]
    assert [a[k] for k in keys] == [c[k] for k in keys]
    assert a["trip_actual_vs_plan"] != b["trip_actual_vs_plan"]


def test_day_type_by_date():
    assert day_type("2026-12-09") == "weekday"
    assert day_type(date(2026, 12, 12)) == "saturday"
    assert day_type("2026-12-13") == "sunday"
    assert day_type("2027-01-01") == "sunday"                       # New Year, a Friday
    assert day_type("2027-02-03", holidays=[date(2027, 2, 3)]) == "sunday"


def test_forecast_snapshot_from_config(tmp_path):
    (tmp_path / "t_saturday.npz").write_bytes(b"")
    cfg = {"_dir": tmp_path, "traffic": {"snapshots": "t_{day_type}.npz"}}
    args = lambda **kw: SimpleNamespace(**{"traffic_snapshot": None, "date": None, "day_type": None, **kw})  # noqa: E731
    assert forecast_snapshot({"_dir": tmp_path}, args()) == (None, {})          # no traffic files: synthetic
    with pytest.raises(SystemExit, match="t_weekday.npz"):                     # files configured: never synthetic
        forecast_snapshot(cfg, args())
    path, meta = forecast_snapshot(cfg, args(date="2026-12-12"))
    assert path.endswith("t_saturday.npz") and meta == {"date": "2026-12-12", "day_type": "saturday"}
    assert forecast_snapshot(cfg, args(day_type="saturday"))[1] == {"day_type": "saturday"}
    with pytest.raises(SystemExit, match="no traffic file"):
        forecast_snapshot(cfg, args(date="2026-12-09"))
    with pytest.raises(SystemExit, match="either"):
        forecast_snapshot(cfg, args(date="2026-12-12", traffic_snapshot="x.npz"))
    with pytest.raises(SystemExit, match="traffic.snapshots"):
        forecast_snapshot({"_dir": tmp_path}, args(day_type="weekday"))
