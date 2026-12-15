import json

import numpy as np
import pytest

from baku_route_gym.city import build_grid_city
from baku_route_gym.demand import generate_orders, hhmm
from baku_route_gym.env import DeliveryEnv, SimConfig
from baku_route_gym.metrics import summarize
from baku_route_gym.oracle import TravelTimeOracle
from baku_route_gym.scenarios import SCENARIOS, build_fleet
from baku_route_gym.solvers import SOLVERS, VRPTWInstance, evaluate
from baku_route_gym.strategies import make_strategy
from baku_route_gym.traffic import SnapshotTraffic, SyntheticTraffic
from baku_route_gym.types import CAR, MOPED, Dispatch, Mode, OrderStatus

DEMAND = {
    "on_demand": {"orders_per_day": 60, "sla_min": 30},
    "slot": {"orders_per_day": 40, "slots": [["10:00", "11:00"], ["11:00", "12:00"]], "cutoff_lead_min": 60},
}
FLEET = [{"hub": h, "vehicle": "moped", "count": 3, "shift": ["09:00", "13:30"]} for h in range(3)]
SIM = SimConfig(day_start=hhmm("09:00"), day_end=hhmm("12:30"), drain=2 * 3600)


@pytest.fixture(scope="module")
def city():
    return build_grid_city(size=20, spacing=150, n_hubs=3, seed=0)


def test_oracle_free_flow_and_peak(city):
    o = TravelTimeOracle(city, SyntheticTraffic())
    night = 3 * 3600
    # node 0 -> 1 is one 150 m block on the arterial row 0 (primary, 60 km/h)
    assert o.travel_time(0, 1, night, CAR) == pytest.approx(150 / (60 / 3.6))
    assert o.travel_time(0, 1, night, MOPED) == pytest.approx(150 / (45 / 3.6))
    assert o.path_length(0, 1, night, CAR) == pytest.approx(150)
    far = city.n_nodes - 1
    assert o.travel_time(0, far, hhmm("18:00"), CAR) > o.travel_time(0, far, night, CAR) * 1.3
    # mopeds suffer less from congestion
    peak_ratio_car = o.travel_time(0, far, hhmm("18:00"), CAR) / o.travel_time(0, far, night, CAR)
    peak_ratio_moped = o.travel_time(0, far, hhmm("18:00"), MOPED) / o.travel_time(0, far, night, MOPED)
    assert peak_ratio_moped < peak_ratio_car
    m = o.matrix([0, 5, far], hhmm("12:00"), CAR)
    assert m.shape == (3, 3) and np.all(np.diag(m) == 0)


def test_demand_modes(city):
    rng = np.random.default_rng(0)
    od = generate_orders(city, DEMAND, "on_demand", SIM.day_start, SIM.day_end, rng)
    assert od and all(o.mode == Mode.ON_DEMAND and o.window_end - o.release == pytest.approx(1800) for o in od)
    sl = generate_orders(city, DEMAND, "slot", SIM.day_start, SIM.day_end, rng)
    assert sl and all(o.mode == Mode.SLOT and o.window_start - o.release == pytest.approx(3600) for o in sl)
    mixed = generate_orders(city, DEMAND, "mixed", SIM.day_start, SIM.day_end, rng)
    assert {o.mode for o in mixed} == {Mode.ON_DEMAND, Mode.SLOT}
    assert [o.id for o in mixed] == list(range(len(mixed)))


def test_scenarios(city):
    closed = SCENARIOS["f1_closure"].traffic(city).multipliers(city, 40)
    assert closed[city.edges_in_zone("center")].max() <= 0.12 + 1e-9
    storm = build_fleet(FLEET, SCENARIOS["storm"])
    normal = build_fleet(FLEET, SCENARIOS["normal"])
    assert len(storm) < len(normal)
    assert storm[0].profile.max_speed_kmh < normal[0].profile.max_speed_kmh


def test_snapshot_replay(city, tmp_path):
    prov = SCENARIOS["evening_peak"].traffic(city)
    SnapshotTraffic.record(prov, city, tmp_path / "t.npz")
    snap = SnapshotTraffic(str(tmp_path / "t.npz"))
    assert np.allclose(snap.multipliers(city, 70), prov.multipliers(city, 70), atol=1e-6)


@pytest.mark.parametrize("strategy", ["fifo", "greedy", "insertion"])
@pytest.mark.parametrize("mode", ["on_demand", "slot", "mixed"])
def test_day_runs(city, strategy, mode):
    env = DeliveryEnv(city, DEMAND, FLEET, mode=mode, scenario="normal", sim_cfg=SIM)
    res = env.run(make_strategy(strategy), seed=3)
    s = summarize(res)
    assert s["invalid_actions"] == 0
    assert s["failed"] == 0
    assert s["on_time_rate"] > 0.8
    for o in res.orders:
        assert o.delivered_at >= o.window_start - 1e-6        # never handed over before the window
        assert o.dispatched_at >= o.ready_at - 1e-6           # never leaves before packing is done
    if strategy != "fifo":
        assert s["orders_per_trip"] > 1.0                      # batching happens


def test_vrp_strategy_short_day(city):
    env = DeliveryEnv(city, DEMAND, FLEET, mode="mixed", scenario="evening_peak", sim_cfg=SIM)
    s = summarize(env.run(make_strategy("vrp", time_limit=0.05), seed=1))
    assert s["failed"] == 0 and s["invalid_actions"] == 0


def test_invalid_actions_are_counted(city):
    env = DeliveryEnv(city, DEMAND, FLEET, mode="on_demand", sim_cfg=SIM)
    env.reset(0)
    env.step([Dispatch(999, [0]), Dispatch(0, [10_000])])
    assert env.invalid_actions == 2


def test_step_api_reward(city):
    env = DeliveryEnv(city, DEMAND, FLEET, mode="on_demand", sim_cfg=SIM)
    obs = env.reset(1)
    total, done, strat = 0.0, False, make_strategy("fifo")
    while not done:
        obs, r, done, info = env.step(strat.decide(obs))
        assert r <= 0
        total += r
    assert all(o.status == OrderStatus.DELIVERED for o in env.orders)


@pytest.mark.parametrize("solver", list(SOLVERS))
def test_solvers_on_snapshots(city, solver, tmp_path):
    env = DeliveryEnv(city, DEMAND, FLEET, mode="mixed", scenario="evening_peak", sim_cfg=SIM)
    strat = make_strategy("insertion")
    strat.snapshots = []
    env.run(strat, seed=2)
    insts = [i for i in strat.snapshots if i.n_clients >= 4][:5]
    assert insts
    for inst in insts:
        inst.save(tmp_path / "i.json")
        back = VRPTWInstance.load(tmp_path / "i.json")
        assert json.dumps(back.to_dict()) == json.dumps(inst.to_dict())
        routes = SOLVERS[solver]().solve(back, 0.1)
        score = evaluate(back, routes)     # raises on invalid solutions
        assert score["unserved"] <= back.n_clients
