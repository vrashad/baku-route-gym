"""Discrete-event simulation of one delivery day (SimPy).

Gym-style loop:
    obs = env.reset(seed)
    while not done:
        obs, reward, done, info = env.step(strategy.decide(obs))

Every `decision_interval` seconds the strategy sees all released, undispatched
orders and the fleet, and returns Dispatch(courier, [order ids in visit order]).
Only couriers that are idle at their hub and on shift can be dispatched.
Execution uses time-dependent travel times (traffic at the start of each leg),
so a plan made with the matrix "now" can turn out late — like in real life.

Forecast vs actual: strategies see `oracle` (the forecast, e.g. typical traffic of
the day type). Couriers drive on `actual_oracle` = forecast x a `DayDeviation`
drawn from the run seed. Without a deviation both are the same oracle.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field

import numpy as np
import simpy

from .city import City
from .demand import generate_orders, hhmm
from .deviations import ActualTraffic, DayDeviation
from .oracle import TravelTimeOracle
from .scenarios import SCENARIOS, Scenario, build_fleet
from .types import Courier, Dispatch, Hub, Order, OrderStatus


@dataclass
class SimConfig:
    day_start: float = hhmm("08:00")
    day_end: float = hhmm("23:00")
    drain: float = 3 * 3600          # keep simulating after day_end to finish deliveries
    decision_interval: float = 60.0
    late_reward_per_min: float = 1.0
    fail_penalty: float = 60.0


@dataclass
class Observation:
    time: float
    pending: list[Order]
    couriers: list[Courier]
    hubs: list[Hub]
    city: City
    oracle: TravelTimeOracle

    def idle_couriers(self) -> list[Courier]:
        return [c for c in self.couriers if not c.on_trip and c.on_shift(self.time)]


@dataclass
class Results:
    orders: list[Order]
    couriers: list[Courier]
    invalid_actions: int
    decision_seconds: float
    meta: dict = field(default_factory=dict)
    trips: list[tuple[float, float]] = field(default_factory=list)   # (planned s, actual s) per trip


class DeliveryEnv:
    def __init__(self, city: City, demand_cfg: dict, fleet_cfg: list[dict], mode: str = "mixed",
                 scenario: str | Scenario = "normal", sim_cfg: SimConfig | None = None,
                 oracle: TravelTimeOracle | None = None, demand_factor: float = 1.0,
                 deviation: DayDeviation | None = None):
        self.city = city
        self.demand_factor = demand_factor
        self.demand_cfg = demand_cfg
        self.fleet_cfg = fleet_cfg
        self.mode = mode
        self.scenario = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
        self.cfg = sim_cfg or SimConfig()
        self.oracle = oracle or TravelTimeOracle(city, self.scenario.traffic(city))   # forecast
        self.deviation = deviation
        self.actual_oracle = (TravelTimeOracle(city, ActualTraffic(self.oracle.traffic, deviation))
                              if deviation is not None else self.oracle)
        self.meta: dict = {}             # extra fields for Results.meta (date, traffic file, ...)
        self.record_trace = False        # True: keep dispatches and street-level legs in self.trace
        self.trace: list[dict] = []

    # ----------------------------------------------------------------- lifecycle
    def reset(self, seed: int = 0) -> Observation:
        rng = np.random.default_rng(seed)
        if self.deviation is not None:
            self.deviation.reset(self.city, seed, self.oracle.traffic.bucket_seconds)
            self.actual_oracle.clear()
        self.trip_log: list[tuple[float, float]] = []
        self.trace = []
        self.orders = generate_orders(self.city, self.demand_cfg, self.mode, self.cfg.day_start,
                                      self.cfg.day_end, rng, self.scenario.demand_factor * self.demand_factor)
        self.couriers = build_fleet(self.fleet_cfg, self.scenario)
        self.sim = simpy.Environment(initial_time=self.cfg.day_start)
        self._next_release = 0
        self.pending: dict[int, Order] = {}
        self.invalid_actions = 0
        self._step_late = 0.0
        self._released_until(self.sim.now)
        return self._obs()

    @property
    def end_time(self) -> float:
        return self.cfg.day_end + self.cfg.drain

    def done(self) -> bool:
        if self.sim.now >= self.end_time:
            return True
        all_released = self._next_release >= len(self.orders)
        busy = any(c.on_trip for c in self.couriers)
        return self.sim.now >= self.cfg.day_end and all_released and not self.pending and not busy

    def step(self, dispatches: list[Dispatch]):
        for d in dispatches:
            self._apply(d)
        self._step_late = 0.0
        delivered_before = sum(o.status == OrderStatus.DELIVERED for o in self.orders)
        self.sim.run(until=min(self.sim.now + self.cfg.decision_interval, self.end_time))
        self._released_until(self.sim.now)
        done = self.done()
        failed = 0
        if done:
            failed = self._finalize()
        reward = -self._step_late / 60 * self.cfg.late_reward_per_min - failed * self.cfg.fail_penalty
        info = dict(delivered=sum(o.status == OrderStatus.DELIVERED for o in self.orders) - delivered_before,
                    failed=failed)
        return self._obs(), reward, done, info

    def run(self, strategy, seed: int = 0) -> Results:
        obs = self.reset(seed)
        strategy.reset(self)
        spent, done = 0.0, False
        while not done:
            t0 = _time.perf_counter()
            actions = strategy.decide(obs)
            spent += _time.perf_counter() - t0
            obs, _, done, _ = self.step(actions)
        return Results(self.orders, self.couriers, self.invalid_actions, spent,
                       meta=dict(mode=self.mode, scenario=self.scenario.name, seed=seed,
                                 strategy=getattr(strategy, "name", type(strategy).__name__),
                                 city=self.city.name,
                                 deviation=type(self.deviation).__name__ if self.deviation else "none",
                                 **self.meta),
                       trips=self.trip_log)

    # ------------------------------------------------------------------ internals
    def _obs(self) -> Observation:
        return Observation(self.sim.now, sorted(self.pending.values(), key=lambda o: o.window_end),
                           self.couriers, self.city.hubs, self.city, self.oracle)

    def _released_until(self, t: float) -> None:
        while self._next_release < len(self.orders) and self.orders[self._next_release].release <= t:
            o = self.orders[self._next_release]
            self.pending[o.id] = o
            self._next_release += 1

    def _apply(self, d: Dispatch) -> None:
        now = self.sim.now
        ok = 0 <= d.courier_id < len(self.couriers) and d.order_ids
        c = self.couriers[d.courier_id] if ok else None
        if ok:
            ok = not c.on_trip and c.on_shift(now)
        if ok:
            ok = len(set(d.order_ids)) == len(d.order_ids) and all(i in self.pending for i in d.order_ids)
        if ok:
            ok = sum(self.pending[i].size for i in d.order_ids) <= c.profile.capacity
        if not ok:
            self.invalid_actions += 1
            return
        hub = self.city.hubs[c.hub_id]
        orders = [self.pending.pop(i) for i in d.order_ids]
        depart = max([now] + [o.ready_at for o in orders])
        for o in orders:
            o.status, o.courier_id, o.hub_id, o.dispatched_at = OrderStatus.DISPATCHED, c.id, hub.id, depart
        c.on_trip, c.trips = True, c.trips + 1
        c.available_at = self._estimate_return(c, hub, orders, depart)
        if self.record_trace:
            eta, back = self._plan_times(c, hub, orders, depart)
            self.trace.append(dict(type="dispatch", t=now, courier=c.id, orders=[o.id for o in orders],
                                   depart=depart, eta=eta, back=back))
        self.sim.process(self._trip(c, hub, orders, depart, c.available_at - depart))

    def _plan_times(self, c: Courier, hub: Hub, orders: list[Order], depart: float) -> tuple[list[float], float]:
        """Planner-side (forecast) arrival at each door and return to the hub."""
        t, pos, eta = depart, hub.node, []
        for o in orders:
            t += self.oracle.travel_time(pos, o.node, depart, c.profile)
            eta.append(t)
            t = max(t, o.window_start) + o.service
            pos = o.node
        return eta, t + self.oracle.travel_time(pos, hub.node, depart, c.profile)

    def _estimate_return(self, c: Courier, hub: Hub, orders: list[Order], depart: float) -> float:
        return self._plan_times(c, hub, orders, depart)[1]

    def _leg(self, oracle, c: Courier, u: int, v: int, to):
        """Drive u -> v now; with record_trace keep the streets and times."""
        now = self.sim.now
        c.distance_m += oracle.path_length(u, v, now, c.profile)
        tt = oracle.travel_time(u, v, now, c.profile)
        if self.record_trace and u != v:
            nodes, secs = oracle.path(u, v, now, c.profile)
            self.trace.append(dict(type="leg", courier=c.id, t0=now, to=to, nodes=nodes.tolist(),
                                   times=(now + secs).tolist()))
        return self.sim.timeout(tt)

    def _trip(self, c: Courier, hub: Hub, orders: list[Order], depart: float, planned: float):
        start, oracle = self.sim.now, self.actual_oracle
        if depart > self.sim.now:
            yield self.sim.timeout(depart - self.sim.now)
        pos = hub.node
        for o in orders:
            yield self._leg(oracle, c, pos, o.node, o.id)
            if self.sim.now < o.window_start:
                yield self.sim.timeout(o.window_start - self.sim.now)
            o.delivered_at, o.status = self.sim.now, OrderStatus.DELIVERED
            self._step_late += o.lateness
            yield self.sim.timeout(o.service)
            pos = o.node
        yield self._leg(oracle, c, pos, hub.node, "hub")
        self.trip_log.append((planned, self.sim.now - depart))
        c.on_trip = False
        c.available_at = self.sim.now
        c.busy_time += self.sim.now - start

    def _finalize(self) -> int:
        failed = 0
        for o in self.orders:
            if o.status in (OrderStatus.PENDING, OrderStatus.DISPATCHED) or (
                    o.status == OrderStatus.PENDING and o.release > self.sim.now):
                o.status = OrderStatus.FAILED
                failed += 1
        # orders never released (should not happen) are failed as well
        self.pending.clear()
        return failed
