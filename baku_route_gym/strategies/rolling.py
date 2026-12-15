"""Rolling-horizon strategy: snapshot -> VRPTW instance -> any Solver -> commit.

This is where route models plug into the live simulation. At each decision
step the current state becomes a `VRPTWInstance` (same format as the offline
benchmark), the solver proposes routes for the whole fleet (including couriers
that are still returning), and only routes that *should leave now* are
committed. The rest is re-planned at the next step, so new orders can join.

Commit rule for a route of an idle courier (all orders packed):
    urgent      : min slack to a deadline <= slack_threshold          -> go
    full / aged : load == capacity or oldest order held >= max_hold   -> go,
                  unless it would wait at doors > max_wait (slot not open yet)
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..solvers import Solver, VehicleType, VRPTWInstance, schedule
from ..types import Dispatch
from .base import BaseStrategy


def build_instance(obs, orders, return_lookahead: float = 1800.0,
                   safety_margin: float = 0.0) -> VRPTWInstance:
    """`safety_margin` tightens deadlines in the plan: execution traffic may be worse."""
    now = obs.time
    groups = defaultdict(list)
    for c in obs.idle_couriers():
        groups[(c.hub_id, c.profile)].append(c.id)
    returning = [c for c in obs.couriers
                 if c.on_trip and c.available_at - now <= return_lookahead and c.on_shift(c.available_at)]
    hubs_used = sorted({h for h, _ in groups} | {c.hub_id for c in returning})
    depot_of = {h: k for k, h in enumerate(hubs_used)}
    profiles = sorted({p for _, p in groups} | {c.profile for c in returning}, key=lambda p: (p.name, p.capacity))
    prof_idx = {p: k for k, p in enumerate(profiles)}

    nodes = [obs.hubs[h].node for h in hubs_used] + [o.node for o in orders]
    matrices = [obs.oracle.matrix(nodes, now, p) for p in profiles]

    vts = [VehicleType(depot=depot_of[h], count=len(ids), capacity=p.capacity, matrix=prof_idx[p],
                       available_from=0.0, profile=p.name, courier_ids=list(ids))
           for (h, p), ids in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1].name))]
    vts += [VehicleType(depot=depot_of[c.hub_id], count=1, capacity=c.profile.capacity,
                        matrix=prof_idx[c.profile], available_from=max(0.0, c.available_at - now),
                        profile=c.profile.name) for c in returning]
    return VRPTWInstance(
        n_depots=len(hubs_used), matrices=matrices,
        demand=np.array([o.size for o in orders], dtype=int),
        service=np.array([o.service for o in orders], dtype=float),
        tw_early=np.array([o.window_start - now for o in orders], dtype=float),
        tw_late=np.array([o.window_end - now - safety_margin for o in orders], dtype=float),
        ready=np.array([max(0.0, o.ready_at - now) for o in orders], dtype=float),
        vehicle_types=vts, client_ids=[o.id for o in orders], t0=now,
        meta=dict(modes=[o.mode.value for o in orders], safety_margin=safety_margin),
    )


class RollingHorizonStrategy(BaseStrategy):
    def __init__(self, solver: Solver, time_limit: float = 0.3, max_clients: int = 60,
                 ready_lookahead: float = 600.0, early_lookahead: float = 2700.0,
                 return_lookahead: float = 1800.0, slack_threshold: float = 600.0,
                 max_hold: float = 480.0, max_wait: float = 600.0, max_staleness: float = 180.0,
                 safety_margin: float = 180.0):
        self.safety_margin = safety_margin
        self.solver = solver
        self.max_staleness = max_staleness
        self.reset(None)
        self.name = f"rolling[{solver.name}]"
        self.time_limit = time_limit
        self.max_clients = max_clients
        self.ready_lookahead = ready_lookahead
        self.early_lookahead = early_lookahead
        self.return_lookahead = return_lookahead
        self.slack_threshold = slack_threshold
        self.max_hold = max_hold
        self.max_wait = max_wait
        self.snapshots: list[VRPTWInstance] | None = None  # set to [] to record instances

    def candidates(self, obs):
        now = obs.time
        c = [o for o in obs.pending
             if o.ready_at <= now + self.ready_lookahead and o.window_start <= now + self.early_lookahead]
        return c[: self.max_clients]

    def reset(self, env) -> None:
        self._last_key, self._last_solve = None, -1e18
        self.solves = 0

    def decide(self, obs):
        idle = obs.idle_couriers()
        if not idle:
            return []
        orders = self.candidates(obs)
        if not orders:
            return []
        # skip re-solving an unchanged situation (same orders, same free couriers)
        # unless `max_staleness` has passed - deadlines keep moving
        key = (tuple(o.id for o in orders), tuple(c.id for c in idle))
        if key == self._last_key and obs.time - self._last_solve < self.max_staleness:
            return []
        inst = build_instance(obs, orders, self.return_lookahead, self.safety_margin)
        if self.snapshots is not None:
            self.snapshots.append(inst)
        routes = self.solver.solve(inst, self.time_limit)
        self.solves += 1
        out = self.commit(obs, inst, routes)
        self._last_key, self._last_solve = (None, obs.time) if out else (key, obs.time)
        return out

    def commit(self, obs, inst: VRPTWInstance, routes) -> list[Dispatch]:
        now = obs.time
        by_id = {o.id: o for o in obs.pending}
        free = {k: list(vt.courier_ids) for k, vt in enumerate(inst.vehicle_types)}
        out = []
        for r in routes:
            if not r.clients or not free.get(r.vehicle_type):
                continue
            s = schedule(inst, r)
            if s["depart"] > 1e-6:
                continue  # waits for packing - decide again later
            vt = inst.vehicle_types[r.vehicle_type]
            slack = min(inst.tw_late[c] - a for c, a in zip(r.clients, s["arrivals"]))
            held = max(now - by_id[inst.client_ids[c]].ready_at for c in r.clients)
            too_early = sum(s["waits"]) > self.max_wait
            go = slack <= self.slack_threshold or (
                (s["load"] >= vt.capacity or held >= self.max_hold) and not too_early)
            if go:
                out.append(Dispatch(free[r.vehicle_type].pop(), [inst.client_ids[c] for c in r.clients]))
        return out
