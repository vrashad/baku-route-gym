"""Matrix-based VRPTW instance: the contract between the simulator and route models.

The same object is used
  * online:  the rolling-horizon strategy snapshots the current state into an
             instance, asks a solver for routes and commits some of them;
  * offline: instances are exported to JSON and route models are benchmarked on
             them without the city graph (see `bench`).

Times are seconds relative to the snapshot moment t0. Location order:
depots first (0..n_depots-1), then clients (n_depots..).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

# objective weights (cost is in "minutes")
LATE_WEIGHT = 10.0        # 1 minute late costs as much as 10 minutes of driving
UNSERVED_PENALTY = 240.0  # an order left out of all routes


@dataclass
class VehicleType:
    depot: int                   # location index of the start/end depot
    count: int
    capacity: int
    matrix: int                  # index into instance.matrices
    available_from: float = 0.0  # earliest departure (e.g. courier still returning)
    profile: str = ""
    courier_ids: list[int] = field(default_factory=list)  # online mapping only


@dataclass
class VRPTWInstance:
    n_depots: int
    matrices: list[np.ndarray]   # each (L, L) travel seconds
    demand: np.ndarray           # (C,)
    service: np.ndarray          # (C,)
    tw_early: np.ndarray         # (C,) waiting until tw_early is allowed
    tw_late: np.ndarray          # (C,) soft: lateness is penalised, not forbidden
    ready: np.ndarray            # (C,) order cannot leave the depot before this
    vehicle_types: list[VehicleType]
    client_ids: list[int] = field(default_factory=list)  # order ids (online)
    t0: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def n_clients(self) -> int:
        return len(self.demand)

    def loc(self, client: int) -> int:
        return self.n_depots + client

    # ------------------------------------------------------------------ JSON I/O
    def to_dict(self) -> dict:
        d = dict(
            n_depots=self.n_depots,
            matrices=[np.round(m).astype(int).tolist() for m in self.matrices],
            demand=self.demand.tolist(), service=self.service.tolist(),
            tw_early=self.tw_early.tolist(), tw_late=self.tw_late.tolist(), ready=self.ready.tolist(),
            vehicle_types=[{k: v for k, v in asdict(vt).items() if k != "courier_ids"}
                           for vt in self.vehicle_types],
            client_ids=list(self.client_ids), t0=self.t0, meta=self.meta,
        )
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "VRPTWInstance":
        return cls(
            n_depots=d["n_depots"], matrices=[np.asarray(m, float) for m in d["matrices"]],
            demand=np.asarray(d["demand"], int), service=np.asarray(d["service"], float),
            tw_early=np.asarray(d["tw_early"], float), tw_late=np.asarray(d["tw_late"], float),
            ready=np.asarray(d["ready"], float),
            vehicle_types=[VehicleType(**vt) for vt in d["vehicle_types"]],
            client_ids=d.get("client_ids", []), t0=d.get("t0", 0.0), meta=d.get("meta", {}),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> "VRPTWInstance":
        return cls.from_dict(json.loads(Path(path).read_text()))


@dataclass
class Route:
    vehicle_type: int
    clients: list[int]           # client indices (0..C-1) in visiting order


def schedule(inst: VRPTWInstance, route: Route) -> dict:
    """Simulate one route on the instance matrix. Departs as early as allowed."""
    vt = inst.vehicle_types[route.vehicle_type]
    M = inst.matrices[vt.matrix]
    cl = route.clients
    depart = max([vt.available_from] + [float(inst.ready[c]) for c in cl])
    t, pos = depart, vt.depot
    arrivals, waits, late = [], [], []
    for c in cl:
        loc = inst.loc(c)
        t += M[pos, loc]
        w = max(0.0, inst.tw_early[c] - t)
        t += w
        arrivals.append(t); waits.append(w); late.append(max(0.0, t - inst.tw_late[c]))
        t += inst.service[c]
        pos = loc
    end = t + M[pos, vt.depot]
    return dict(depart=depart, arrivals=arrivals, waits=waits, lateness=late, end=end,
                duration=end - depart, load=int(sum(inst.demand[c] for c in cl)))


def route_cost(inst: VRPTWInstance, route: Route) -> float:
    if not route.clients:
        return 0.0
    s = schedule(inst, route)
    return s["duration"] / 60 + LATE_WEIGHT * sum(s["lateness"]) / 60


def evaluate(inst: VRPTWInstance, routes: list[Route]) -> dict:
    """Validate and score a solution. Raises ValueError on an invalid solution."""
    seen: set[int] = set()
    used = [0] * len(inst.vehicle_types)
    tot_dur = tot_late = tot_wait = 0.0
    n_late = 0
    for r in routes:
        if not r.clients:
            continue
        vt = inst.vehicle_types[r.vehicle_type]
        used[r.vehicle_type] += 1
        if used[r.vehicle_type] > vt.count:
            raise ValueError(f"vehicle type {r.vehicle_type} used more than {vt.count} times")
        for c in r.clients:
            if c in seen or not 0 <= c < inst.n_clients:
                raise ValueError(f"client {c} visited twice or out of range")
            seen.add(c)
        s = schedule(inst, r)
        if s["load"] > vt.capacity:
            raise ValueError(f"capacity exceeded on vehicle type {r.vehicle_type}")
        tot_dur += s["duration"]; tot_late += sum(s["lateness"]); tot_wait += sum(s["waits"])
        n_late += sum(1 for x in s["lateness"] if x > 0)
    unserved = inst.n_clients - len(seen)
    cost = tot_dur / 60 + LATE_WEIGHT * tot_late / 60 + UNSERVED_PENALTY * unserved
    return dict(cost=cost, duration_min=tot_dur / 60, lateness_min=tot_late / 60, wait_min=tot_wait / 60,
                late_orders=n_late, unserved=unserved, routes=sum(1 for r in routes if r.clients))
