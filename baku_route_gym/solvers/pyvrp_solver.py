"""PyVRP (hybrid genetic search) baseline: multi-depot, heterogeneous fleet,
time windows, release times, optional clients.

PyVRP time windows are hard, so for clients that cannot be served on time any
more the window end is relaxed to (earliest possible arrival + `late_grace`);
the true windows are still used by `evaluate`.
"""
from __future__ import annotations

import numpy as np

from .heuristics import Solver
from .instance import Route, VRPTWInstance

PRIZE = 2 * 3600  # seconds-equivalent reward for serving a client now; lower = drops rather than time-warps


class PyVRPSolver(Solver):
    name = "pyvrp"

    def __init__(self, late_grace: float = 600.0, seed: int = 0):
        self.late_grace = late_grace
        self.seed = seed

    def solve(self, inst: VRPTWInstance, time_limit: float = 1.0) -> list[Route]:
        from pyvrp import Model
        from pyvrp.stop import MaxRuntime

        if inst.n_clients == 0 or not inst.vehicle_types:
            return []
        m = Model()
        L = inst.n_depots + inst.n_clients
        locs = [m.add_location(x=0, y=0) for _ in range(L)]
        depots = [m.add_depot(locs[i]) for i in range(inst.n_depots)]
        profiles = [m.add_profile() for _ in inst.matrices]
        for vt in inst.vehicle_types:
            m.add_vehicle_type(
                num_available=vt.count, capacity=int(vt.capacity),
                start_depot=depots[vt.depot], end_depot=depots[vt.depot],
                tw_early=int(vt.available_from), profile=profiles[vt.matrix],
                unit_distance_cost=0, unit_duration_cost=1)
        # earliest possible arrival per client over all vehicle types
        earliest = np.full(inst.n_clients, np.inf)
        for vt in inst.vehicle_types:
            M = inst.matrices[vt.matrix]
            dep = np.maximum(vt.available_from, inst.ready)
            earliest = np.minimum(earliest, dep + M[vt.depot, inst.n_depots:])
        for c in range(inst.n_clients):
            late = max(inst.tw_late[c], earliest[c] + self.late_grace)
            m.add_client(
                locs[inst.loc(c)], delivery=int(inst.demand[c]), service_duration=int(inst.service[c]),
                tw_early=int(max(0, inst.tw_early[c])), tw_late=int(late), release_time=int(inst.ready[c]),
                prize=PRIZE, required=False)
        for p, M in zip(profiles, inst.matrices):
            Mi = np.round(M).astype(np.int64)
            for i in range(L):
                for j in range(L):
                    m.add_edge(locs[i], locs[j], distance=0, duration=int(Mi[i, j]), profile=p)
        res = m.solve(stop=MaxRuntime(time_limit), seed=self.seed, display=False)
        routes = []
        for rt in res.best.routes():
            cl = [a.idx for a in rt if a.is_client()]
            if cl:
                routes.append(Route(int(rt.vehicle_type()), cl))
        return routes
