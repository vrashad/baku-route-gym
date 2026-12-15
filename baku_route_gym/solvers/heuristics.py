"""Route models. Implement `Solver.solve` to plug in your own (OR, ML, RL...)."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .instance import Route, VRPTWInstance, route_cost


class Solver(ABC):
    name: str = "solver"

    @abstractmethod
    def solve(self, inst: VRPTWInstance, time_limit: float = 1.0) -> list[Route]:
        """Return routes; clients left out are 'not planned now' (online) / unserved (offline)."""


def _slots(inst: VRPTWInstance) -> list[int]:
    """One entry per physical vehicle: its vehicle-type index."""
    return [k for k, vt in enumerate(inst.vehicle_types) for _ in range(vt.count)]


class NearestNeighborSolver(Solver):
    """Fill vehicles one by one, always going to the cheapest next client
    (travel + waiting + lateness penalty). The 'courier with common sense' baseline."""
    name = "nearest"

    def solve(self, inst, time_limit=1.0):
        left = set(range(inst.n_clients))
        routes = []
        for k in _slots(inst):
            if not left:
                break
            vt = inst.vehicle_types[k]
            M = inst.matrices[vt.matrix]
            r = Route(k, [])
            load, pos = 0, vt.depot
            t = depart = vt.available_from
            while True:
                best, best_score = None, np.inf
                for c in left:
                    if load + inst.demand[c] > vt.capacity:
                        continue
                    if r.clients and inst.ready[c] > depart:
                        continue  # not packed yet when this vehicle leaves
                    t0 = max(t, inst.ready[c]) if not r.clients else t
                    arr = t0 + M[pos, inst.loc(c)]
                    score = (max(arr, inst.tw_early[c]) - t0) + 10 * max(0.0, arr - inst.tw_late[c])
                    if score < best_score:
                        best, best_score = c, score
                if best is None:
                    break
                if not r.clients:
                    t = depart = max(t, inst.ready[best])
                arr = t + M[pos, inst.loc(best)]
                t = max(arr, inst.tw_early[best]) + inst.service[best]
                pos = inst.loc(best)
                load += inst.demand[best]
                r.clients.append(best)
                left.discard(best)
            if r.clients:
                routes.append(r)
        return routes


class InsertionSolver(Solver):
    """Urgency-ordered cheapest insertion: take clients by deadline and put each
    one where it increases the objective least, opening a new vehicle when that is
    cheaper. Optional or-opt style relocation pass."""
    name = "insertion"

    def __init__(self, relocate_passes: int = 1):
        self.relocate_passes = relocate_passes

    def solve(self, inst, time_limit=1.0):
        free = _slots(inst)
        routes: list[Route] = []
        costs: list[float] = []
        for c in np.argsort(inst.tw_late, kind="stable"):
            c = int(c)
            best = (np.inf, None, None)  # (delta, route idx or -1 for new, pos / vt)
            for ri, r in enumerate(routes):
                vt = inst.vehicle_types[r.vehicle_type]
                if sum(inst.demand[x] for x in r.clients) + inst.demand[c] > vt.capacity:
                    continue
                for p in range(len(r.clients) + 1):
                    cand = Route(r.vehicle_type, r.clients[:p] + [c] + r.clients[p:])
                    d = route_cost(inst, cand) - costs[ri]
                    if d < best[0]:
                        best = (d, ri, p)
            for k in sorted(set(free)):
                if inst.demand[c] <= inst.vehicle_types[k].capacity:
                    d = route_cost(inst, Route(k, [c]))
                    if d < best[0]:
                        best = (d, -1, k)
            _, ri, x = best
            if ri is None:
                continue
            if ri == -1:
                free.remove(x)
                routes.append(Route(x, [c])); costs.append(route_cost(inst, routes[-1]))
            else:
                routes[ri].clients.insert(x, c); costs[ri] = route_cost(inst, routes[ri])
        for _ in range(self.relocate_passes):
            self._relocate(inst, routes)
        return [r for r in routes if r.clients]

    @staticmethod
    def _relocate(inst, routes):
        """Move single clients inside their own route if it lowers the cost."""
        for r in routes:
            improved = True
            while improved and len(r.clients) > 2:
                improved = False
                base = route_cost(inst, r)
                for i in range(len(r.clients)):
                    rest = r.clients[:i] + r.clients[i + 1:]
                    for p in range(len(rest) + 1):
                        if p == i:
                            continue
                        cand = rest[:p] + [r.clients[i]] + rest[p:]
                        c = route_cost(inst, Route(r.vehicle_type, cand))
                        if c < base - 1e-6:
                            r.clients, base, improved = cand, c, True
                            break
                    if improved:
                        break
