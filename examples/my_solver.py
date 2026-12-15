"""Template for your own route model.

Offline (instances only, no city needed):
    python -m baku_route_gym export-instances --scenario evening_peak --n 200 --out data/instances
    PYTHONPATH=examples python -m baku_route_gym bench --instances data/instances \
        --solvers insertion,pyvrp,my_solver:EDDSolver

Online (same model inside the full simulated day):
    PYTHONPATH=examples python -m baku_route_gym compare --strategies insertion,my_solver:EDDSolver
"""
import numpy as np

from baku_route_gym.solvers import Route, Solver, VRPTWInstance


class EDDSolver(Solver):
    """Earliest-deadline-first packing: fill each vehicle with the most urgent
    clients that fit, then order the stops by deadline. Replace `solve` with
    your OR / ML / RL model - everything you need is in `inst`:

      inst.matrices[vt.matrix][i, j]   travel seconds between locations
      inst.loc(c)                      location index of client c (depots come first)
      inst.tw_early / tw_late / ready  time windows and packing-ready times (s, relative)
      inst.demand / service            size and hand-over time
      inst.vehicle_types               depot, count, capacity, available_from
    """
    name = "edd"

    def solve(self, inst: VRPTWInstance, time_limit: float = 1.0) -> list[Route]:
        order = list(np.argsort(inst.tw_late, kind="stable"))
        routes = []
        for k, vt in enumerate(inst.vehicle_types):
            for _ in range(vt.count):
                load, stops = 0, []
                for c in list(order):
                    if load + inst.demand[c] <= vt.capacity:
                        stops.append(int(c)); load += inst.demand[c]; order.remove(c)
                if stops:
                    routes.append(Route(k, stops))
        return routes
