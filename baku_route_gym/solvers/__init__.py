from .heuristics import InsertionSolver, NearestNeighborSolver, Solver
from .instance import Route, VehicleType, VRPTWInstance, evaluate, schedule
from .pyvrp_solver import PyVRPSolver

SOLVERS = {
    "nearest": NearestNeighborSolver,
    "insertion": InsertionSolver,
    "pyvrp": PyVRPSolver,
}

__all__ = ["Solver", "NearestNeighborSolver", "InsertionSolver", "PyVRPSolver", "SOLVERS",
           "Route", "VehicleType", "VRPTWInstance", "evaluate", "schedule"]
