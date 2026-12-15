import importlib

from ..solvers import SOLVERS, Solver
from .base import BaseStrategy
from .fifo import FIFOStrategy
from .rolling import RollingHorizonStrategy, build_instance


def load_object(spec: str):
    """'package.module:ClassName' -> class (lets you plug in your own model from the CLI)."""
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr)


def make_solver(name: str) -> Solver:
    return load_object(name)() if ":" in name else SOLVERS[name]()


def make_strategy(name: str, **kw) -> BaseStrategy:
    """'fifo' | 'greedy' (rolling + nearest) | 'insertion' | 'vrp' (rolling + PyVRP)
    | 'my_pkg.mod:MySolver' (wrapped into the rolling horizon) | 'my_pkg.mod:MyStrategy'."""
    if name == "fifo":
        return FIFOStrategy()
    if ":" in name:
        obj = load_object(name)
        if isinstance(obj, type) and issubclass(obj, BaseStrategy):
            return obj(**kw)
        return RollingHorizonStrategy(obj(), **kw)
    alias = {"greedy": "nearest", "vrp": "pyvrp"}
    solver = SOLVERS[alias.get(name, name)]()
    if solver.name == "pyvrp":
        kw.setdefault("time_limit", 0.15)
    return RollingHorizonStrategy(solver, **kw)


__all__ = ["BaseStrategy", "FIFOStrategy", "RollingHorizonStrategy", "build_instance",
           "make_strategy", "make_solver", "load_object"]
