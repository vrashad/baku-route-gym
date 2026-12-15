from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import Dispatch


class BaseStrategy(ABC):
    """Dispatching policy. Gets an Observation every decision step and returns
    the trips to start *now*. Holding orders (returning nothing) is allowed and
    is how batching happens."""
    name: str = "strategy"

    def reset(self, env) -> None:  # called once per simulated day
        pass

    @abstractmethod
    def decide(self, obs) -> list[Dispatch]:
        ...
