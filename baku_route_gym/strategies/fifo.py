from __future__ import annotations

from ..types import Dispatch
from .base import BaseStrategy


class FIFOStrategy(BaseStrategy):
    """One order per trip, most urgent first, from the closest hub with a free
    courier. The 'no batching' reference point."""
    name = "fifo"

    def __init__(self, max_wait: float = 600.0):
        self.max_wait = max_wait

    def decide(self, obs):
        now = obs.time
        free = obs.idle_couriers()
        out = []
        for o in obs.pending:                      # already sorted by deadline
            if not free:
                break
            if o.ready_at > now:
                continue
            best, best_tt = None, float("inf")
            for c in free:
                tt = obs.oracle.travel_time(obs.hubs[c.hub_id].node, o.node, now, c.profile)
                if tt < best_tt:
                    best, best_tt = c, tt
            if o.window_start - (now + best_tt) > self.max_wait:
                continue                           # slot not open yet
            out.append(Dispatch(best.id, [o.id]))
            free.remove(best)
        return out
