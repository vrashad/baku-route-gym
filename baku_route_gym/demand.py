"""Order generation for on-demand, slot and mixed days."""
from __future__ import annotations

import numpy as np

from .city import City
from .types import Mode, Order

# Share of on-demand orders by hour of day (unnormalised); lunch and evening peaks.
DEFAULT_ON_DEMAND_PROFILE = [0, 0, 0, 0, 0, 0, 0, 0.3, 0.6, 0.8, 1.0, 1.2,
                             1.5, 1.4, 1.1, 1.0, 1.1, 1.3, 1.7, 2.0, 1.9, 1.4, 0.8, 0.3]


def hhmm(s: str | float | int) -> float:
    """'18:30' -> seconds since midnight; numbers are taken as hours."""
    if isinstance(s, (int, float)):
        return float(s) * 3600
    h, m = s.split(":")
    return int(h) * 3600 + int(m) * 60


def _sample_nodes(city: City, n: int, rng: np.random.Generator) -> np.ndarray:
    p = city.demand_weight / city.demand_weight.sum()
    return rng.choice(city.n_nodes, size=n, p=p)


def _sample_sizes(n: int, rng, sizes) -> np.ndarray:
    if not sizes:
        return np.ones(n, dtype=int)
    return rng.choice(np.asarray(sizes, dtype=int), size=n)


def generate_orders(city: City, demand_cfg: dict, mode: str, day_start: float, day_end: float,
                    rng: np.random.Generator, demand_factor: float = 1.0) -> list[Order]:
    """mode: 'on_demand' | 'slot' | 'mixed'."""
    if mode not in ("on_demand", "slot", "mixed"):
        raise ValueError(f"unknown mode {mode}")
    orders: list[Order] = []

    if mode in ("on_demand", "mixed") and demand_cfg.get("on_demand"):
        c = demand_cfg["on_demand"]
        sla = c.get("sla_min", 30) * 60
        prof = np.asarray(c.get("hourly_profile", DEFAULT_ON_DEMAND_PROFILE), dtype=float)
        hours = np.arange(24)
        # orders arrive while they can still be promised inside the day; an hour that is
        # only partly open gets its share of orders, spread over the open part
        lo = np.clip(hours * 3600.0, day_start, day_end - sla)
        hi = np.clip((hours + 1) * 3600.0, day_start, day_end - sla)
        prof = prof * (hi - lo) / 3600
        n = rng.poisson(c["orders_per_day"] * demand_factor)
        hr = rng.choice(24, size=n, p=prof / prof.sum())
        t = lo[hr] + rng.uniform(0, 1, size=n) * (hi[hr] - lo[hr])
        nodes = _sample_nodes(city, n, rng)
        sizes = _sample_sizes(n, rng, c.get("sizes"))
        for ti, nd, sz in zip(t, nodes, sizes):
            orders.append(Order(-1, int(nd), float(ti), float(ti), float(ti + sla), Mode.ON_DEMAND,
                                prep=c.get("prep_min", 5) * 60, service=c.get("service_min", 2) * 60,
                                size=int(sz)))

    if mode in ("slot", "mixed") and demand_cfg.get("slot"):
        c = demand_cfg["slot"]
        slots = [(hhmm(a), hhmm(b)) for a, b in c["slots"]]
        weights = np.asarray(c.get("slot_weights", [1.0] * len(slots)), dtype=float)
        lead = c.get("cutoff_lead_min", 120) * 60
        n = rng.poisson(c["orders_per_day"] * demand_factor)
        slot_idx = rng.choice(len(slots), size=n, p=weights / weights.sum())
        nodes = _sample_nodes(city, n, rng)
        sizes = _sample_sizes(n, rng, c.get("sizes"))
        for si, nd, sz in zip(slot_idx, nodes, sizes):
            ws, we = slots[si]
            orders.append(Order(-1, int(nd), max(0.0, ws - lead), ws, we, Mode.SLOT,
                                prep=c.get("prep_min", 30) * 60, service=c.get("service_min", 3) * 60,
                                size=int(sz)))

    orders.sort(key=lambda o: (o.release, o.window_end))
    for i, o in enumerate(orders):
        o.id = i
    return orders
