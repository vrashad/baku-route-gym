"""Business metrics of a simulated day."""
from __future__ import annotations

import numpy as np

from .env import Results
from .types import Mode, OrderStatus


def _order_block(orders) -> dict:
    n = len(orders)
    if n == 0:
        return {}
    dl = [o for o in orders if o.status == OrderStatus.DELIVERED]
    late = np.array([o.lateness / 60 for o in dl]) if dl else np.zeros(0)
    out = dict(
        orders=n,
        delivered=len(dl),
        failed=n - len(dl),
        on_time_rate=round(sum(o.on_time for o in dl) / n, 4),   # failed count as not on time
        late_orders=int((late > 0).sum()),
        mean_lateness_min=round(float(late[late > 0].mean()), 2) if (late > 0).any() else 0.0,
        p95_lateness_min=round(float(np.percentile(late, 95)), 2) if len(late) else 0.0,
    )
    lead = np.array([(o.delivered_at - o.release) / 60 for o in dl if o.mode == Mode.ON_DEMAND])
    if len(lead):
        out.update(click_to_door_mean_min=round(float(lead.mean()), 2),
                   click_to_door_p95_min=round(float(np.percentile(lead, 95)), 2))
    return out


def summarize(res: Results) -> dict:
    orders, couriers = res.orders, res.couriers
    shift = sum(c.shift_end - c.shift_start for c in couriers) or 1.0
    trips = sum(c.trips for c in couriers)
    delivered = sum(o.status == OrderStatus.DELIVERED for o in orders)
    s = dict(res.meta)
    s.update(_order_block(orders))
    s.update(
        couriers=len(couriers),
        trips=trips,
        orders_per_trip=round(delivered / trips, 2) if trips else 0.0,
        fleet_km=round(sum(c.distance_m for c in couriers) / 1000, 1),
        km_per_order=round(sum(c.distance_m for c in couriers) / 1000 / max(delivered, 1), 2),
        utilization=round(sum(c.busy_time for c in couriers) / shift, 3),
        invalid_actions=res.invalid_actions,
        decision_seconds=round(res.decision_seconds, 2),
    )
    if res.trips:   # how far reality drifted from the planner's estimate of each trip
        r = np.array([act / plan for plan, act in res.trips if plan > 0])
        s.update(trip_actual_vs_plan=round(float(np.median(r)), 3),
                 trip_actual_vs_plan_p90=round(float(np.percentile(r, 90)), 3))
    for m in Mode:
        sub = [o for o in orders if o.mode == m]
        if sub:
            s[m.value] = _order_block(sub)
    return s


def order_records(res: Results) -> list[dict]:
    """Flat per-order table for analysis / replay."""
    return [dict(id=o.id, mode=o.mode.value, node=o.node, release=o.release, window_start=o.window_start,
                 window_end=o.window_end, status=o.status.value, hub=o.hub_id, courier=o.courier_id,
                 dispatched_at=o.dispatched_at, delivered_at=o.delivered_at,
                 lateness_min=round(o.lateness / 60, 2)) for o in res.orders]
