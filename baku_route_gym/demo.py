"""A small, watchable day for demos: one hub, its couriers, orders around it.

`run_demo` simulates a few hours around one hub with the street-level trace switched
on; `demo_payload` turns it into what `viz.write_demo_html` animates: streets of the
area coloured by the traffic couriers actually drove, couriers moving along their real
paths, orders appearing and being delivered, and for every leg the fastest path with
traffic next to the path with the fewest metres (driven in the same traffic).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .city import City
from .demand import hhmm
from .deviations import DayDeviation
from .env import DeliveryEnv, SimConfig
from .oracle import TravelTimeOracle
from .strategies import make_strategy
from .traffic import TrafficProvider
from .types import OrderStatus


@dataclass
class DemoConfig:
    hub: str | int = 0
    radius_m: float = 3500.0          # orders come from within this distance of the hub
    start: str = "17:30"
    end: str = "19:30"                 # last orders; couriers finish their trips after it
    mopeds: int = 6
    cars: int = 2
    orders_per_hour: float = 22.0
    sla_min: float = 30.0
    prep_min: float = 4.0
    service_min: float = 2.0
    strategy: str = "insertion"
    seed: int = 1


def _hub_index(city: City, hub: str | int) -> int:
    if isinstance(hub, int) or str(hub).isdigit():
        return int(hub)
    names = [h.name for h in city.hubs]
    if hub not in names:
        raise ValueError(f"unknown hub {hub!r}, choose from {names}")
    return names.index(hub)


def run_demo(city: City, forecast: TrafficProvider, cfg: DemoConfig,
             deviation: DayDeviation | None = None) -> tuple[DeliveryEnv, object]:
    h = _hub_index(city, cfg.hub)
    hub_node = city.hubs[h].node
    d = np.hypot(city.node_x - city.node_x[hub_node], city.node_y - city.node_y[hub_node])
    local = replace(city, demand_weight=np.where(d <= cfg.radius_m, np.maximum(city.demand_weight, 1e-9), 0.0))
    t0, t1 = hhmm(cfg.start), hhmm(cfg.end)
    hours = (t1 - t0) / 3600
    demand = {"on_demand": dict(orders_per_day=cfg.orders_per_hour * hours, sla_min=cfg.sla_min,
                                prep_min=cfg.prep_min, service_min=cfg.service_min, sizes=[1],
                                hourly_profile=[1.0] * 24)}
    end_shift = f"{int((t1 + 7200) // 3600) % 24:02d}:00"
    fleet = [dict(hub=h, vehicle=v, count=n, shift=[cfg.start, end_shift])
             for v, n in (("moped", cfg.mopeds), ("car", cfg.cars)) if n]
    sim = SimConfig(day_start=t0, day_end=t1 + cfg.sla_min * 60, drain=3600.0, decision_interval=60.0)
    env = DeliveryEnv(local, demand, fleet, mode="on_demand", sim_cfg=sim,
                      oracle=TravelTimeOracle(local, forecast), deviation=deviation)
    env.record_trace = True
    res = env.run(make_strategy(cfg.strategy), seed=cfg.seed)
    res.meta.update(hub=city.hubs[h].name, strategy_name=cfg.strategy)
    return env, res


def demo_payload(env: DeliveryEnv, res, cfg: DemoConfig, view_margin: float = 1.5) -> dict:
    city, oracle = env.city, env.actual_oracle
    h = _hub_index(city, cfg.hub)
    hub_node = city.hubs[h].node
    hx, hy = city.node_x[hub_node], city.node_y[hub_node]
    legs = [e for e in env.trace if e["type"] == "leg"]
    dispatches = [e for e in env.trace if e["type"] == "dispatch"]

    # nodes to export: the area around the hub plus everything a courier drove through
    near = np.hypot(city.node_x - hx, city.node_y - hy) <= cfg.radius_m * view_margin
    keep = near.copy()
    for e in legs:
        keep[e["nodes"]] = True
    idx = np.flatnonzero(keep)
    remap = -np.ones(city.n_nodes, np.int64)
    remap[idx] = np.arange(len(idx))
    xs = np.round(city.node_x[idx] - hx, 1)
    ys = np.round(city.node_y[idx] - hy, 1)

    # streets of the area, coloured by the actual traffic in each bucket of the demo
    e_in = np.flatnonzero(near[city.edge_src] & near[city.edge_dst])
    tr = oracle.traffic
    b0 = tr.bucket(env.cfg.day_start)
    b1 = tr.bucket(env.cfg.day_end + env.cfg.drain) + 1
    mult = np.stack([tr.multipliers(city, b)[e_in] for b in range(b0, b1)])
    street_ff = np.minimum(tr.free_flow_kmh(city)[e_in], 90.0)

    # couriers
    couriers = []
    count = {}
    for c in res.couriers:
        count[c.profile.name] = count.get(c.profile.name, 0) + 1
        couriers.append(dict(id=c.id, vehicle=c.profile.name,
                             name=f"{c.profile.name.title()} {count[c.profile.name]}"))
    prof = {c.id: c.profile for c in res.couriers}

    out_legs = []
    for e in legs:
        nodes = np.asarray(e["nodes"])
        secs = np.asarray(e["times"]) - e["t0"]
        alt = oracle.shortest_path(int(nodes[0]), int(nodes[-1]))
        alt_secs = oracle.path_seconds(alt, e["t0"], prof[e["courier"]])
        out_legs.append(dict(courier=e["courier"], to=e["to"], t0=round(e["t0"], 1),
                             nodes=remap[nodes].tolist(), times=np.round(secs, 1).tolist(),
                             km=round(oracle.path_metres(nodes) / 1000, 2),
                             alt_nodes=remap[alt].tolist() if (remap[alt] >= 0).all() else [],
                             alt_s=round(float(alt_secs[-1]), 1), alt_km=round(oracle.path_metres(alt) / 1000, 2)))
    orders = [dict(id=o.id, n=int(remap[o.node]), release=round(o.release, 1), due=round(o.window_end, 1),
                   ready=round(o.ready_at, 1), courier=o.courier_id,
                   done=None if o.delivered_at is None else round(o.delivered_at, 1),
                   status=o.status.value) for o in res.orders]
    delivered = [o for o in res.orders if o.status == OrderStatus.DELIVERED]
    return dict(
        hub=dict(name=city.hubs[h].name, n=int(remap[hub_node])), x=xs.tolist(), y=ys.tolist(),
        streets=dict(src=remap[city.edge_src[e_in]].tolist(), dst=remap[city.edge_dst[e_in]].tolist(),
                     cls=city.edge_class[e_in].tolist(), ff=np.round(street_ff, 1).tolist(),
                     t0=b0 * tr.bucket_seconds, step=tr.bucket_seconds,
                     m=np.round(mult * 255).astype(np.uint8).tolist()),
        couriers=couriers, legs=out_legs, orders=orders,
        dispatches=[dict(t=round(d["t"], 1), courier=d["courier"], orders=d["orders"],
                         depart=round(d["depart"], 1), eta=[round(x, 1) for x in d["eta"]],
                         back=round(d["back"], 1)) for d in dispatches],
        t_start=env.cfg.day_start - 300, t_end=max([e["times"][-1] for e in legs] + [env.cfg.day_end]) + 300,
        meta=dict(res.meta, radius_km=cfg.radius_m / 1000, sla_min=cfg.sla_min,
                  orders=len(res.orders), delivered=len(delivered),
                  on_time=sum(o.on_time for o in delivered)),
    )
