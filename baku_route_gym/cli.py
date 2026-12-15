"""Command line: python -m baku_route_gym <command> ...

  run               one simulated day, prints metrics (optionally saves JSON + orders CSV)
  compare           scenarios x modes x strategies x seeds -> table / CSV
  record-traffic    freeze a scenario's traffic into a replayable .npz
  export-instances  dump VRPTW snapshots from a simulated day (offline route-model benchmark)
  bench             score route solvers on exported instances
  render-traffic    self-contained HTML animation of the typical traffic over a day
  render-demo       one hub, its couriers and orders on the streets: tracker-style HTML animation
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .config import load_city, load_config, sim_config
from .days import DAY_TYPES, day_type
from .deviations import DEVIATIONS, make_deviation
from .env import DeliveryEnv
from .metrics import order_records, summarize
from .oracle import TravelTimeOracle
from .scenarios import SCENARIOS
from .solvers import VRPTWInstance, evaluate
from .strategies import make_solver, make_strategy
from .traffic import SnapshotTraffic

KEY_METRICS = ["on_time_rate", "click_to_door_p95_min", "mean_lateness_min", "orders_per_trip",
               "km_per_order", "utilization", "failed", "trip_actual_vs_plan", "decision_seconds"]


def forecast_snapshot(cfg, a) -> tuple[str | None, dict]:
    """Which .npz the planner's forecast comes from: --traffic-snapshot, or the typical
    profile of --date / --day-type via `traffic.snapshots` in the config (weekday if neither
    is given). None = the config has no traffic files, the scenario's synthetic traffic is used."""
    date, dt = getattr(a, "date", None), getattr(a, "day_type", None)
    if getattr(a, "traffic_snapshot", None):
        if date or dt:
            raise SystemExit("use either --traffic-snapshot or --date / --day-type")
        return a.traffic_snapshot, {}
    tr = cfg.get("traffic", {})
    if "snapshots" not in tr:
        if not (date or dt):
            return None, {}
        raise SystemExit("--date / --day-type need `traffic.snapshots` in the config")
    meta = {}
    if date:
        meta["date"] = date
        dt = dt or day_type(date, tr.get("holidays") or ())
    dt = dt or "weekday"
    meta["day_type"] = dt
    path = Path(cfg["_dir"]) / tr["snapshots"].format(day_type=dt)
    if not path.exists():
        raise SystemExit(f"no traffic file {path} (see Traffic files in README)")
    return str(path), meta


def day_model_path(cfg) -> Path | None:
    p = cfg.get("traffic", {}).get("day_model")
    return Path(cfg["_dir"]) / p if p else None


def deviation_for(cfg, a, meta):
    """--deviations: 'auto' = the fitted day model when the forecast is a typical profile
    of a day type and the model file exists, else a generic random day."""
    name = getattr(a, "deviations", "none")
    model = day_model_path(cfg)
    if name == "auto":
        name = "fitted" if meta.get("day_type") and model and model.exists() else "random"
    if name != "fitted":
        return make_deviation(name)
    if not meta.get("day_type"):
        raise SystemExit("--deviations fitted needs the typical profile of a day type, not --traffic-snapshot")
    if not (model and model.exists()):
        raise SystemExit("--deviations fitted needs `traffic.day_model` in the config (see README)")
    try:
        return make_deviation("fitted", model=model, day_type=meta["day_type"])
    except ValueError as e:
        raise SystemExit(str(e))


def _env(cfg, city, scenario, mode, a):
    oracle = None
    path, meta = forecast_snapshot(cfg, a)
    if path:
        sc = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
        oracle = TravelTimeOracle(city, sc.on_top_of(SnapshotTraffic(path)))
        meta["traffic"] = Path(path).name
    env = DeliveryEnv(city, cfg["demand"], cfg["fleet"], mode=mode, scenario=scenario,
                      sim_cfg=sim_config(cfg), oracle=oracle,
                      demand_factor=getattr(a, "demand_factor", 1.0),
                      deviation=deviation_for(cfg, a, meta))
    env.meta = meta
    return env


def cmd_run(a):
    cfg = load_config(a.config); city = load_city(cfg)
    env = _env(cfg, city, a.scenario, a.mode, a)
    res = env.run(make_strategy(a.strategy), seed=a.seed)
    s = summarize(res)
    print(json.dumps(s, indent=2, ensure_ascii=False))
    if a.out:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        stem = f"{a.scenario}_{a.mode}_{a.strategy}_s{a.seed}"
        (out / f"{stem}.json").write_text(json.dumps(s, indent=2, ensure_ascii=False))
        rec = order_records(res)
        with open(out / f"{stem}_orders.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rec[0])); w.writeheader(); w.writerows(rec)
        print(f"saved to {out}")


def cmd_compare(a):
    cfg = load_config(a.config); city = load_city(cfg)
    rows = []
    for sc in a.scenarios.split(","):
        for mode in a.modes.split(","):
            env = _env(cfg, city, sc, mode, a)   # shared travel-time cache
            for st in a.strategies.split(","):
                for seed in [int(x) for x in a.seeds.split(",")]:
                    t0 = time.time()
                    s = summarize(env.run(make_strategy(st), seed=seed))
                    s["wall_seconds"] = round(time.time() - t0, 1)
                    rows.append(s)
                    print(f"{sc:13s} {mode:9s} {st:10s} seed={seed} on_time={s['on_time_rate']:.3f} "
                          f"km/order={s['km_per_order']:.2f} ({s['wall_seconds']}s)", flush=True)
    # mean over seeds
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["scenario"], r["mode"], r["strategy"]), []).append(r)
    print("\n| scenario | mode | strategy | " + " | ".join(KEY_METRICS) + " |")
    print("|" + "---|" * (3 + len(KEY_METRICS)))
    for (sc, mode, st), rs in groups.items():
        vals = []
        for k in KEY_METRICS:
            v = [r[k] for r in rs if k in r]
            vals.append(f"{np.mean(v):.3g}" if v else "-")
        print(f"| {sc} | {mode} | {st} | " + " | ".join(vals) + " |")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        flat = [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows]
        keys = sorted({k for r in flat for k in r})
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(flat)
        print(f"\nsaved {a.out}")


def cmd_record_traffic(a):
    cfg = load_config(a.config); city = load_city(cfg)
    SnapshotTraffic.record(SCENARIOS[a.scenario].traffic(city), city, a.out)
    print(f"saved {a.out}")


def cmd_export_instances(a):
    cfg = load_config(a.config); city = load_city(cfg)
    env = _env(cfg, city, a.scenario, a.mode, a)
    strat = make_strategy(a.strategy)
    strat.snapshots = []
    env.run(strat, seed=a.seed)
    snaps = [s for s in strat.snapshots if s.n_clients >= a.min_clients]
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(len(snaps), size=min(a.n, len(snaps)), replace=False) if snaps else []
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for k, i in enumerate(sorted(pick)):
        inst = snaps[i]
        inst.meta.update(scenario=a.scenario, mode=a.mode, seed=a.seed, city=city.name)
        inst.save(out / f"{city.name}_{a.scenario}_{a.mode}_s{a.seed}_{k:04d}.json")
    print(f"exported {len(pick)} instances (of {len(snaps)} with >= {a.min_clients} clients) to {out}")


def cmd_bench(a):
    files = sorted(Path(a.instances).glob("*.json"))
    insts = [VRPTWInstance.load(f) for f in files]
    print(f"{len(insts)} instances, clients: min {min(i.n_clients for i in insts)}, "
          f"max {max(i.n_clients for i in insts)}")
    print("\n| solver | cost | duration_min | lateness_min | late_orders | unserved | sec/instance |")
    print("|---|---|---|---|---|---|---|")
    for name in a.solvers.split(","):
        solver = make_solver(name)
        agg, t = [], 0.0
        for inst in insts:
            t0 = time.perf_counter()
            routes = solver.solve(inst, a.time_limit)
            t += time.perf_counter() - t0
            agg.append(evaluate(inst, routes))
        m = {k: np.mean([x[k] for x in agg]) for k in agg[0]}
        print(f"| {name} | {m['cost']:.1f} | {m['duration_min']:.1f} | {m['lateness_min']:.2f} | "
              f"{m['late_orders']:.2f} | {m['unserved']:.2f} | {t / len(insts):.3f} |")


def cmd_render_traffic(a):
    from .viz import write_traffic_html
    cfg = load_config(a.config); city = load_city(cfg)
    pattern = cfg.get("traffic", {}).get("snapshots")
    if not pattern:
        raise SystemExit("render-traffic needs `traffic.snapshots` in the config")
    snaps = {dt: Path(cfg["_dir"]) / pattern.format(day_type=dt) for dt in DAY_TYPES}
    snaps = {dt: p for dt, p in snaps.items() if p.exists()}
    if not snaps:
        raise SystemExit(f"no traffic files for {pattern} (see Traffic files in README)")
    out = write_traffic_html(city, snaps, a.out or f"data/viz/{city.name}_traffic.html")
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB, day types: {', '.join(snaps)})")


def cmd_render_demo(a):
    from .demo import DemoConfig, demo_payload, run_demo
    from .viz import write_demo_html
    cfg = load_config(a.config); city = load_city(cfg)
    path, meta = forecast_snapshot(cfg, a)
    forecast = SnapshotTraffic(path) if path else SCENARIOS["normal"].traffic(city)
    dc = DemoConfig(hub=a.hub, radius_m=a.radius_km * 1000, start=a.start, end=a.end, mopeds=a.mopeds,
                    cars=a.cars, orders_per_hour=a.orders_per_hour, strategy=a.strategy, seed=a.seed)
    env, res = run_demo(city, forecast, dc, deviation_for(cfg, a, meta))
    res.meta.update(meta)
    p = demo_payload(env, res, dc)
    out = write_demo_html(p, a.out or f"data/viz/{city.name}_demo.html", title=f"{city.name.title()} delivery simulator")
    mt = p["meta"]
    print(f"{mt['orders']} orders, {mt['delivered']} delivered, {mt['on_time']} on time, "
          f"{len(p['legs'])} legs; saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="baku_route_gym")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, multi=False):
        sp.add_argument("--config", default="configs/gridville.yaml")
        sp.add_argument("--traffic-snapshot", default=None, help=".npz from record-traffic or your own")
        sp.add_argument("--date", default=None,
                        help="simulate this date (YYYY-MM-DD): forecast = typical traffic of its day type (default: a weekday)")
        sp.add_argument("--day-type", default=None, choices=list(DAY_TYPES),
                        help="like --date, but name the typical profile directly")
        sp.add_argument("--deviations", default="auto", choices=["auto"] + sorted(DEVIATIONS),
                        help="how the actual day differs from the forecast the planner sees: fitted = "
                             "saved day model, random = generic random day, none = couriers "
                             "drive exactly the forecast; auto = fitted if the config has a "
                             "day model, else random")
        sp.add_argument("--demand-factor", type=float, default=1.0,
                        help="scale order volume (e.g. 1.7 to stress a single-mode day)")
        if not multi:
            sp.add_argument("--scenario", default="normal", choices=list(SCENARIOS))
            sp.add_argument("--mode", default="mixed", choices=["on_demand", "slot", "mixed"])
            sp.add_argument("--strategy", default="insertion")
            sp.add_argument("--seed", type=int, default=1)

    sp = sub.add_parser("run"); common(sp); sp.add_argument("--out"); sp.set_defaults(fn=cmd_run)
    sp = sub.add_parser("compare"); common(sp, multi=True)
    sp.add_argument("--scenarios", default="normal,evening_peak,f1_closure,storm")
    sp.add_argument("--modes", default="on_demand,slot,mixed")
    sp.add_argument("--strategies", default="fifo,greedy,insertion")
    sp.add_argument("--seeds", default="1,2,3")
    sp.add_argument("--out"); sp.set_defaults(fn=cmd_compare)
    sp = sub.add_parser("record-traffic"); sp.add_argument("--config", default="configs/gridville.yaml")
    sp.add_argument("--scenario", default="normal", choices=list(SCENARIOS))
    sp.add_argument("--out", required=True); sp.set_defaults(fn=cmd_record_traffic)
    sp = sub.add_parser("export-instances"); common(sp)
    sp.add_argument("--n", type=int, default=100); sp.add_argument("--min-clients", type=int, default=5)
    sp.add_argument("--out", required=True); sp.set_defaults(fn=cmd_export_instances)
    sp = sub.add_parser("bench"); sp.add_argument("--instances", required=True)
    sp.add_argument("--solvers", default="nearest,insertion,pyvrp")
    sp.add_argument("--time-limit", type=float, default=1.0); sp.set_defaults(fn=cmd_bench)
    sp = sub.add_parser("render-traffic", help="HTML animation of typical traffic (traffic.snapshots)")
    sp.add_argument("--config", required=True)
    sp.add_argument("--out", default=None, help="default data/viz/<city>_traffic.html")
    sp.set_defaults(fn=cmd_render_traffic)
    sp = sub.add_parser("render-demo", help="HTML demo: one hub, couriers and orders on the streets")
    sp.add_argument("--config", required=True)
    sp.add_argument("--traffic-snapshot", default=None)
    sp.add_argument("--date", default=None); sp.add_argument("--day-type", default=None, choices=list(DAY_TYPES))
    sp.add_argument("--deviations", default="auto", choices=["auto"] + sorted(DEVIATIONS))
    sp.add_argument("--hub", default="0", help="hub name or index")
    sp.add_argument("--radius-km", type=float, default=3.5)
    sp.add_argument("--start", default="17:30"); sp.add_argument("--end", default="19:30")
    sp.add_argument("--mopeds", type=int, default=6); sp.add_argument("--cars", type=int, default=2)
    sp.add_argument("--orders-per-hour", type=float, default=22.0)
    sp.add_argument("--strategy", default="insertion"); sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--out", default=None, help="default data/viz/<city>_demo.html")
    sp.set_defaults(fn=cmd_render_demo)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
