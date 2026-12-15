# Baku Route Gym

Open-source simulator and benchmark for last-mile delivery. It covers:

* **on-demand delivery** (quick commerce, "30 minutes from order"),
* **slot delivery** (booked windows such as 16:00–19:00),
* **mixed days** where both types share the same couriers,
* **multi-order routes**: plug in a routing model (OR, ML or RL) and compare it with the baselines under the same traffic and stress conditions.

Baku is the built-in flagship city: its street graph and street-by-street traffic are in the repository and everything runs offline. The synthetic city `gridville` is for tests and quick experiments.

## One model for both delivery types

Every order is *an order with a delivery window that appears during the day*:

| | released (platform learns about it) | window |
|---|---|---|
| on-demand | at order time | `[order time, order time + SLA]` |
| slot | at slot cut-off (e.g. 2 h before) | the booked slot |

Strategies and route models see only `release / ready / window_start / window_end / size`, so the same algorithm runs in any mode. Arriving before `window_start` means the courier waits. Arriving after `window_end` counts as late.

## Quick start

```bash
pip install -e ".[dev]"            # numpy, scipy, simpy, pyvrp, pyyaml
pytest -q                          # ~10 s

python -m baku_route_gym run --scenario evening_peak --mode mixed --strategy insertion
python -m baku_route_gym compare --scenarios normal,evening_peak,storm --modes on_demand,slot,mixed \
       --strategies fifo,greedy,insertion,vrp --seeds 1,2,3 --out results/compare.csv
```

## Commands

| command | what it does |
|---|---|
| `run` | simulate one day; `--out dir` also saves metrics JSON and a per-order CSV |
| `compare` | scenarios × modes × strategies × seeds → markdown table + CSV |
| `export-instances` | dump VRPTW snapshots of a simulated day (offline route-model benchmark) |
| `bench` | score route solvers on exported instances |
| `record-traffic` | freeze a scenario's traffic into a replayable `.npz` |
| `render-demo` | one hub, its couriers and orders on the real streets in an evening peak: tracker-style HTML page → `data/viz/<city>_demo.html` |
| `render-traffic` | one self-contained HTML page (no libraries, works offline) animating the typical traffic of a day on the main roads, per day type → `data/viz/<city>_traffic.html` |

Common flags: `--config`, `--scenario`, `--mode on_demand|slot|mixed`, `--seed`, `--demand-factor 1.7` (stress a single-mode day), `--traffic-snapshot file.npz`, `--date 2026-12-12` or `--day-type saturday` (typical traffic of that day type as the forecast; default for Baku: a weekday), `--deviations fitted|random|none` (how the actual day differs from the forecast; default: `fitted` for Baku, `random` for a city without a day model).

## Architecture

```
City (graph, hubs, demand weights, zones)
  └─ TrafficProvider ── SyntheticTraffic (gridville: profiles, hotspots, closures, weather)
  │                  └─ SnapshotTraffic  (replay a recorded array)
  └─ TravelTimeOracle  time-dependent fastest paths (scipy Dijkstra, cached per 15-min bucket)
DayDeviation          actual / forecast per edge and bucket, drawn per seed (FittedDeviation from a saved day model, RandomDeviation without)
DeliveryEnv (SimPy)   orders appear → strategy.decide(obs) every 60 s → couriers drive, wait, hand over
  ├─ oracle            forecast: what strategies see
  └─ actual_oracle     forecast x deviation: what couriers drive
  └─ Strategy
       ├─ FIFOStrategy                 one order per trip (no batching reference)
       └─ RollingHorizonStrategy(solver)
            snapshot → VRPTWInstance → solver.solve() → commit routes that must leave now
            solvers: nearest | insertion | pyvrp | your own
metrics.summarize      on-time rate, click-to-door p95, lateness, orders/trip, km/order, utilization
```

### Route models: one interface, offline and online

A route model implements a single method:

```python
from baku_route_gym.solvers import Solver, Route, VRPTWInstance

class MySolver(Solver):
    name = "mine"
    def solve(self, inst: VRPTWInstance, time_limit: float = 1.0) -> list[Route]:
        ...  # inst.matrices, tw_early/tw_late, ready, demand, service, vehicle_types
```

The same class works in both settings:

```bash
# offline: fixed instances, no graph needed, fast iteration / training data
python -m baku_route_gym export-instances --scenario evening_peak --n 200 --out data/instances
PYTHONPATH=examples python -m baku_route_gym bench --instances data/instances \
    --solvers insertion,pyvrp,my_solver:EDDSolver

# online: the full day, with plan-vs-reality gaps (traffic changes after departure)
PYTHONPATH=examples python -m baku_route_gym compare --strategies insertion,my_solver:EDDSolver
```

`VRPTWInstance` is plain JSON (time matrices per vehicle profile, multi-depot, heterogeneous fleet, couriers that are still returning appear with `available_from`). See `examples/my_solver.py`.

Note: exported instances use the planning deadlines, which are tightened by the strategy's `safety_margin` (180 s by default, stored in `meta`).

### Dispatch policies and RL: step API

```python
from baku_route_gym import DeliveryEnv, Dispatch
env = DeliveryEnv(city, cfg["demand"], cfg["fleet"], mode="mixed", scenario="storm")
obs = env.reset(seed=1)
done = False
while not done:
    actions = my_policy(obs)          # list[Dispatch(courier_id, [order ids in visit order])]
    obs, reward, done, info = env.step(actions)   # reward = -lateness_min - 60 * failed
```

Holding orders (returning `[]`) is allowed and is how batching happens. Invalid actions are skipped and counted in the `invalid_actions` metric. A Gymnasium wrapper with fixed observation and action spaces is not included yet: the action space is combinatorial, so the encoding depends on your model.

## Scenarios

| name | traffic | fleet | demand |
|---|---|---|---|
| `normal` | weekday profile, mild peaks | as configured | ×1 |
| `evening_peak` | strong peaks, `hotspot:*` junctions ×0.45 at 16:30–20:30 | | ×1 |
| `f1_closure` | `center` zone closed all day (couriers walk), spill-over jams 9–22 | | ×1 |
| `storm` | everything ×0.8 | 60 % of mopeds, mopeds max speed ×0.7 | ×1.2 |

The traffic column describes the synthetic traffic of `gridville`. In Baku a scenario is put on top of the real traffic: `f1_closure` closes the `center` zone, `storm` slows everything to ×0.8 (an assumption), and nothing is added for peaks and jammed junctions, because they are already in the data. So in Baku `evening_peak` equals `normal`.

Vehicle profiles: a moped has capacity 4, a 45 km/h cap and feels 50 % of congestion. A car has capacity 12 and is fully exposed to jams.

## Baku

```bash
python -m baku_route_gym run --config configs/baku.yaml --date 2026-12-09
python -m baku_route_gym compare --config configs/baku.yaml --strategies fifo,insertion
```

* **Streets**: `data/baku.npz`, 39 089 nodes and 90 756 edges with length, road class, speed and lat/lon.
* **Hubs** in `configs/baku.yaml` are approximate placeholders: replace their lat/lon with real dark stores, they are put on the nearest street node. **Zones** are set the same way: each `hotspot:*` sits on the metro station of the same name, and `center` covers the Baku City Circuit.
* **Demand** is uniform over street nodes. For your own distribution set `city.demand_weight` (one weight per node).
* **Traffic** is real by default: `run` without flags drives a weekday; `--date` / `--day-type` pick another day type. Synthetic traffic is never used for Baku.

### Traffic files

The config names the files:

| config key | file | contents |
|---|---|---|
| `traffic.snapshots` | `data/traffic/baku_{weekday,saturday,sunday}.npz` | `multipliers` [buckets of the day, edges], speed / free-flow speed in (0, 1]; `bucket_seconds`, e.g. 900; optional `free_flow_kmh` [edges], the street's own free-flow speed |
| `traffic.day_model` | `data/traffic/baku_days.npz` | a saved `day_model.DayModel`: how actual days differ from the typical ones |

Edges are in the order of the city graph. `SnapshotTraffic.record` writes the first format from any `TrafficProvider`, `DayModel.save` the second. To use your own traffic, replace the files or point the config to others. One snapshot can also be passed directly with `--traffic-snapshot file.npz`.

Every vehicle drives a street's free-flow speed, capped by its own maximum: lights, turns and road quality slow a moped as much as a car. The multiplier is only the congestion, and a vehicle feels it through its `congestion_sensitivity` (car 1, moped 0.5: it filters through queues; an assumption, not measured).

### Seeing it

```
python -m baku_route_gym render-traffic --config configs/baku.yaml
```

writes `data/viz/baku_traffic.html` (about 6 MB): main roads coloured by speed / free-flow speed, both directions side by side, 15-minute steps with smooth playback, weekday / saturday / sunday, average speed and the share of jammed main roads, hover a street for its speed. Pan and zoom with the mouse. Open it from a local web server if the browser refuses a large local file (`python -m http.server --directory data/viz`).

```
python -m baku_route_gym render-demo --config configs/baku.yaml --hub narimanov
```

writes `data/viz/baku_demo.html` (about 1 MB): a small simulated evening (17:30–19:30, orders within 3.5 km of the hub, 6 mopeds and 2 cars, 22 orders an hour, 30-minute promise, `insertion` planner; all of it is set by flags). Couriers drive their actual paths street by street over the area's streets coloured by the traffic they drove in; orders appear, are taken (in the courier's colour) and turn green or red when handed over. The courier tracker lists every courier's status; select one to see its trip, the planner's ETA vs the actual arrival at each door, and its current leg next to the path with the fewest metres (dashed) in the same traffic. The info panel sums how much driving the traffic-aware paths saved. `DeliveryEnv.record_trace = True` keeps the same trace for your own analysis (`env.trace`: dispatches and legs with nodes and times).

### Forecast vs actual day

A planner never knows exactly how the day will drive. The simulator keeps two layers of traffic:

* **forecast** — what strategies see in `obs.oracle` (matrices, travel times): the typical profile of the day type (`--date` / `--day-type`, files from `traffic.snapshots` in the config), or `--traffic-snapshot`; in a city without traffic files, the scenario's synthetic traffic;
* **actual** — what couriers drive on: forecast multiplier × a deviation factor per edge and 15-minute bucket, capped at free flow. The deviation is drawn from the run seed, so the same seed gives the same day and different seeds give different days of the same type.

```
python -m baku_route_gym run --config configs/baku.yaml --date 2026-12-09 --seed 3
python -m baku_route_gym run --config configs/baku.yaml --day-type saturday --deviations none
```

`--date` picks `weekday`, `saturday` or `sunday`; public holidays (`baku_route_gym/days.py`, extend with `traffic.holidays` in the config) count as Sunday.

`--deviations fitted` draws days from the saved day model (`baku_route_gym/day_model.py`). The ratio of actual to typical travel time has three parts:

| part | what it is |
|---|---|
| hour | the whole city at that time of day, per day type; the same every day |
| street | this street around that time, per day type; the same every day |
| day | what differs from day to day, drawn from the seed: the whole city, 2 km districts and 500 m neighbourhoods, each with its own size and memory |

The first two are a systematic gap between the typical profile and the actual day: the planner does not know it. Between 23:00 and 07:00 they move linearly from the last evening value to the first morning value. Generated days are ordinary days: accidents, closures and weather are not modelled.

`--deviations random` needs no data. It multiplies four parts (`baku_route_gym/deviations.py`): one factor for the whole day (log-sd 0.015), districts on a 2 km grid that drift during the day (log-sd 0.035, correlation time 1.5 h, smooth between cells), a fixed factor per street (log-sd 0.10), and about one local jam per two hours on main roads (speed ×0.3–0.7 within 200–600 m for 20–90 min). The sizes are assumptions.

Any class with `reset(city, seed, bucket_seconds)` and `factors(city, bucket)` can be used instead (`DeliveryEnv(..., deviation=...)`); `none` makes couriers drive exactly the forecast.

`summarize` reports `trip_actual_vs_plan` (median over trips of actual duration / the planner-side estimate made at dispatch) and its 90th percentile. The estimate uses forecast traffic at the departure time for every leg, so it is not exactly 1 even with `--deviations none`.

### First results on the Baku graph

39 089 nodes, 90 756 edges. The hubs snap to roads within 90–180 m. One simulated day with `insertion` takes about 45 s.

| mode | demand | on-time | click-to-door p95, min | orders/trip | km/order | utilization | not delivered |
|---|---|---|---|---|---|---|---|
| mixed | ×1 | 0.20 (on-demand 0.14, slot 0.29) | 193 | 3.09 | 10.4 | 1.03 | 571 of 2704 |
| on_demand | ×1 | 0.37 | 64.3 | 1.85 | 13.1 | 0.86 | 0 |
| slot | ×1 | 0.98 | – | 2.80 | 14.2 | 0.79 | 0 |
| on_demand | ×1.7 | 0.09 | 151 | 2.89 | 9.8 | 1.04 | 257 of 2552 |
| slot | ×1.7 | 0.53 | – | 2.80 | 12.5 | 0.99 | 325 of 2041 |

Scenario `normal`, a weekday with real traffic, strategy `insertion`, seed 1. With `uniform` demand, orders are spread over the whole map: the median order is 7.2 km in a straight line from the nearest hub, and only 27 % of orders are within 5 km. That explains the 10–14 km per order and the many late orders: the placeholder hubs, fleet and demand do not fit each other in real traffic. Before reading these numbers as Baku results, add real hubs and your own demand weights, or limit each hub to its service radius.

## Baseline results (Gridville, mixed day, ~1200 orders, 35 couriers)

Synthetic traffic, as with `--deviations none`.

Seeds 1–2 for `fifo`, `greedy` and `insertion`; seed 1 for `vrp`.

| scenario | strategy | on-time | click-to-door p95, min | orders/trip | km/order |
|---|---|---|---|---|---|
| normal | fifo | 0.943 | 38.3 | 1.0 | 5.82 |
| normal | greedy (nearest) | 0.922 | 49.9 | 3.39 | 3.02 |
| normal | insertion | **1.000** | 26.7 | 3.37 | 2.61 |
| normal | vrp (PyVRP 0.15 s) | 0.962 | 31.9 | 3.41 | **1.58** |
| evening_peak | fifo | 0.904 | 55.2 | 1.0 | 5.88 |
| evening_peak | insertion | **1.000** | 26.7 | 3.20 | 2.62 |
| evening_peak | vrp | 0.966 | 30.7 | 3.25 | **1.62** |
| storm | fifo | 0.101 | 306 | 1.0 | 6.19 |
| storm | greedy (nearest) | 0.820 | 173 | 3.92 | 2.46 |
| storm | insertion | **0.910** | 38.7 | 3.85 | 2.38 |

The PyVRP baseline cuts driving by about 40 % but is late more often. It minimises duration under hard windows (relaxed for orders that are already doomed) and ignores lateness costs. Combining both is exactly what this benchmark is for. On offline instances (`bench`), PyVRP has the lowest cost (≈ 750 vs ≈ 1040 for insertion).

## Simplifications in v0.1

* A leg's travel time uses the traffic of the 15-minute bucket in which it starts.
* Couriers return to their hub between trips. Routes are not changed after departure.
* Every hub can serve every order (no per-hub stock).
* Hub-location optimisation, the Streamlit dashboard and map replay are planned next. The per-order CSV from `run --out` already has everything a replay needs.

## License

Apache-2.0 for code. The files in `data/traffic/` are data, not code, and are not covered by it. `data/baku.npz` contains information from OpenStreetMap, © OpenStreetMap contributors, available under the [ODbL](https://opendatacommons.org/licenses/odbl/1-0/).
