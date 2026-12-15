"""YAML config -> city / demand / fleet / sim settings."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .city import City, Zone, build_grid_city
from .demand import hhmm
from .env import SimConfig
from .types import Hub


def load_config(path: str | Path) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    cfg["_dir"] = path.parent
    return cfg


def place(city: City, c: dict) -> City:
    """Put the config's hubs and zones (lat / lon) on a street graph."""
    if not (c.get("hubs") or c.get("zones")):
        return city
    la0, lo0 = city.node_lat.mean(), city.node_lon.mean()

    def basis(lat, lon):                     # projected metres are a smooth function of lat / lon
        a, o = (np.atleast_1d(lat) - la0) * 10, (np.atleast_1d(lon) - lo0) * 10
        return np.c_[np.ones_like(a), a, o, a * a, a * o, o * o]

    coef = np.linalg.lstsq(basis(city.node_lat, city.node_lon), np.c_[city.node_x, city.node_y], rcond=None)[0]

    def xy(p):
        return (basis(p["lat"], p["lon"]) @ coef)[0]

    if c.get("hubs"):
        city.hubs = [Hub(k, city.nearest_node(*xy(h)), h.get("name", f"hub_{k}")) for k, h in enumerate(c["hubs"])]
    if c.get("zones"):
        city.zones = {z["name"]: Zone(z["name"], *map(float, xy(z)), float(z["radius_m"])) for z in c["zones"]}
    return city


def load_city(cfg: dict) -> City:
    c = cfg["city"]
    if c["type"] == "grid":
        return build_grid_city(size=c.get("size", 40), spacing=c.get("spacing", 150.0),
                               arterial_every=c.get("arterial_every", 8),
                               n_hubs=c.get("n_hubs", 3), seed=c.get("seed", 0))
    if c["type"] == "graph":
        return place(City.load(Path(cfg["_dir"]) / c["file"]), c)
    raise ValueError(f"unknown city type {c['type']}")


def sim_config(cfg: dict) -> SimConfig:
    s = cfg.get("sim", {})
    kw = {}
    for k in ("day_start", "day_end"):
        if k in s:
            kw[k] = hhmm(s[k])
    if "drain_hours" in s:
        kw["drain"] = s["drain_hours"] * 3600
    if "decision_interval_sec" in s:
        kw["decision_interval"] = float(s["decision_interval_sec"])
    return SimConfig(**kw)
