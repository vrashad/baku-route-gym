"""Day model: how an actual day differs from the typical profile of its day type.

log(actual seconds / typical seconds) on a street is the sum of

    hour     hour[type, tick]           the whole city at that time of day, the same every day
    street   street[type, tick, edge]   this street around that time, the same every day
    day      drawn per day              a city-wide part, a district part and a neighbourhood
                                        part, each AR(1) in time with its own size and memory

The first two are a systematic gap between the typical profile and the actual day, so a
generated day always has them; only the third is random. The planner still sees the
typical profile. `FittedDeviation` (deviations.py) draws days from a saved model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .city import City


def _cells(city: City, cell_m: float, edges: np.ndarray | None = None) -> tuple[np.ndarray, int, int]:
    """Grid cell id of every edge midpoint (or of `edges`), and the grid shape (nx, ny)."""
    mx, my = city.edge_midpoints()
    nx = int((mx.max() - mx.min()) // cell_m) + 1
    ny = int((my.max() - my.min()) // cell_m) + 1
    cid = ((mx - mx.min()) // cell_m).astype(np.int64) * ny + ((my - my.min()) // cell_m).astype(np.int64)
    return (cid if edges is None else cid[edges]), nx, ny


@dataclass
class DayModel:
    ticks: list[str]
    hour: dict[str, np.ndarray]           # day type -> (S,) log(actual / typical) seconds, whole city
    street: dict[str, np.ndarray]         # day type -> (S, E) log ratio on top of `hour`, float16
    city_sd: float                        # day part shared by the whole city, AR(1) per 30 min
    city_phi: float
    slow_cell_m: float                    # district part
    slow_sd: float
    slow_phi: float
    fast_cell_m: float                    # neighbourhood part, short-lived
    fast_sd: float
    fast_phi: float
    report: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"hour_{t}": v.astype(np.float32) for t, v in self.hour.items()}
        arrays.update({f"street_{t}": v.astype(np.float16) for t, v in self.street.items()})
        params = dict(ticks=self.ticks, city_sd=self.city_sd, city_phi=self.city_phi,
                      slow_cell_m=self.slow_cell_m, slow_sd=self.slow_sd, slow_phi=self.slow_phi,
                      fast_cell_m=self.fast_cell_m, fast_sd=self.fast_sd, fast_phi=self.fast_phi,
                      types=list(self.hour), report=self.report)
        np.savez_compressed(path, params=json.dumps(params), **arrays)
        return path

    @staticmethod
    def load(path: str | Path) -> "DayModel":
        d = np.load(path)
        p = json.loads(str(d["params"]))
        return DayModel(p["ticks"], {t: d[f"hour_{t}"].astype(float) for t in p["types"]},
                        {t: d[f"street_{t}"] for t in p["types"]},
                        p["city_sd"], p["city_phi"], p["slow_cell_m"], p["slow_sd"], p["slow_phi"],
                        p["fast_cell_m"], p["fast_sd"], p["fast_phi"], p.get("report", {}))
