"""Forecast vs actual traffic: how one simulated day differs from the typical profile.

The planner sees the *forecast* (a typical-day provider, e.g. the typical profile
of the day type). Couriers drive on the *actual* traffic:

    actual multiplier = clip(forecast multiplier x deviation factor, 0.05, 1)

A `DayDeviation` produces that factor per edge and time bucket for one day; it is
re-drawn from the run seed on every `DeliveryEnv.reset`, so the same seed gives
the same day. `FittedDeviation` draws days from a saved day model
(day_model.py); `RandomDeviation` needs no data. Anything with
the same two methods (`reset`, `factors`) can be plugged in.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .city import ROAD_CLASSES, City
from .traffic import TrafficProvider

H = 3600.0


class DayDeviation(ABC):
    """Ratio actual / forecast of the speed multiplier, per edge and bucket, for one day."""

    @abstractmethod
    def reset(self, city: City, seed: int, bucket_seconds: float) -> None:
        """Draw a new day."""

    @abstractmethod
    def factors(self, city: City, bucket: int) -> np.ndarray:
        """Shape (E,), values > 0; 1 = the day goes as forecast."""


@dataclass
class Incident:
    """A local jam (accident, road works, event): speed x `factor` at the centre,
    fading linearly to no effect at `radius_m`, between `start` and `end` (seconds)."""
    x: float
    y: float
    radius_m: float
    start: float
    end: float
    factor: float


@dataclass
class RandomDeviation(DayDeviation):
    """Random day built from four parts (log-normal, median 1 for the first three):

    day     - one factor for the whole city (weather, school holidays, ...)
    area    - districts drift slower/faster during the day: a field on a grid of
              `cell_m` cells, smooth in space (bilinear) and in time (AR(1) with
              correlation time `area_hours`)
    street  - fixed per edge for the day
    incidents - Poisson number of local jams on main roads

    Needs no data; the sizes are assumptions, set them to match your city.
    """
    day_sigma: float = 0.015
    area_sigma: float = 0.035
    cell_m: float = 2000.0
    area_hours: float = 1.5
    street_sigma: float = 0.10
    incidents_per_hour: float = 0.5
    incident_factor: tuple[float, float] = (0.3, 0.7)
    incident_radius_m: tuple[float, float] = (200.0, 600.0)
    incident_minutes: tuple[float, float] = (20.0, 90.0)
    horizon_hours: float = 30.0          # a day plus the drain after it
    incident_classes: tuple[str, ...] = ("motorway", "trunk", "primary", "secondary")
    incidents: list[Incident] = field(default_factory=list, init=False)

    def reset(self, city: City, seed: int, bucket_seconds: float) -> None:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xDA7]))
        self.bucket_seconds = float(bucket_seconds)
        self.n_buckets = int(np.ceil(self.horizon_hours * H / self.bucket_seconds))
        mx, my = city.edge_midpoints()

        self._day = rng.normal(0.0, self.day_sigma)
        self._street = rng.normal(0.0, self.street_sigma, city.n_edges)

        # area field on grid corners, AR(1) in time, stationary with sd area_sigma
        x0, y0 = mx.min(), my.min()
        nx = int(np.ceil((mx.max() - x0) / self.cell_m)) + 2
        ny = int(np.ceil((my.max() - y0) / self.cell_m)) + 2
        phi = np.exp(-self.bucket_seconds / (self.area_hours * H)) if self.area_hours > 0 else 0.0
        f = np.empty((self.n_buckets, ny * nx))
        f[0] = rng.normal(0.0, self.area_sigma, ny * nx)
        for b in range(1, self.n_buckets):
            f[b] = phi * f[b - 1] + rng.normal(0.0, self.area_sigma * np.sqrt(1 - phi ** 2), ny * nx)
        self._area = f
        gx, gy = (mx - x0) / self.cell_m, (my - y0) / self.cell_m
        ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
        fx, fy = gx - ix, gy - iy
        self._corners = np.stack([iy * nx + ix, iy * nx + ix + 1, (iy + 1) * nx + ix, (iy + 1) * nx + ix + 1])
        self._weights = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])

        # incidents on main roads, uniform over the horizon
        cls = np.isin(city.edge_class, [ROAD_CLASSES.index(c) for c in self.incident_classes])
        where = np.flatnonzero(cls) if cls.any() else np.arange(city.n_edges)
        p = city.edge_length[where] / city.edge_length[where].sum()
        n = rng.poisson(self.incidents_per_hour * self.horizon_hours)
        self.incidents = []
        for e in rng.choice(where, size=n, p=p):
            start = rng.uniform(0.0, self.horizon_hours * H)
            self.incidents.append(Incident(
                float(mx[e]), float(my[e]), float(rng.uniform(*self.incident_radius_m)),
                start, start + rng.uniform(*self.incident_minutes) * 60, float(rng.uniform(*self.incident_factor))))
        self._inc_edges = []
        for inc in self.incidents:
            d = np.hypot(mx - inc.x, my - inc.y)
            idx = np.flatnonzero(d < inc.radius_m)
            self._inc_edges.append((idx, 1.0 - (1.0 - inc.factor) * (1.0 - d[idx] / inc.radius_m)))

    def factors(self, city: City, bucket: int) -> np.ndarray:
        b = min(max(bucket, 0), self.n_buckets - 1)
        area = (self._area[b][self._corners] * self._weights).sum(axis=0)
        out = np.exp(self._day + area + self._street)
        t0, t1 = bucket * self.bucket_seconds, (bucket + 1) * self.bucket_seconds
        for inc, (idx, slow) in zip(self.incidents, self._inc_edges):
            if inc.start < t1 and inc.end > t0:
                out[idx] *= slow
        return out


class ActualTraffic(TrafficProvider):
    """Forecast provider x day deviation: the traffic couriers actually drive on."""

    def __init__(self, forecast: TrafficProvider, deviation: DayDeviation):
        self.forecast = forecast
        self.deviation = deviation
        self.bucket_seconds = forecast.bucket_seconds

    def free_flow_kmh(self, city: City) -> np.ndarray:
        return self.forecast.free_flow_kmh(city)

    def multipliers(self, city: City, bucket: int) -> np.ndarray:
        m = self.forecast.multipliers(city, bucket) * self.deviation.factors(city, bucket)
        return np.clip(m, 0.05, 1.0)


DEVIATIONS = {"none": None, "random": RandomDeviation}


def make_deviation(name: str | None, **kw) -> DayDeviation | None:
    """'none' | 'random' | 'fitted' (needs model=<DayModel or path>, optional day_type=)."""
    if name in (None, "none"):
        return None
    if name not in DEVIATIONS:
        raise ValueError(f"unknown deviation model {name!r}, choose from {sorted(DEVIATIONS)}")
    return DEVIATIONS[name](**kw) if name == "fitted" else DEVIATIONS[name]()


class FittedDeviation(DayDeviation):
    """Days drawn from a saved `day_model.DayModel`.

    actual seconds / typical seconds on a street =
        exp(hour[type, t] + street[type, t, edge] + city[t] + district[t, cell] + neighbourhood[t, cell])

    The first two are fixed (the systematic gap between the typical profile and reality);
    the last three are drawn per day: AR(1) in time, constant inside a grid cell.
    `random=False` keeps only the systematic part.
    """

    def __init__(self, model, day_type: str = "weekday", random: bool = True, horizon_hours: float = 30.0):
        from .day_model import DayModel
        self.model = model if isinstance(model, DayModel) else DayModel.load(model)
        if day_type not in self.model.hour:
            raise ValueError(f"the day model has no {day_type!r} (it has {sorted(self.model.hour)})")
        self.day_type, self.random, self.horizon_hours = day_type, random, horizon_hours
        self._tick_s = np.array([int(t[:2]) * 3600 + int(t[3:]) * 60 for t in self.model.ticks], float)

    def _ar1(self, rng, n_buckets: int, n: int, sd: float, phi30: float) -> np.ndarray:
        phi = phi30 ** (self.bucket_seconds / 1800.0) if phi30 > 0 else 0.0
        f = np.empty((n_buckets, n), np.float32)
        f[0] = rng.normal(0.0, sd, n)
        for b in range(1, n_buckets):
            f[b] = phi * f[b - 1] + rng.normal(0.0, sd * np.sqrt(1 - phi ** 2), n)
        return f

    def reset(self, city: City, seed: int, bucket_seconds: float) -> None:
        from .day_model import _cells
        m = self.model
        if m.street[self.day_type].shape[1] != city.n_edges:
            raise ValueError("the day model was made for a different graph")
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xF177]))
        self.bucket_seconds = float(bucket_seconds)
        self.n_buckets = int(np.ceil(self.horizon_hours * H / self.bucket_seconds))
        if not self.random:
            return
        # the fixed part already holds the mean of real days, so the random part must
        # leave mean travel time unchanged: E[exp(noise - var / 2)] = 1
        self._bias = 0.5 * (m.city_sd ** 2 + m.slow_sd ** 2 + m.fast_sd ** 2)
        self._city = self._ar1(rng, self.n_buckets, 1, m.city_sd, m.city_phi)[:, 0]
        self._cell, self._field = [], []
        for cell_m, sd, phi in ((m.slow_cell_m, m.slow_sd, m.slow_phi), (m.fast_cell_m, m.fast_sd, m.fast_phi)):
            cid, nx, ny = _cells(city, cell_m)
            self._cell.append(cid)
            self._field.append(self._ar1(rng, self.n_buckets, nx * ny, sd, phi))

    def _fixed(self, seconds: float) -> np.ndarray:
        """hour + street part at a time of day; between 23:00 and 07:00 it moves linearly
        from the last tick of the evening to the first tick of the morning."""
        ts, day = self._tick_s, 24 * H
        t = seconds % day
        if t < ts[0]:
            t += day
        xs = np.r_[ts, ts[0] + day]
        k = min(int(np.searchsorted(xs, t, side="right")) - 1, len(xs) - 2)
        w = (t - xs[k]) / (xs[k + 1] - xs[k])
        i, j = k % len(ts), (k + 1) % len(ts)
        hour, street = self.model.hour[self.day_type], self.model.street[self.day_type]
        return (hour[i] * (1 - w) + hour[j] * w
                + street[i].astype(np.float32) * (1 - w) + street[j].astype(np.float32) * w)

    def log_seconds(self, city: City, bucket: int) -> np.ndarray:
        """(E,) log(actual seconds / typical seconds)."""
        y = self._fixed((bucket + 0.5) * self.bucket_seconds)
        if self.random:
            b = min(max(bucket, 0), self.n_buckets - 1)
            y = y + (self._city[b] - self._bias)
            for cid, f in zip(self._cell, self._field):
                y = y + f[b][cid]
        return y

    def factors(self, city: City, bucket: int) -> np.ndarray:
        return np.exp(-self.log_seconds(city, bucket))


DEVIATIONS["fitted"] = FittedDeviation
