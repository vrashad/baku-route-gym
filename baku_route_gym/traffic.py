"""Traffic providers: a speed multiplier m in (0, 1] for every edge at time t.

m = 1 means free flow. A closed road is not removed from the graph (that would
make addresses unreachable); its multiplier drops to `closure_multiplier`, i.e.
the courier has to park and walk / push the moped through.

Providers
---------
SyntheticTraffic  - for cities without traffic files (gridville): hourly profile by
                    road class, hotspots, closures, global factor (weather).
SnapshotTraffic   - replays a recorded/calibrated array [n_buckets, n_edges],
                    e.g. built from your own courier GPS tracks.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .city import City

H = 3600.0


class TrafficProvider(ABC):
    bucket_seconds: float = 900.0  # travel times are constant inside a bucket

    def bucket(self, t: float) -> int:
        return int(t // self.bucket_seconds)

    def free_flow_kmh(self, city: City) -> np.ndarray:
        """Speed of each edge without congestion, (E,). Multipliers are relative to it.
        Default: the graph's speed."""
        return city.edge_speed_kmh

    @abstractmethod
    def multipliers(self, city: City, bucket: int) -> np.ndarray:
        """Speed multiplier per edge, shape (E,), values in (0, 1]."""


def _interp_hourly(profile: list[float], hour: float) -> float:
    """Linear interpolation of a 24-value hourly profile (value at hh:00)."""
    h0 = int(hour) % 24
    h1 = (h0 + 1) % 24
    f = hour - int(hour)
    return profile[h0] * (1 - f) + profile[h1] * f


# Arterial speed multiplier at each hour (00..23). Residential streets get
# half the slowdown. Rough shape of a Baku weekday.
DEFAULT_PROFILE = [1.0, 1.0, 1.0, 1.0, 1.0, 0.98, 0.9, 0.7, 0.55, 0.6, 0.75, 0.8,
                   0.78, 0.78, 0.8, 0.75, 0.65, 0.5, 0.45, 0.55, 0.7, 0.82, 0.92, 0.97]


@dataclass
class Hotspot:
    zone: str
    multiplier: float            # extra factor applied inside the zone
    hours: tuple[float, float]   # active between these hours (e.g. (16.5, 20))


@dataclass
class Closure:
    zone: str
    hours: tuple[float, float] = (0.0, 24.0)


@dataclass
class SyntheticTraffic(TrafficProvider):
    profile: list[float] = field(default_factory=lambda: list(DEFAULT_PROFILE))
    peak_strength: float = 1.0          # 0 = no congestion, 1 = profile as is, >1 harsher
    residential_share: float = 0.5      # share of the arterial slowdown felt on side streets
    global_factor: float = 1.0          # weather: multiplies everything
    hotspots: list[Hotspot] = field(default_factory=list)
    closures: list[Closure] = field(default_factory=list)
    closure_multiplier: float = 0.12    # ~walking speed on a closed 50 km/h road
    floor: float = 0.08
    bucket_seconds: float = 900.0

    def multipliers(self, city: City, bucket: int) -> np.ndarray:
        hour = (bucket + 0.5) * self.bucket_seconds / H
        slow = (1.0 - _interp_hourly(self.profile, hour)) * self.peak_strength
        art = city.is_arterial()
        m = np.where(art, 1.0 - slow, 1.0 - slow * self.residential_share)
        for hs in self.hotspots:
            if hs.hours[0] <= hour % 24 < hs.hours[1] and hs.zone in city.zones:
                m = np.where(city.edges_in_zone(hs.zone), m * hs.multiplier, m)
        m = m * self.global_factor
        for cl in self.closures:
            if cl.hours[0] <= hour % 24 < cl.hours[1] and cl.zone in city.zones:
                m = np.where(city.edges_in_zone(cl.zone), self.closure_multiplier, m)
        return np.clip(m, self.floor, 1.0)


class StressedTraffic(TrafficProvider):
    """Another provider's traffic with a scenario on top: closed zones and a global slowdown."""

    def __init__(self, base: TrafficProvider, closures: list[Closure] = (), global_factor: float = 1.0,
                 closure_multiplier: float = 0.12):
        self.base, self.closures = base, list(closures)
        self.global_factor, self.closure_multiplier = global_factor, closure_multiplier
        self.bucket_seconds = base.bucket_seconds

    def free_flow_kmh(self, city: City) -> np.ndarray:
        return self.base.free_flow_kmh(city)

    def multipliers(self, city: City, bucket: int) -> np.ndarray:
        m = self.base.multipliers(city, bucket) * self.global_factor
        hour = (bucket + 0.5) * self.bucket_seconds / H % 24
        for cl in self.closures:
            if cl.hours[0] <= hour < cl.hours[1] and cl.zone in city.zones:
                m = np.where(city.edges_in_zone(cl.zone), np.minimum(m, self.closure_multiplier), m)
        return np.clip(m, 0.05, 1.0)


class SnapshotTraffic(TrafficProvider):
    """Replay multipliers from an .npz with `multipliers` [n_buckets, E] and `bucket_seconds`,
    optionally `free_flow_kmh` [E] (the streets' real free-flow speed the multipliers refer to;
    without it the graph's speed is used)."""

    def __init__(self, path: str):
        d = np.load(path)
        self.data = d["multipliers"].astype(float)
        self.bucket_seconds = float(d["bucket_seconds"])
        self.free_flow = d["free_flow_kmh"].astype(float) if "free_flow_kmh" in d.files else None

    def free_flow_kmh(self, city: City) -> np.ndarray:
        if self.free_flow is None:
            return city.edge_speed_kmh
        if len(self.free_flow) != city.n_edges:
            raise ValueError("snapshot was recorded for a different graph")
        return self.free_flow

    def multipliers(self, city: City, bucket: int) -> np.ndarray:
        if self.data.shape[1] != city.n_edges:
            raise ValueError("snapshot was recorded for a different graph")
        return np.clip(self.data[bucket % len(self.data)], 0.05, 1.0)

    @staticmethod
    def record(provider: TrafficProvider, city: City, path: str, n_buckets: int | None = None) -> None:
        """Freeze any provider into a replayable file (one value per bucket per edge)."""
        n = n_buckets or int(24 * H // provider.bucket_seconds)
        arr = np.stack([provider.multipliers(city, b) for b in range(n)]).astype(np.float32)
        np.savez_compressed(path, multipliers=arr, bucket_seconds=provider.bucket_seconds,
                            free_flow_kmh=np.asarray(provider.free_flow_kmh(city), np.float32))
