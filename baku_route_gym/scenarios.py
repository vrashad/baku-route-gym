"""Stress scenarios and fleet construction.

A scenario changes three things: traffic, the fleet (availability / speed of
vehicle types) and demand volume. Zones are taken from the city:
`center` is the closure area (F1 circuit in Baku), `hotspot:*` are junctions
that jam at evening peak (20 Yanvar, Koroglu, ...).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .city import City
from .demand import hhmm
from .traffic import Closure, Hotspot, StressedTraffic, SyntheticTraffic, TrafficProvider
from .types import PROFILES, Courier


@dataclass
class Scenario:
    name: str
    description: str
    traffic_kwargs: dict = field(default_factory=dict)
    hotspot_multiplier: float | None = None     # applied to every hotspot:* zone
    hotspot_hours: tuple[float, float] = (16.5, 20.5)
    closure_zone: str | None = None
    closure_hours: tuple[float, float] = (0.0, 24.0)
    availability: dict[str, float] = field(default_factory=dict)   # vehicle -> share on shift
    max_speed_factor: dict[str, float] = field(default_factory=dict)  # vehicle -> speed cap factor
    demand_factor: float = 1.0

    def closures(self) -> list[Closure]:
        return [Closure(self.closure_zone, self.closure_hours)] if self.closure_zone else []

    def on_top_of(self, base: TrafficProvider) -> TrafficProvider:
        """This scenario over real traffic: its closure and weather slowdown. Peaks and jammed
        junctions are already in the real traffic, so nothing is added for them."""
        factor = self.traffic_kwargs.get("global_factor", 1.0)
        return StressedTraffic(base, self.closures(), factor) if (self.closure_zone or factor != 1.0) else base

    def traffic(self, city: City) -> TrafficProvider:
        """Synthetic traffic, for a city without traffic files."""
        hs = []
        if self.hotspot_multiplier is not None:
            hs = [Hotspot(z, self.hotspot_multiplier, self.hotspot_hours)
                  for z in city.zones if z.startswith("hotspot:")]
        return SyntheticTraffic(hotspots=hs, closures=self.closures(), **self.traffic_kwargs)


SCENARIOS: dict[str, Scenario] = {
    "normal": Scenario("normal", "Ordinary weekday", traffic_kwargs=dict(peak_strength=0.7)),
    "evening_peak": Scenario(
        "evening_peak", "Heavy evening peak with jammed junctions",
        traffic_kwargs=dict(peak_strength=1.25), hotspot_multiplier=0.45),
    "f1_closure": Scenario(
        "f1_closure", "City centre closed (F1 weekend), normal traffic elsewhere, spill-over jams",
        traffic_kwargs=dict(peak_strength=0.9), hotspot_multiplier=0.6, hotspot_hours=(9, 22),
        closure_zone="center"),
    "storm": Scenario(
        "storm", "Strong wind + rain: everything slower, fewer mopeds, more orders",
        traffic_kwargs=dict(peak_strength=1.0, global_factor=0.8),
        availability={"moped": 0.6}, max_speed_factor={"moped": 0.7}, demand_factor=1.2),
}


def build_fleet(fleet_cfg: list[dict], scenario: Scenario) -> list[Courier]:
    couriers: list[Courier] = []
    for entry in fleet_cfg:
        base = PROFILES[entry["vehicle"]]
        f = scenario.max_speed_factor.get(base.name, 1.0)
        prof = replace(base, max_speed_kmh=base.max_speed_kmh * f,
                       capacity=entry.get("capacity", base.capacity)) if (f != 1.0 or "capacity" in entry) else base
        n = round(entry["count"] * scenario.availability.get(base.name, 1.0))
        s0, s1 = hhmm(entry["shift"][0]), hhmm(entry["shift"][1])
        for _ in range(n):
            couriers.append(Courier(len(couriers), entry["hub"], prof, s0, s1, available_at=s0))
    return couriers
