"""Core data types.

All times are seconds since midnight of the simulated day; all distances are metres.

Both delivery modes are the same object: an order with a delivery window.
  * on-demand: window = [release, release + SLA], released during the day;
  * slot:      window = the booked slot, released at the slot cut-off.
A strategy never needs to know the mode explicitly; it is kept for metrics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Mode(str, Enum):
    ON_DEMAND = "on_demand"
    SLOT = "slot"


class OrderStatus(str, Enum):
    PENDING = "pending"        # released, not yet given to a courier
    DISPATCHED = "dispatched"  # on a courier's trip
    DELIVERED = "delivered"
    FAILED = "failed"          # not delivered by the end of the simulation


@dataclass
class Order:
    id: int
    node: int                  # graph node of the customer
    release: float             # when the platform learns about the order
    window_start: float        # earliest hand-over time (courier waits if early)
    window_end: float          # promised latest hand-over time
    mode: Mode
    prep: float = 300.0        # picking/packing time at the hub, counted from release
    service: float = 120.0     # hand-over time at the door
    size: int = 1              # capacity units
    # --- filled in by the simulator ---
    status: OrderStatus = OrderStatus.PENDING
    courier_id: int | None = None
    hub_id: int | None = None
    dispatched_at: float | None = None
    delivered_at: float | None = None

    @property
    def ready_at(self) -> float:
        return self.release + self.prep

    @property
    def lateness(self) -> float:
        if self.delivered_at is None:
            return 0.0
        return max(0.0, self.delivered_at - self.window_end)

    @property
    def on_time(self) -> bool:
        return self.delivered_at is not None and self.delivered_at <= self.window_end


@dataclass(frozen=True)
class VehicleProfile:
    """How a vehicle type experiences the road network.

    effective_speed = min(free_flow_speed, max_speed) * (1 - (1 - m) * congestion_sensitivity)
    where m in (0, 1] is the traffic speed multiplier of the edge and free_flow_speed comes
    from the traffic provider (the street's own speed if the traffic file has it, the graph's
    speed otherwise). Every vehicle drives the free-flow speed (lights, turns, road
    quality); `congestion_sensitivity` only scales the congestion part.
    """
    name: str
    capacity: int
    max_speed_kmh: float
    congestion_sensitivity: float  # 1.0 = stuck in traffic like a car, 0.5 = filters through


CAR = VehicleProfile("car", capacity=12, max_speed_kmh=90, congestion_sensitivity=1.0)
MOPED = VehicleProfile("moped", capacity=4, max_speed_kmh=45, congestion_sensitivity=0.5)
PROFILES = {p.name: p for p in (CAR, MOPED)}


@dataclass
class Hub:
    id: int
    node: int
    name: str = ""


@dataclass
class Courier:
    id: int
    hub_id: int
    profile: VehicleProfile
    shift_start: float
    shift_end: float
    # --- runtime state ---
    on_trip: bool = False
    available_at: float = 0.0  # when the courier is (or will be) back at the hub
    trips: int = 0
    busy_time: float = 0.0
    distance_m: float = 0.0

    def on_shift(self, t: float) -> bool:
        return self.shift_start <= t < self.shift_end


@dataclass
class Dispatch:
    """Send `courier_id` from its hub now, visiting `order_ids` in this order."""
    courier_id: int
    order_ids: list[int] = field(default_factory=list)
