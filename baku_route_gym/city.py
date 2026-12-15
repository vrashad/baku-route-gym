"""City = road graph + hubs + demand weights + named zones.

The graph is stored as flat numpy arrays so that travel-time computation can use
scipy's C Dijkstra (fast enough for a full Baku drive network, ~50-100k nodes).
Coordinates are projected metres (x, y). Real cities keep lat/lon too.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .types import Hub

# Free-flow speeds by road class, km/h (used when a street has no speed of its own).
ROAD_CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary", "residential", "other"]
DEFAULT_SPEED_KMH = {
    "motorway": 80, "trunk": 70, "primary": 60, "secondary": 50,
    "tertiary": 40, "residential": 30, "other": 25,
}
ARTERIAL = {"motorway", "trunk", "primary", "secondary"}


@dataclass
class Zone:
    """A named circle in projected metres (hotspot, closure area, ...)."""
    name: str
    x: float
    y: float
    radius: float

    def contains(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return (xs - self.x) ** 2 + (ys - self.y) ** 2 <= self.radius ** 2


@dataclass
class City:
    name: str
    node_x: np.ndarray            # (N,)
    node_y: np.ndarray            # (N,)
    edge_src: np.ndarray          # (E,) int
    edge_dst: np.ndarray          # (E,) int
    edge_length: np.ndarray       # (E,) metres
    edge_class: np.ndarray        # (E,) int index into ROAD_CLASSES
    edge_speed_kmh: np.ndarray    # (E,) free-flow speed
    hubs: list[Hub]
    demand_weight: np.ndarray     # (N,) unnormalised probability of an order at node
    zones: dict[str, Zone] = field(default_factory=dict)
    node_lat: np.ndarray | None = None
    node_lon: np.ndarray | None = None

    @property
    def n_nodes(self) -> int:
        return len(self.node_x)

    @property
    def n_edges(self) -> int:
        return len(self.edge_src)

    def edge_midpoints(self) -> tuple[np.ndarray, np.ndarray]:
        return ((self.node_x[self.edge_src] + self.node_x[self.edge_dst]) / 2,
                (self.node_y[self.edge_src] + self.node_y[self.edge_dst]) / 2)

    def edges_in_zone(self, zone_name: str) -> np.ndarray:
        mx, my = self.edge_midpoints()
        return self.zones[zone_name].contains(mx, my)

    def nearest_node(self, x: float, y: float) -> int:
        return int(np.argmin((self.node_x - x) ** 2 + (self.node_y - y) ** 2))

    def is_arterial(self) -> np.ndarray:
        idx = [ROAD_CLASSES.index(c) for c in ARTERIAL]
        return np.isin(self.edge_class, idx)

    # ---------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = dict(
            node_x=self.node_x, node_y=self.node_y, edge_src=self.edge_src,
            edge_dst=self.edge_dst, edge_length=self.edge_length,
            edge_class=self.edge_class, edge_speed_kmh=self.edge_speed_kmh,
            demand_weight=self.demand_weight,
        )
        if self.node_lat is not None:
            arrays.update(node_lat=self.node_lat, node_lon=self.node_lon)
        meta = dict(
            name=self.name,
            hubs=[h.__dict__ for h in self.hubs],
            zones={k: z.__dict__ for k, z in self.zones.items()},
        )
        np.savez_compressed(path, meta=json.dumps(meta), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "City":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        return cls(
            name=meta["name"],
            node_x=d["node_x"], node_y=d["node_y"],
            edge_src=d["edge_src"], edge_dst=d["edge_dst"],
            edge_length=d["edge_length"], edge_class=d["edge_class"],
            edge_speed_kmh=d["edge_speed_kmh"], demand_weight=d["demand_weight"],
            hubs=[Hub(**h) for h in meta["hubs"]],
            zones={k: Zone(**z) for k, z in meta["zones"].items()},
            node_lat=d["node_lat"] if "node_lat" in d else None,
            node_lon=d["node_lon"] if "node_lon" in d else None,
        )


def build_grid_city(size: int = 40, spacing: float = 150.0, arterial_every: int = 8,
                    n_hubs: int = 3, seed: int = 0) -> City:
    """Synthetic 'Gridville': a size x size street grid with arterials.

    Needs no downloads, so tests and CI run anywhere. Zones mirror the Baku config:
    `center` (closure area) and a few `hotspot:*` arterial junctions.
    """
    rng = np.random.default_rng(seed)
    ii, jj = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    node_x = (jj * spacing).ravel().astype(float)
    node_y = (ii * spacing).ravel().astype(float)
    nid = lambda i, j: i * size + j  # noqa: E731

    src, dst, cls = [], [], []
    for i in range(size):
        for j in range(size):
            for di, dj in ((0, 1), (1, 0)):
                ni, nj = i + di, j + dj
                if ni >= size or nj >= size:
                    continue
                # street along a row (di == 0) is arterial if the row index is
                horizontal = di == 0
                line = i if horizontal else j
                if line % arterial_every == 0:
                    c = "primary" if line % (2 * arterial_every) == 0 else "secondary"
                else:
                    c = "residential"
                for a, b in ((nid(i, j), nid(ni, nj)), (nid(ni, nj), nid(i, j))):
                    src.append(a); dst.append(b); cls.append(ROAD_CLASSES.index(c))
    src = np.array(src); dst = np.array(dst); cls = np.array(cls)
    length = np.full(len(src), spacing)
    speed = np.array([DEFAULT_SPEED_KMH[ROAD_CLASSES[c]] for c in cls], dtype=float)

    # demand: a few population blobs + uniform background
    extent = size * spacing
    w = np.full(len(node_x), 0.05)
    for _ in range(5):
        cx, cy = rng.uniform(0.15, 0.85, 2) * extent
        s = rng.uniform(0.08, 0.2) * extent
        w += rng.uniform(0.5, 1.5) * np.exp(-((node_x - cx) ** 2 + (node_y - cy) ** 2) / (2 * s * s))

    city = City(
        name="gridville", node_x=node_x, node_y=node_y, edge_src=src, edge_dst=dst,
        edge_length=length, edge_class=cls, edge_speed_kmh=speed, hubs=[], demand_weight=w,
    )
    hub_pos = [(0.25, 0.3), (0.7, 0.35), (0.45, 0.75), (0.8, 0.8), (0.2, 0.8)][:n_hubs]
    city.hubs = [Hub(k, city.nearest_node(px * extent, py * extent), f"hub_{k}")
                 for k, (px, py) in enumerate(hub_pos)]
    a = arterial_every * spacing
    city.zones = {
        "center": Zone("center", extent / 2, extent / 2, 0.12 * extent),
        "hotspot:north": Zone("hotspot:north", 2 * a, 3 * a, 1.5 * spacing),
        "hotspot:east": Zone("hotspot:east", 3 * a, 2 * a, 1.5 * spacing),
        "hotspot:west": Zone("hotspot:west", 1 * a, 2 * a, 1.5 * spacing),
    }
    return city
