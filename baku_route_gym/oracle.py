"""Time-dependent travel-time oracle.

Travel time of a leg is evaluated with the traffic of the bucket in which the leg
*starts* (a standard approximation; buckets default to 15 minutes). Shortest
paths use scipy's Dijkstra; rows are cached per (vehicle profile, bucket, source).
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .city import City
from .traffic import TrafficProvider
from .types import VehicleProfile


def _pk(p: VehicleProfile):
    return (p.name, p.max_speed_kmh, p.congestion_sensitivity)


class _LRU(OrderedDict):
    def __init__(self, maxsize: int):
        super().__init__()
        self.maxsize = maxsize

    def get_or(self, key, fn):
        if key in self:
            self.move_to_end(key)
            return self[key]
        val = fn()
        self[key] = val
        if len(self) > self.maxsize:
            self.popitem(last=False)
        return val


class TravelTimeOracle:
    def __init__(self, city: City, traffic: TrafficProvider,
                 cache_rows: int = 4096, cache_graphs: int = 64):
        self.city = city
        self.traffic = traffic
        n = city.n_nodes
        # collapse parallel edges once: order by (src, dst), remember group starts
        key = city.edge_src.astype(np.int64) * n + city.edge_dst
        self._order = np.argsort(key, kind="stable")
        sk = key[self._order]
        self._starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
        self._u = city.edge_src[self._order][self._starts]
        self._v = city.edge_dst[self._order][self._starts]
        lengths = np.minimum.reduceat(city.edge_length[self._order], self._starts)
        self._pair_len = dict(zip((self._u.astype(np.int64) * n + self._v).tolist(), lengths.tolist()))
        self._lengths = lengths
        self._len_graph = None
        self._graphs = _LRU(cache_graphs)
        self._rows = _LRU(cache_rows)
        self.dijkstra_calls = 0

    # ------------------------------------------------------------------ internals
    def _graph(self, profile: VehicleProfile, bucket: int) -> csr_matrix:
        def build():
            c = self.city
            m = self.traffic.multipliers(c, bucket)
            v_free = np.minimum(self.traffic.free_flow_kmh(c), profile.max_speed_kmh) / 3.6
            v = v_free * (1.0 - (1.0 - m) * profile.congestion_sensitivity)
            w = c.edge_length / np.maximum(v, 0.1)
            w = np.minimum.reduceat(w[self._order], self._starts)
            w = np.maximum(w, 1e-3)  # csgraph treats explicit 0 as "no edge"
            return csr_matrix((w, (self._u, self._v)), shape=(c.n_nodes, c.n_nodes))
        return self._graphs.get_or((_pk(profile), bucket), build)

    def _ensure_rows(self, profile: VehicleProfile, bucket: int, sources) -> None:
        missing = sorted({int(s) for s in sources if (_pk(profile), bucket, int(s)) not in self._rows})
        if not missing:
            return
        g = self._graph(profile, bucket)
        dist, pred = dijkstra(g, directed=True, indices=missing, return_predecessors=True)
        self.dijkstra_calls += 1
        for k, s in enumerate(missing):
            self._rows.get_or((_pk(profile), bucket, s), lambda k=k: (dist[k], pred[k].astype(np.int32)))

    def _row(self, profile: VehicleProfile, bucket: int, src: int):
        key = (_pk(profile), bucket, int(src))
        if key not in self._rows:
            self._ensure_rows(profile, bucket, [src])
        return self._rows.get_or(key, lambda: None)

    # --------------------------------------------------------------------- public
    def clear(self) -> None:
        """Forget cached graphs and paths (call when the traffic provider changed)."""
        self._graphs.clear()
        self._rows.clear()

    def travel_time(self, u: int, v: int, t: float, profile: VehicleProfile) -> float:
        if u == v:
            return 0.0
        dist, _ = self._row(profile, self.traffic.bucket(t), u)
        return float(dist[v])

    def path_length(self, u: int, v: int, t: float, profile: VehicleProfile) -> float:
        """Metres along the fastest path (as used by travel_time)."""
        if u == v:
            return 0.0
        _, pred = self._row(profile, self.traffic.bucket(t), u)
        n, total, cur = self.city.n_nodes, 0.0, v
        while cur != u:
            p = int(pred[cur])
            if p < 0:
                return float("inf")
            total += self._pair_len[p * n + cur]
            cur = p
        return total

    def path(self, u: int, v: int, t: float, profile: VehicleProfile) -> tuple[np.ndarray, np.ndarray]:
        """Fastest path u -> v with traffic at time t: (nodes, seconds from u to each node)."""
        if u == v:
            return np.array([u]), np.zeros(1)
        dist, pred = self._row(profile, self.traffic.bucket(t), u)
        nodes, cur = [v], v
        while cur != u:
            cur = int(pred[cur])
            if cur < 0:
                raise ValueError(f"no path {u} -> {v}")
            nodes.append(cur)
        nodes = np.array(nodes[::-1])
        return nodes, dist[nodes]

    def shortest_path(self, u: int, v: int) -> np.ndarray:
        """Path u -> v with the fewest metres, ignoring speeds and traffic."""
        if self._len_graph is None:
            self._len_graph = csr_matrix((np.maximum(self._lengths, 1e-3), (self._u, self._v)),
                                         shape=(self.city.n_nodes, self.city.n_nodes))
        _, pred = dijkstra(self._len_graph, directed=True, indices=int(u), return_predecessors=True)
        nodes, cur = [v], v
        while cur != u:
            cur = int(pred[cur])
            if cur < 0:
                raise ValueError(f"no path {u} -> {v}")
            nodes.append(cur)
        return np.array(nodes[::-1])

    def path_seconds(self, nodes, t: float, profile: VehicleProfile) -> np.ndarray:
        """Seconds from the first node to each node along a given path, traffic at time t."""
        nodes = np.asarray(nodes)
        if len(nodes) < 2:
            return np.zeros(len(nodes))
        g = self._graph(profile, self.traffic.bucket(t))
        w = np.asarray(g[nodes[:-1], nodes[1:]]).ravel()
        return np.r_[0.0, np.cumsum(w)]

    def path_metres(self, nodes) -> float:
        n = self.city.n_nodes
        return float(sum(self._pair_len[int(a) * n + int(b)] for a, b in zip(nodes[:-1], nodes[1:])))

    def matrix(self, nodes, t: float, profile: VehicleProfile) -> np.ndarray:
        """Seconds between all pairs of `nodes` with traffic at time t, shape (k, k)."""
        nodes = [int(x) for x in nodes]
        b = self.traffic.bucket(t)
        self._ensure_rows(profile, b, nodes)
        idx = np.asarray(nodes)
        return np.stack([self._row(profile, b, s)[0][idx] for s in nodes])
