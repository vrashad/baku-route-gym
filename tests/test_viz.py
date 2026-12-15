"""HTML traffic animation: payload contents and a page that embeds them."""
import base64
import json

import numpy as np

from baku_route_gym.city import ROAD_CLASSES, build_grid_city
from baku_route_gym.traffic import SnapshotTraffic, SyntheticTraffic
from baku_route_gym.viz import MAIN, traffic_payload, write_traffic_html


def test_payload_and_page(tmp_path):
    city = build_grid_city(size=12, spacing=150, n_hubs=2, seed=0)
    path = tmp_path / "w.npz"
    SnapshotTraffic.record(SyntheticTraffic(), city, str(path))
    d = traffic_payload(city, {"weekday": path})
    main = np.isin(city.edge_class, [ROAD_CLASSES.index(c) for c in MAIN])
    k = int(main.sum())
    seg = np.frombuffer(base64.b64decode(d["main"]), np.float32).reshape(-1, 4)
    m = np.frombuffer(base64.b64decode(d["days"]["weekday"]), np.uint8).reshape(d["n_buckets"], k)
    assert seg.shape == (k, 4) and d["n_buckets"] == 96
    want = SnapshotTraffic(str(path)).data[:, main]
    np.testing.assert_allclose(m / 255, want, atol=1 / 255)
    assert len(d["stats"]["weekday"]["mean_kmh"]) == 96 and len(d["hubs"]) == 2
    # evening peak is slower than the night on average
    s = d["stats"]["weekday"]["mean_kmh"]
    assert s[18 * 4] < s[3 * 4]
    out = write_traffic_html(city, {"weekday": path}, tmp_path / "v" / "t.html")
    html = out.read_text(encoding="utf-8")
    assert "__DATA__" not in html and "<canvas" in html
    start = html.index("const D = ") + len("const D = ")
    assert json.loads(html[start:html.index(";\n", start)])["city"] == city.name
