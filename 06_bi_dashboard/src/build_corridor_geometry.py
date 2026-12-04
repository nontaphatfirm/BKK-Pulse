"""Build the road-following line for each main road on the Trip planner map.

For every pair of neighbouring on-road cameras (stage 04's `is_corridor_included`, joined in `corridor_order`),
ask the public OSRM demo server for the driving route between them and keep its geometry, so the map line
follows the street instead of cutting straight across blocks.

One-way streets and U-turns can make a driving route loop around a block. Both directions are tried and the
shorter kept; if it is still more than MAX_DETOUR × the straight-line distance, a straight segment is stored
instead (`method: "straight"`), so the map never shows a misleading detour.

Run once (about 2 minutes, 1 request/second per OSRM's usage policy) from the repo root:

    python 06_bi_dashboard/src/build_corridor_geometry.py

Output: data/corridor_road_geometry.json — read by tabs/tab1_live_pulse_map.py. Re-run only if
data/corridor_camera_order.parquet changes.
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ORDER_PATH = ROOT / "data" / "corridor_camera_order.parquet"
OUT_PATH = ROOT / "data" / "corridor_road_geometry.json"
OSRM = "https://router.project-osrm.org/route/v1/driving/{a_lon},{a_lat};{b_lon},{b_lat}?overview=full&geometries=geojson"
MAX_DETOUR = 1.8
PAUSE_S = 1.1
HEADERS = {"User-Agent": "traffic-dashboard-geometry-script/1.0"}


def _metres(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    dy = (b_lat - a_lat) * 111_320.0
    dx = (b_lon - a_lon) * 111_320.0 * math.cos(math.radians((a_lat + b_lat) / 2))
    return math.hypot(dx, dy)


def _route(a: tuple[float, float], b: tuple[float, float]) -> tuple[list[list[float]], float] | None:
    """Driving route a → b as ([[lat, lon], ...], length_m), or None on failure."""
    url = OSRM.format(a_lat=a[0], a_lon=a[1], b_lat=b[0], b_lon=b[1])
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as resp:
            data = json.load(resp)
    except Exception as exc:  # network / rate limit — fall back to a straight segment
        print(f"    OSRM error: {exc}")
        return None
    finally:
        time.sleep(PAUSE_S)
    if data.get("code") != "Ok" or not data.get("routes"):
        return None
    r = data["routes"][0]
    return [[lat, lon] for lon, lat in r["geometry"]["coordinates"]], float(r["distance"])


def main() -> None:
    order = pd.read_parquet(ORDER_PATH)
    order = order[order["is_corridor_included"].astype(bool)].sort_values(["corridor", "corridor_order"])
    out: dict[str, list[dict]] = {}
    for corridor, cams in order.groupby("corridor", sort=True):
        rows = list(cams.itertuples())
        segs: list[dict] = []
        print(f"{corridor}: {len(rows)} cameras")
        for a, b in zip(rows, rows[1:]):
            pa, pb = (float(a.lat), float(a.lon)), (float(b.lat), float(b.lon))
            straight = _metres(*pa, *pb)
            seg = {"from": int(a.cam_id), "to": int(b.cam_id), "method": "straight", "detour": 1.0,
                   "coords": [list(pa), list(pb)]}
            if straight >= 5.0:  # cameras at the same junction: nothing to route
                best = None
                for got, flip in ((_route(pa, pb), False), (_route(pb, pa), True)):
                    if got and (best is None or got[1] < best[0][1]):
                        best = (got, flip)
                if best is not None:
                    (coords, length), flip = best
                    detour = length / straight
                    if detour <= MAX_DETOUR:
                        coords = coords[::-1] if flip else coords
                        # pin the ends to the exact camera positions
                        seg.update(method="osrm", detour=round(detour, 2), coords=[list(pa), *coords, list(pb)])
                    else:
                        seg["detour"] = round(detour, 2)
            print(f"  {seg['from']:>5} → {seg['to']:<5} {straight:6.0f} m  {seg['method']:<8} detour {seg['detour']}")
            segs.append(seg)
        out[str(corridor)] = segs
    OUT_PATH.write_text(
        json.dumps(
            {
                "source": "OSRM demo server (router.project-osrm.org), OpenStreetMap data © OpenStreetMap contributors",
                "built": date.today().isoformat(),
                "max_detour": MAX_DETOUR,
                "corridors": out,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
