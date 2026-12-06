"""Road segments seen by each camera, from OpenStreetMap (Overpass API).

1. fetch(): download the main at-grade roads (trunk / primary / secondary /
   tertiary) around the cameras -> data/external/osm_roads.json (raw, ~MBs).
   Expressways (motorway) are left out: the cameras watch street level, and an
   elevated expressway right above a camera would otherwise win the snap.
2. build_segments(): snap each camera to the nearest of those roads (within
   MAX_SNAP_M; a road named in the camera's description wins at junctions) and
   take the road up to MAX_LEN_M each side of the camera (sharp OSM bends rounded
   off). Where two cameras sit
   on the same road, each keeps the stretch that is nearer to it, so the pieces
   meet in the middle and the road reads as one connected line.
   -> data/reference/camera_roads.csv: one row per point (every ~20 m)
      (camera_id, part, seq, latitude, longitude, core, road, highway, snap_m)
   core = True within HALF_LEN_M of the camera (what it actually sees); the rest
   is "nearest camera" extension, drawn fainter in the dashboard.

Roads with no camera within MAX_LEN_M stay uncoloured: nothing is invented far
from a camera.
Map data © OpenStreetMap contributors, ODbL (https://www.openstreetmap.org/copyright).

Run:  python -m bkk_cctv.scrape.osm_roads           (download + build)
      python -m bkk_cctv.scrape.osm_roads --offline (rebuild from the saved JSON)
"""
import json
import math
import re
import sys

import pandas as pd
import requests
from shapely.geometry import LineString, Point
from shapely.ops import linemerge, substring

from bkk_cctv.config import load_config

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
HIGHWAYS = ["trunk", "primary", "secondary", "tertiary"]
PAD_DEG = 0.01        # bbox margin around the cameras
MAX_SNAP_M = 120      # farther than this from any main road: no segment
HINT_M = 60           # a road named in the camera's description wins within this distance
HALF_LEN_M = 300      # each side of the camera: the stretch it actually sees ("core")
MAX_LEN_M = 1200      # each side of the camera: longest "nearest camera" extension
STEP_M = 20           # point spacing along the road
ROUND_M = 25          # bends are rounded off over up to this many metres
# cctv_info.csv columns used: id, position and the descriptions read by _road_hints
CAMERA_COLS = ["camera_id", "latitude", "longitude", "location", "location_detail",
               "location_en", "location_detail_en"]


def _paths() -> dict:
    p = load_config()["paths"]
    return {"raw": p["external"] / "osm_roads.json",
            "out": p["reference"] / "camera_roads.csv",
            "cameras": p["reference"] / "cctv_info.csv"}


def fetch(cameras: pd.DataFrame) -> dict:
    s, n = cameras["latitude"].min() - PAD_DEG, cameras["latitude"].max() + PAD_DEG
    w, e = cameras["longitude"].min() - PAD_DEG, cameras["longitude"].max() + PAD_DEG
    query = (f'[out:json][timeout:90];way["highway"~"^({"|".join(HIGHWAYS)})$"]'
             f"({s:.4f},{w:.4f},{n:.4f},{e:.4f});out tags geom;")
    r = requests.post(OVERPASS_URL, data={"data": query}, timeout=120,
                      headers={"User-Agent": "dsde-student-project/1.0"})
    r.raise_for_status()
    raw = r.json()
    path = _paths()["raw"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw))
    return raw


def _projector(lat0: float, lon0: float):
    """Local equirectangular projection to metres (fine over a few km)."""
    k = math.cos(math.radians(lat0)) * 111_320

    def fwd(lat, lon):
        return ((lon - lon0) * k, (lat - lat0) * 110_540)

    def inv(x, y):
        return (lat0 + y / 110_540, lon0 + x / k)
    return fwd, inv


def _road_hints(cam) -> list[str]:
    """Road names mentioned in the camera description (Thai "ถนนX", English "on X Road")."""
    hints = []
    for col in ("location", "location_detail"):
        hints += re.findall(r"ถนน\s*([^\s,()]+)", str(getattr(cam, col, "")))
    for col in ("location_en", "location_detail_en"):
        for m in re.findall(r"\bon ([A-Za-z0-9 ]+?) Road", str(getattr(cam, col, ""))):
            hints.append(m.strip().split()[0].lower())
    return [h for h in hints if len(h) >= 3]


def _pieces(way, pt, ways) -> list[LineString]:
    """The road within MAX_LEN_M of the camera, as long continuous lines.

    OSM splits a road into many short ways: collect the same-named ways connected
    to the camera's way (following the chain), merge them, then cut ±MAX_LEN_M.
    """
    line, name, _, _ = way
    group = [line]
    if name:
        pool = [w[0] for w in ways if w[1] == name and w[0] is not line
                and w[0].distance(pt) < MAX_LEN_M]
        frontier = [line]
        while frontier:
            cur = frontier.pop()
            touch = [g for g in pool if g.distance(cur) < 1]
            for g in touch:
                pool.remove(g)
            group += touch
            frontier += touch
    merged = linemerge(group)
    lines = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    out = []
    for part in lines:
        if part.distance(pt) > MAX_SNAP_M:
            continue
        at = part.project(pt)
        seg = substring(part, max(at - MAX_LEN_M, 0), min(at + MAX_LEN_M, part.length))
        if seg.length >= 20:
            # round the bends, drop points that add nothing (< 0.5 m off the line),
            # then fill long straight edges back up to STEP_M spacing
            out.append(_round_corners(seg).simplify(0.5).segmentize(STEP_M))
    return out


def _round_corners(line: LineString, radius: float = ROUND_M, passes: int = 4) -> LineString:
    """Soften the sharp bends between OSM vertices (Chaikin-style corner cutting).

    Each pass replaces every inner vertex by two points at most `radius` metres
    (and at most a quarter of the edge) either side of it, so a bend becomes a
    smooth arc while the line never moves far from the real road. Ends stay put.
    """
    pts = list(line.coords)
    for _ in range(passes):
        if len(pts) < 3:
            break
        new = [pts[0]]
        for a, b, c in zip(pts, pts[1:], pts[2:], strict=False):
            for p, w in ((a, b), (c, b)):  # point on edge b->a, then on edge b->c
                d = math.dist(p, w)
                t = min(radius, d / 4) / d if d else 0
                new.append((w[0] + (p[0] - w[0]) * t, w[1] + (p[1] - w[1]) * t))
            if new[-2] == new[-1]:
                new.pop()
        new.append(pts[-1])
        pts = new
        radius /= 2
    return LineString(pts)


def _choose_way(cam, pt, ways):
    """Nearest main road, or a nearby road named in the description (wins at junctions)."""
    near = [w for w in ways if w[0].distance(pt) <= MAX_SNAP_M]
    if not near:
        return []
    hints = _road_hints(cam)
    named = [w for w in near if w[0].distance(pt) <= HINT_M and hints
             and any(h in w[1] or h in w[3] for h in hints)]
    nearest = min(near, key=lambda w: w[0].distance(pt))
    return ([min(named, key=lambda w: w[0].distance(pt))] if named else []) + [nearest]


def build_segments(raw: dict, cameras: pd.DataFrame) -> pd.DataFrame:
    fwd, inv = _projector(cameras["latitude"].mean(), cameras["longitude"].mean())
    ways = []
    for el in raw.get("elements", []):
        geom = el.get("geometry") or []
        if el.get("type") != "way" or len(geom) < 2:
            continue
        tags = el.get("tags", {})
        line = LineString([fwd(g["lat"], g["lon"]) for g in geom])
        ways.append((line, tags.get("name") or tags.get("name:en") or tags.get("ref") or "",
                     tags.get("highway", ""), (tags.get("name:en") or "").lower()))

    # 1. Each camera's road (first candidate that yields a usable piece)
    chosen = {}
    for cam in cameras.itertuples():
        pt = Point(fwd(cam.latitude, cam.longitude))
        for way in _choose_way(cam, pt, ways):
            pieces = _pieces(way, pt, ways)
            if pieces:
                chosen[str(cam.camera_id)] = (pt, way, pieces)
                break

    # 2. Keep the points nearer to this camera than to any other camera on the same road
    rows = []
    for cid, (pt, way, pieces) in chosen.items():
        line, name, highway, _ = way
        rivals = [p for c, (p, w, _) in chosen.items()
                  if c != cid and ((name and w[1] == name) or w[0] is line)]
        part_no = 0
        for piece in pieces:
            run: list[tuple] = []
            for x, y in piece.coords:
                q = Point(x, y)
                d = q.distance(pt)
                keep = all(d <= q.distance(r) for r in rivals)
                core = d <= HALF_LEN_M
                if run and (not keep or core != run[-1][2]):
                    if keep and core != run[-1][2]:   # core/extension switch: share the point
                        run.append((x, y, run[-1][2]))
                    rows += _rows(run, cid, part_no, inv, name, highway, line.distance(pt))
                    part_no += 1
                    run = []
                if keep:
                    run.append((x, y, core))
            rows += _rows(run, cid, part_no, inv, name, highway, line.distance(pt))
            part_no += 1
    return pd.DataFrame(rows)


def _rows(run, cid, part_no, inv, name, highway, snap_m) -> list[dict]:
    if len(run) < 2:
        return []
    # a run is one style: core if most of its points are core
    style = sum(bool(core) for _, _, core in run) * 2 >= len(run)
    out = []
    for seq, (x, y, _) in enumerate(run):
        lat, lon = inv(x, y)
        out.append({"camera_id": cid, "part": part_no, "seq": seq, "latitude": round(lat, 6),
                    "longitude": round(lon, 6), "core": style,
                    "road": name, "highway": highway, "snap_m": round(snap_m, 1)})
    return out


def main(offline: bool = False) -> pd.DataFrame:
    p = _paths()
    cams = pd.read_csv(p["cameras"], usecols=CAMERA_COLS)  # never ip_address
    raw = json.loads(p["raw"].read_text()) if offline else fetch(cams)
    seg = build_segments(raw, cams)
    seg.to_csv(p["out"], index=False)
    n = seg["camera_id"].nunique() if len(seg) else 0
    print(f"{len(raw.get('elements', []))} OSM ways -> segments for {n}/{len(cams)} cameras "
          f"-> {p['out']}")
    return seg


if __name__ == "__main__":
    main(offline="--offline" in sys.argv)
