"""Propose physical path edges from cross-track RGB/NIR profiles without using width tags."""

import hashlib
import json
import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from shapely.geometry import LineString
from shapely.strtree import STRtree
from worldblox.grid import Grid, BERKELEY
from worldblox.mapdata import _map_boxes, _outdoor, ROAD_WIDTH
from worldblox.survey import _photograph

HERE = Path(__file__).resolve().parent
OUT = Path("build/path-width")
REGIONS = {
    "campus": BERKELEY,
    "ohlone": (-122.2824, 37.8718, -122.2748, 37.8760),
    "marina": (-122.3286, 37.8685, -122.3154, 37.8784),
}
LATERAL = np.arange(-8.4, 8.41, 0.2)
ALONG = np.arange(-3, 4)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def select_paths(region):
    g = Grid(REGIONS[region])
    files = {}
    if region == "campus":
        cache = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
        raw = cache.read_bytes()
        elements = json.loads(raw)["elements"]
        source_url = "https://api.openstreetmap.org/api/0.6/map.json?bbox=-122.2680,37.8672,-122.2482,37.8763"
        files[source_url] = hashlib.sha256(raw).hexdigest()
        if (
            files[source_url]
            != "721ae133876248b8728d4782737cdef8d07da17004c53ddebf5ecd0063bb8cd8"
        ):
            raise ValueError("Campus OSM snapshot changed")
    else:
        sub = OUT / "osm"
        sub.mkdir(exist_ok=True, parents=True)
        elements = list(_map_boxes(g.bounds, sub, files))
    nodes = {
        v["id"]: g.project(v["lon"], v["lat"]) for v in elements if v["type"] == "node"
    }
    rows = []
    for way in elements:
        t = way.get("tags", {})
        if (
            way["type"] != "way"
            or "highway" not in t
            or not _outdoor(t)
            or t.get("area") == "yes"
            or not all(k in nodes for k in way["nodes"])
        ):
            continue
        ls = LineString([nodes[k] for k in way["nodes"]])
        if ls.length:
            rows.append((way["id"], t, ls))
    tree = STRtree([s for _, _, s in rows])
    stations = []
    tag_count = 0
    for i, (ident, t, ls) in enumerate(rows):
        h = t["highway"]
        if (
            h not in ("footway", "pedestrian", "path")
            or t.get("footway") == "crossing"
            or t.get("bridge", "no") != "no"
        ):
            continue
        tag_count += int(any(key in t for key in ("width", "est_width")))
        if ls.length < 14:
            continue
        at = ls.length / 2
        p = ls.interpolate(at)
        if not (8.5 <= p.x <= g.width - 8.5 and 8.5 <= p.y <= g.height - 8.5):
            continue
        near = tree.query(p, predicate="dwithin", distance=3)
        if any(j != i for j in near):
            continue
        vec = lambda d: np.array(ls.interpolate(at + d).coords[0])
        before = vec(0) - vec(-4)
        after = vec(4) - vec(0)
        if np.dot(before, after) < np.cos(np.deg2rad(16)) * np.linalg.norm(
            before
        ) * np.linalg.norm(after):
            continue
        along = vec(4) - vec(-4)
        if np.linalg.norm(along) < 6.5:
            continue
        along /= np.linalg.norm(along)
        stations.append(
            {
                "id": str(ident),
                "p": list(p.coords[0]),
                "along": along.tolist(),
                "highway": h,
                "osm_subtype": t.get("footway", ""),
                "baseline_m": ROAD_WIDTH[h],
            }
        )
    return g, stations, files, tag_count


class Optical:
    def __init__(self, g, cache):
        self.grid = g
        bands, self.t, self.info = _photograph(g, cache)
        self.bands = bands.astype(np.float32)

    def sample(self, x, z):
        lon, lat = self.grid.lonlat(x, z)
        west, north, dx, dy = self.t
        uv = [(north - lat) / dy - 0.5, (lon - west) / dx - 0.5]
        return np.stack(
            [
                map_coordinates(
                    self.bands[:, :, k], uv, order=1, mode="constant", cval=0
                )
                for k in range(4)
            ],
            axis=-1,
        )


def bands_at(opt, row):
    p = np.array(row["p"])
    a = np.array(row["along"])
    n = np.array([-a[1], a[0]])
    xy = p + ALONG[:, None, None] * a + LATERAL[None, :, None] * n
    arr = opt.sample(xy[:, :, 0], xy[:, :, 1])
    nd = (arr[:, :, 3] - arr[:, :, 0]) / np.maximum(1, arr[:, :, 3] + arr[:, :, 0])
    return arr, nd


def section(rgb, nd, vegetation):
    center = np.abs(LATERAL) <= 0.41
    cnd = float(np.median(nd[center]))
    bri = rgb[center].mean()
    if (
        bri < 48
        or (vegetation == "relative" and cnd > 0.16)
        or (vegetation and cnd > 0.23)
    ):
        return None
    reference = np.median(rgb[center], axis=0)
    d = np.linalg.norm((rgb - reference) / np.maximum(45, reference), axis=1)
    edges = []
    for sign in [-1, 1]:
        ix = np.flatnonzero(sign * LATERAL >= -0.01)
        if sign < 0:
            ix = ix[::-1]
        edge = None
        for k in range(3, len(ix) - 5):
            inside = ix[k - 3 : k]
            outside = ix[k : k + 5]
            if vegetation == "relative":
                good = (
                    np.median(nd[outside]) >= max(0.10, cnd + 0.09)
                    and np.median(nd[outside]) - np.median(nd[inside]) >= 0.045
                )
                first = nd[ix[k]] >= cnd + 0.055
            elif vegetation:
                good = (
                    np.median(nd[outside]) >= 0.30
                    and np.median(nd[outside]) - cnd >= 0.14
                    and np.median(nd[inside]) < 0.29
                )
                first = nd[ix[k]] >= max(0.24, cnd + 0.10)
            else:
                good = np.median(d[outside]) >= 0.34 and np.median(d[inside]) < 0.30
                first = d[ix[k]] >= 0.24
            if first and good:
                edge = float((LATERAL[ix[k - 1]] + LATERAL[ix[k]]) / 2)
                break
        if edge is None:
            return None
        edges.append(edge)
    return edges


def estimate(rgb, nd, vegetation):
    valid = [
        v
        for b, n in zip(rgb, nd)
        if (v := section(b[:, :3], n, vegetation)) is not None
    ]
    if len(valid) < 4:
        return {"edges": None, "support": len(valid), "status": "insufficient_pairs"}
    a = np.asarray(valid)
    ed = np.median(a, axis=0)
    meddev = np.max(np.median(np.abs(a - ed), axis=0))
    width = ed[1] - ed[0]
    if meddev > 0.65 or abs(ed.mean()) > 1.8 or not 0.8 <= width <= 11:
        return {
            "edges": None,
            "support": len(a),
            "status": "inconsistent_or_out_of_range",
            "dispersion_m": float(meddev),
        }
    return {
        "edges": ed.tolist(),
        "support": len(a),
        "status": "accepted",
        "dispersion_m": float(meddev),
    }


def run(region):
    g, stations, source, tag_count = select_paths(region)
    opt = Optical(
        g,
        Path(".cache/worldblox/survey")
        if region == "campus"
        else OUT / "source-survey",
    )
    for t in stations:
        b, nd = bands_at(opt, t)
        c = np.abs(LATERAL) <= 0.41
        t["center_ndvi"] = float(np.median(nd[:, c]))
        t["center_brightness"] = float(b[:, c, :3].mean())
        t["contrast"] = estimate(b, nd, False)
        t["vegetation"] = estimate(b, nd, True)
        t["relative"] = estimate(b, nd, "relative")
        e = t["contrast"]["edges"]
        r = t["relative"]["edges"]
        agree = bool(e and r and np.max(np.abs(np.array(e) - r)) <= 0.8 + 1e-8)
        t["agreement"] = {
            "status": "accepted" if agree else "no_common_boundaries",
            "edges": r if agree else None,
        }

    def order(v, cohort):
        return digest("worldblox-path-width-1/" + cohort + "/" + region + "/" + v["id"])

    k = {"campus": 30, "ohlone": 18, "marina": 24}[region]
    main = sorted(stations, key=lambda t: order(t, "main"))[:k]
    taken = {t["id"] for t in main}
    more = sorted(
        [t for t in stations if t["id"] not in taken and t["vegetation"]["edges"]],
        key=lambda t: order(t, "enrich"),
    )[:12]
    groups = {t["id"]: "random" for t in main} | {
        t["id"]: "vegetated_enrichment" for t in more
    }
    for arm in ("agreement", "contrast"):
        useful = [t for t in stations if t["id"] not in groups and t[arm]["edges"]]
        for t in sorted(useful, key=lambda t: order(t, arm))[
            : 8 if region == "marina" else 10
        ]:
            groups[t["id"]] = arm + "_enrichment"
    ref = [
        {"id": t["id"], "p": t["p"], "along": t["along"], "region": region}
        for t in stations
        if t["id"] in groups
    ]
    frozen = {
        "region": region,
        "bounds": g.bounds,
        "map": source,
        "imagery": opt.info,
        "explicit_width_or_estwidth_tags_any_ordinary_way": tag_count,
        "stations": stations,
        "sample": groups,
    }
    (HERE / (region + "-predictions.json")).write_text(
        json.dumps(frozen, sort_keys=True, separators=(",", ":")) + "\n"
    )
    (OUT / (region + "-sample.json")).write_text(json.dumps(ref) + "\n")
    print(
        region,
        len(stations),
        len(ref),
        sum(bool(t["vegetation"]["edges"]) for t in stations),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("region", choices=list(REGIONS))
    run(p.parse_args().region)
