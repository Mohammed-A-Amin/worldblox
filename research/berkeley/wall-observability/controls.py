"""Challenge the unchanged airborne plane detector on real non-building strips and geometric controls."""

import hashlib
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from extract import HERE, OUT, Grid, load_map, extract, BUILDS
from planes import fit, LocalGround, LABELS, digest
from worldblox.survey import _fingerprint, HALO
from grade import pair_rows


def select_empty():
    grid = Grid()
    buildings, scene, osm = load_map(grid, Path(".cache/osm"))
    src = json.loads((Path(BUILDS["berkeley"]) / "sources.json").read_bytes())
    if src["map"]["responses_sha256"] != osm["responses_sha256"]:
        raise ValueError("Map changed")
    vegetation = unary_union(
        [
            o.geometry
            for o in scene.features
            if o.kind == "area" and o.material == "grass"
        ]
    )
    block = unary_union(
        [poly.buffer(5) for _, poly, _ in buildings]
        + [o.geometry for o in scene.features if o.kind == "wall"]
    )
    allowed = vegetation.intersection(grid.polygon).difference(block)
    ground = LocalGround(grid, src["survey"][LABELS[0]]["dataset"])
    scan = (
        Path(".cache/worldblox/survey/derived")
        / _fingerprint(grid)
        / src["survey"][LABELS[0]]["dataset"]
        / "raster.npz"
    )
    with np.load(scan) as f:
        surf = f["surface"]
    options = {"elevated": {}, "low": {}}
    for x in range(8, int(grid.width), 16):
        for z in range(8, int(grid.height), 16):
            key = hashlib.sha256(f"nonbuilding-wall-v1:{x}:{z}".encode()).hexdigest()
            angle = np.deg2rad(15 * (int(key[:3], 16) % 12))
            axis = np.array([np.cos(angle), np.sin(angle)])
            n = np.array([axis[1], -axis[0]])
            center = np.array([x, z])
            a = center - 8 * axis
            b = center + 8 * axis
            band = Polygon([a - 3 * n, b - 3 * n, b + 3 * n, a + 3 * n])
            if not allowed.covers(band):
                continue
            h = surf[z + HALO, x + HALO] - ground(center)
            if not np.isfinite(h):
                continue
            group = "elevated" if h >= 2 else "low"
            options[group][key] = {
                "id": key,
                "parent": key,
                "feature": key,
                "family": group,
                "start": a.tolist(),
                "axis": axis.tolist(),
                "outward": n.tolist(),
                "length_m": 16.0,
                "bounds": list(band.bounds),
                "center_hag_m": float(h),
            }
    chosen = {k: r for rows in options.values() for k, r in sorted(rows.items())[:32]}
    return grid, chosen, {k: len(v) for k, v in options.items()}, src


def sanity():
    edge = {"start": [0, 0], "axis": [1, 0], "outward": [0, 1], "length_m": 20}
    # Three return families all have metric geometry, including stations beyond both corners.
    a = np.arange(2.1, 17.9, 0.35)
    ground = np.column_stack(
        [a, a * 0 + 2.0, a * 0, np.full(len(a), 2), np.ones(len(a)), np.ones(len(a))]
    )
    roof = ground.copy()
    roof[:, 1] = -2.2
    roof[:, 2] = 12
    roof[:, 3] = 1
    wall = np.array(
        [
            [s, 0.8 + 0.02 * (s - 10), h, 1, 1, 1]
            for s in a
            for h in np.arange(1.6, 7.9, 0.45)
        ]
    )
    terrain = lambda x: np.zeros(x.shape[:-1])
    good = fit(np.vstack([ground, roof, wall]), edge, terrain)
    flat = fit(np.vstack([ground, roof]), edge, terrain)
    assert (
        good["status"] == "measured"
        and abs(good["offset_m"] - 0.8) < 0.02
        and abs(good["slope"] - 0.02) < 0.02
        and flat["status"] != "measured"
    )
    return {
        "known_wall_offset_m": 0.8,
        "recovered_offset_m": good["offset_m"],
        "known_slope": 0.02,
        "recovered_slope": good["slope"],
        "horizontal_roof_and_ground": flat["status"],
    }


def main():
    selection = select_empty()
    root = OUT / "open-controls"
    extract("berkeley", Path(".cache"), root, selection=selection)
    rec = json.loads((root / "edges.json").read_bytes())
    grid, edges, counts, _ = selection
    results = {}
    for lab in LABELS:
        raw = root / (lab + ".npz")
        source = rec["flights"][lab]
        if digest(raw) != source["cropped_sha256"]:
            raise ValueError("Changed raw controls")
        ground = LocalGround(grid, source["dataset"])
        with np.load(raw) as cloud:
            results[lab] = {k: fit(cloud[k], e, ground) for k, e in edges.items()}
    groups = {}
    cases = {}
    for k, e in edges.items():
        prim = results[LABELS[0]][k]
        ref = results[LABELS[1]][k]
        cases[k] = {
            "center_xy": (np.array(e["start"]) + 8 * np.array(e["axis"])).tolist(),
            "family": e["family"],
            "construction_center_return_hag_m": e["center_hag_m"],
            "primary_status": prim["status"],
            "older_status": ref["status"],
            "cross_grade": pair_rows(prim, ref),
        }
    for family in counts:
        q = [r for r in cases.values() if r["family"] == family]
        groups[family] = {
            "possible_disjoint_lattice_centers": counts[family],
            "selected": len(q),
            "primary_plane": sum(r["primary_status"] == "measured" for r in q),
            "older_plane": sum(r["older_status"] == "measured" for r in q),
            "cross_confirmed": sum(
                r["cross_grade"]["status"] == "dual_confirmed" for r in q
            ),
        }
    out = {
        "strata": groups,
        "flights": rec["flights"],
        "source_map": rec["map"],
        "geometry_sanity": sanity(),
        "cases": cases,
    }
    (HERE / "open-control-results.json").write_text(
        json.dumps(out, indent=1, sort_keys=True) + "\n"
    )
    print(groups, flush=True)


if __name__ == "__main__":
    main()
