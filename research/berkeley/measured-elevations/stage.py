"""Register a scale-printed façade elevation to a mapped stage edge and grade its conserved physical dimensions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon, box

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

HERE = Path(__file__).resolve().parent
FEET = 0.3048
CENTER = 633.6
FLOOR = 593.0
SCALE = 25 * FEET / (538.8 - 367.4)
CORNICE = 311.0
# Manual observations on the 1300-px-wide rendition of the native 5100 x 3312 source scan, page 312.
# It draws the left half of the front and right half of the rear. Restore the right front by symmetry.
COLUMNS = np.array([195.5, 270.4, 346.2, 421.7, 497.8, 573.0])
COLUMNS = np.r_[COLUMNS, 2 * CENTER - COLUMNS[::-1]]
SMALL = [370.0, 529.5, 398.0, 593.0]
CENTRAL = [606.0, 470.0, 2 * CENTER - 606.0, 593.0]
OPENINGS = [
    SMALL,
    CENTRAL,
    [2 * CENTER - SMALL[2], SMALL[1], 2 * CENTER - SMALL[0], SMALL[3]],
]


def metric(x, y):
    return np.stack(
        ((np.asarray(x) - CENTER) * SCALE, (FLOOR - np.asarray(y)) * SCALE), axis=-1
    )


def quad(rect):
    x, y, r, b = rect
    return np.array([[x, y], [r, y], [r, b], [x, b]], float)


def photo_grade(rectangles=OPENINGS):
    # Upper and lower extremities of the second exterior column on each side. Doors are separate test marks.
    src = np.array(
        [
            [270.4, 367.4],
            [270.4, 538.8],
            [2 * CENTER - 270.4, 367.4],
            [2 * CENTER - 270.4, 538.8],
        ]
    )
    dst = np.array([[325.5, 127.0], [333.0, 346.4], [1280.0, 140.0], [1264.0, 359.0]])
    A = []
    values = []
    for (x, y), (u, v) in zip(src, dst):
        A.extend(
            ([x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y])
        )
        values.extend((u, v))
    H = np.r_[np.linalg.solve(A, values), 1].reshape((3, 3))

    def h(xy):
        uvw = np.c_[xy, np.ones(len(xy))] @ H.T
        return uvw[:, :2] / uvw[:, 2, None]

    assert np.max(abs(h(src) - dst)) < 1e-6
    labeled = [
        [[462.5, 332.0], [499.0, 332.1], [498.0, 407.0], [463.4, 407.0]],
        [[765.0, 260.0], [836.0, 261.0], [832.3, 414.0], [765.0, 416.0]],
        [[1101.4, 341.2], [1138.5, 342.0], [1133.0, 415.0], [1099.0, 414.2]],
    ]
    out = []
    for rect, q in zip(rectangles, labeled):
        pred = h(quad(rect))
        p, a = Polygon(pred), Polygon(q)
        out.append(
            {
                "drawn_opening_px": rect,
                "predicted_photo_quad_px": pred.tolist(),
                "reviewed_photo_quad_px": q,
                "iou": p.intersection(a).area / p.union(a).area,
                "centroid_error_px": p.centroid.distance(a.centroid),
            }
        )
    return {
        "camera": "Sanfranman59, 26 April 2009, 1600x1200",
        "normalization": "Planar homography from four column-axis endpoints. Aperture polygons labeled on the same image for evaluation. The camera/marks were selected manually.",
        "drawn_control_px": src.tolist(),
        "photographic_control_px": dst.tolist(),
        "openings": out,
    }


def physical_frame(grid):
    f, _, source = load_map(grid, Path(".cache/osm"))
    p = {i: shape for i, shape, t in f if i in {"w431122954", "w431122967"}}
    line = max(
        shapely.get_parts(
            p["w431122954"].boundary.intersection(p["w431122967"].boundary)
        ),
        key=lambda g: g.length,
    )
    a, b = sorted(np.asarray(line.coords), key=lambda v: -v[1])
    u = (b - a) / np.linalg.norm(b - a)
    v = np.array([-u[1], u[0]])
    return (a + b) / 2, u, v, line.length, source["responses_sha256"]


def scans(survey, center, u, v):
    # Using direct raster observations on a fixed basis. XZ picked only from the map.
    # The deck is on the audience side; the candidate roof is sampled in a narrow corridor of the mapped joint.
    def profile(fn, ground):
        rows = []
        offsets = np.arange(-3, 3.01, 0.25)
        stage_offsets = np.arange(3, 8.01, 1)
        for s in np.arange(-16, 16.01, 1):
            q = center + s * u
            xs = q + offsets[:, None] * v
            ys = q + stage_offsets[:, None] * v
            z = fn(*xs.T)
            deck = fn(*ys.T)
            floor = ground(*ys.T)
            # A ground-classified deck can occur. Use a surface return where supplied, falling back to observed ground.
            deck = np.where(np.isfinite(deck), deck, floor)
            if np.isfinite(z).any() and np.isfinite(deck).any():
                rows.append(
                    {
                        "station": float(s),
                        "crest": float(np.nanmax(z)),
                        "deck": float(np.nanmedian(deck)),
                        "crest_minus_deck_m": float(np.nanmax(z) - np.nanmedian(deck)),
                    }
                )
        return rows

    return {
        "primary": profile(survey.surface, survey.observed_ground),
        "earlier": profile(survey.reference_surface, survey.reference_ground),
    }


def build(stage_floor, center, u, v, folder, sources, rectangles=OPENINGS):
    # Model-local X is the drawing horizontal, Y is elevation and positive local Z faces the audience.
    x0, h = metric(180, CORNICE)
    x1 = metric(2 * CENTER - 180, CORNICE)[0]
    front = box(x0, 0, x1, h)
    for rect in rectangles:
        (left, top), _, (right, _), _ = metric(*quad(rect).T)
        front = front.difference(box(left, -0.01, right, top))
    body = trimesh.creation.extrude_polygon(front, height=2 * FEET, engine="earcut")
    body.vertices[:, 2] *= -1
    body.invert()
    pieces = {"wall-with-three-openings": body}
    for index, x in enumerate(COLUMNS):
        # The report identifies engaged columns; use a half-round, tapered envelope. Fluting and cap carving are unresolved.
        loc = metric(x, 538.8)
        top = metric(x, 374.0)[1]
        theta = np.linspace(0, np.pi, 17)
        radius = 3.5 * FEET / 2
        pts = np.vstack(
            [
                np.c_[
                    loc[0] + r * np.cos(theta),
                    np.full(len(theta), e),
                    r * np.sin(theta),
                ]
                for e, r in [(loc[1], radius), (top, radius * 0.86)]
            ]
        )
        m = trimesh.convex.convex_hull(pts)
        pieces[f"engaged-column-{index + 1:02}"] = m
    meta = {
        "units": "metres",
        "axes": "local X along stage to northwest, Y up, local Z toward audience",
        "scope": "Middle stage wall, three through openings and twelve simplified engaged column envelopes; side wings, stage slab, ornaments, column caps and fluting excluded.",
        "authority": "See attribution in sources and same-stem JSON sidecar. Maps/data from OpenStreetMap contributors, NOAA/USGS airborne surveys and archival documentation.",
        "sources": sources,
        "global_origin_east_up_south_m": [
            float(center[0]),
            float(stage_floor),
            float(center[1]),
        ],
        "local_x_in_east_south": u.tolist(),
        "local_z_in_east_south": v.tolist(),
    }
    scene = trimesh.Scene(metadata=meta)
    for n, m in pieces.items():
        m.visual = trimesh.visual.ColorVisuals(m, face_colors=[179, 172, 154, 255])
        scene.add_geometry(m, geom_name=n, node_name=n)
    # Bake the rigid local-to-campus transform for consumers that import region coordinates directly.
    local = folder / "greek-stage-local.glb"
    local.write_bytes(scene.export(file_type="glb"))
    actual = trimesh.Scene(
        metadata={
            **meta,
            "axes": "Worldblox regional coordinates, east/up/south in metres",
            "standalone_import_origin": "regional origin; subtract campus assembly origin when composing",
        }
    )
    T = np.array(
        [
            [u[0], 0, v[0], center[0]],
            [0, 1, 0, stage_floor],
            [u[1], 0, v[1], center[1]],
            [0, 0, 0, 1.0],
        ]
    )
    for n, m in pieces.items():
        g = m.copy()
        g.apply_transform(T)
        actual.add_geometry(g, geom_name=n, node_name=n)
    model = folder / "greek-stage-registered.glb"
    model.write_bytes(actual.export(file_type="glb"))
    restored = trimesh.load(model, force="scene", process=False)
    assert len(restored.geometry) == len(pieces) and all(
        m.is_watertight and m.is_winding_consistent and m.volume > 0
        for m in restored.geometry.values()
    )
    return {
        "local_sha256": hashlib.sha256(local.read_bytes()).hexdigest(),
        "registered_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "mesh_count": len(pieces),
        "triangles": sum(len(m.faces) for m in pieces.values()),
        "world_bounds_east_up_south_m": restored.bounds.tolist(),
        "local_to_world_m": T.tolist(),
        "all_parts_closed_consistent_positive_volume": True,
        "wall_width_m": float(x1 - x0),
        "wall_to_cornice_m": float(h),
        "wall_thickness_approx_m": 2 * FEET,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    grid = Grid()
    c, u, v, length, hashes = physical_frame(grid)
    sv = prepare_survey(grid, Path(".cache/worldblox"))
    profiles = scans(sv, c, u, v)
    floor = np.median([r["deck"] for r in profiles["primary"]])
    sources = json.loads((HERE / "sources.json").read_bytes())
    asset = build(floor, c, u, v, args.output, sources)
    reviews = {}
    for key, rows in profiles.items():
        heights = [r["crest_minus_deck_m"] for r in rows]
        reviews[key] = {
            "sampled_stations": len(rows),
            "crest_above_stage_q10_q50_q90_m": np.quantile(
                heights, [0.1, 0.5, 0.9]
            ).tolist(),
            "median_signed_difference_from_drawing_m": float(
                np.median(heights) - asset["wall_to_cornice_m"]
            ),
            "observations": rows,
        }
    readout = {
        "drawing_metres_per_normalized_pixel": SCALE,
        "shared_map_edge_m": length,
        "registration": "Center and direction taken from longest shared boundary of stage and backstage OSM parts; floor elevation from 2021 stage-side probes. No independent wall normal offset solved.",
        "source_osm": hashes,
        "primary_lidar_sha256": sv.provenance["primary_lidar"][
            "snapshot_manifest_sha256"
        ],
        "earlier_lidar_sha256": sv.provenance["evaluation_only_lidar"][
            "snapshot_manifest_sha256"
        ],
        "airborne_crest_checks": reviews,
        "photo_check": photo_grade(),
        "asset": asset,
        "sources": sources,
        "campus_changed": False,
    }
    write_json(args.output / "greek-stage-registered.json", readout)
