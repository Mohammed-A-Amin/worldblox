"""Add measured facade observations in a metric wall plane to their mapped feature."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals
from shapely.geometry import Polygon
import shapely
import trimesh

from .portico import portico_profiles


@lru_cache(maxsize=1)
def _registry():
    rows = {}
    for path in sorted(
        (Path(__file__).parent / "data" / "facades").glob("*-observations.json")
    ):
        item = json.loads(path.read_text())
        rows[item["feature_id"]] = item
    return rows


def _extrude(poly, axis, normal, origin, ground, near, far, color):
    tri = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    xyz = np.array([np.asarray(t.exterior.coords)[:3] for t in tri])
    coords, faces = np.unique(xyz.reshape(-1, 2), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3)
    a, b = (
        coords[faces[:, 1]] - coords[faces[:, 0]],
        coords[faces[:, 2]] - coords[faces[:, 0]],
    )
    reverse = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
    faces[reverse] = faces[reverse, ::-1]
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, first, count = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    a, b = edges[first[count == 1]].T
    n = len(coords)
    triangles = np.vstack(
        [
            faces,
            faces[:, ::-1] + n,
            np.column_stack((b, a, a + n)),
            np.column_stack((b, a + n, b + n)),
        ]
    )
    layers = []
    for offset in (far, near):
        xy = origin + coords[:, :1] * axis + normal * offset
        layers.append(np.column_stack((xy[:, 0], ground + coords[:, 1], xy[:, 1])))
    mesh = trimesh.Trimesh(np.vstack(layers), triangles, process=False)
    if mesh.volume < 0:
        mesh.invert()
    mesh.visual.face_colors = [*color, 255]
    return trimesh.graph.smooth_shade(mesh, angle=np.deg2rad(30), facet_minarea=None)


def _observed_texture(mesh, origin, axis, grade, bounds, material):
    xmin, ymin, xmax, ymax = bounds
    station = (mesh.vertices[:, [0, 2]] - origin) @ axis
    uv = np.column_stack(
        (
            (station - xmin) / (xmax - xmin),
            (mesh.vertices[:, 1] - grade - ymin) / (ymax - ymin),
        )
    )
    mesh.visual = TextureVisuals(uv=uv, material=material)
    return mesh


def apply_facade(fid, grid, survey, pieces, meta):
    data = _registry().get(fid)
    if not data:
        return pieces, meta
    origin = np.array(grid.project(*data["axis_origin_lonlat"]))
    axis = np.array(grid.project(*data["axis_positive_lonlat"])) - origin
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    base_xy = origin + axis * data["datum_station_m"] + normal * 0.8
    grade = float(np.asarray(survey.ground(*base_xy)))
    texture = data["wall_texture"]
    support = Polygon(texture["support_profile_m"])
    with Image.open(
        Path(__file__).parent / "data" / "facades" / texture["file"]
    ) as image:
        material = PBRMaterial(
            name=fid + "_east_masonry",
            baseColorTexture=image.copy(),
            metallicFactor=0,
            roughnessFactor=1,
        )
    textured_solids, plain_solids = [], []
    for record in data["openings"]:
        outline = Polygon(record["profile_m"]).buffer(0)
        if not isinstance(outline, Polygon) or outline.is_empty:
            continue
        solid = textured_solids if support.covers(outline) else plain_solids
        inner = outline.buffer(-0.075, join_style="mitre")
        frame = outline.difference(inner) if isinstance(inner, Polygon) else outline
        solid.append(
            _extrude(frame, axis, normal, origin, grade, 0.015, 0.125, (161, 155, 140))
        )
        if isinstance(inner, Polygon) and not inner.is_empty:
            solid.append(
                _extrude(
                    inner,
                    axis,
                    normal,
                    origin,
                    grade,
                    0.035,
                    0.065,
                    tuple(record["observed_rgb"]),
                )
            )
    additions = []
    if plain_solids:
        additions.append(("observed_openings", trimesh.util.concatenate(plain_solids)))
    if textured_solids:
        openings = trimesh.util.concatenate(textured_solids)
        additions.append(
            (
                "observed_openings_textured",
                _observed_texture(
                    openings, origin, axis, grade, texture["metric_bounds"], material
                ),
            )
        )
    panel = _extrude(
        support, axis, normal, origin, grade, 0.02, 0.055, data["observed_brick_rgb"]
    )
    additions.append(
        (
            "observed_masonry",
            _observed_texture(
                panel, origin, axis, grade, texture["metric_bounds"], material
            ),
        )
    )
    if portico := data.get("portico"):
        for part, profile, near, far in portico_profiles(portico):
            solid = _extrude(
                profile, axis, normal, origin, grade, near, far, (174, 166, 150)
            )
            additions.append(("portico_" + part, solid))
        meta = {
            **meta,
            "portico": {
                "evidence": portico["basis"],
                "points_m": portico["points_m"],
                "reprojection_max_px": portico["reprojection_max_px"],
                "estimates": "Hidden face thickness, unmeasured tread count and intermediate landing transitions are procedural estimates.",
            },
        }
    for name, mesh in pieces:
        # Restrict the photograph-derived masonry color to walls facing the observed direction.
        normals = mesh.face_normals
        visible = (np.abs(normals[:, 1]) < 0.05) & (
            (normals[:, [0, 2]] @ normal) > 0.98
        )
        station = (mesh.triangles_center[:, [0, 2]] - origin) @ axis
        lower, upper = data["observed_wall_stations_m"]
        visible &= (station >= lower) & (station <= upper)
        colors = mesh.visual.face_colors.copy()
        colors[visible, :3] = data["observed_brick_rgb"]
        mesh.visual.face_colors = colors
    return [*pieces, *additions], {
        **meta,
        "facade": "assisted metric registration; two-view confirmed east wall openings",
        "facade_openings": len(data["openings"]),
        "facade_area": "east elevation only",
        "facade_textured_m2": round(support.area, 2),
        "facade_texture_support": texture["support_description"],
        "facade_evidence": data["registration"],
        "facade_sources": data["sources"],
        "facade_render_depth": "0.125 m render relief; physical reveal depth unmeasured",
    }
