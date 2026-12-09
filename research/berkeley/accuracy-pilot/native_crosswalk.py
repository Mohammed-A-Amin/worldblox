"""Seat surveyed North Gate markings on the generated native roadway."""

from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
from shapely import Polygon, contains_xy, union_all
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.export import linear_colors
from worldblox.mapdata import _draped
from worldblox.studio_preview import check_glb
from worldblox.terrain_fit import raster_centers

TILE = "r00_c04"
SOURCE = Path(__file__).resolve().parents[2]/"transfer/north-wall/survey-crosswalk.json"
LAYERS = ("asphalt", "concrete", "pavers", "paint", "ground")


def surfaces_for(scene, tile, roles):
    surfaces = {}
    for role in roles:
        meshes = []
        for name in scene.graph.nodes_geometry:
            if name.startswith(f"{tile}_{role}"):
                tf, key = scene.graph[name]
                meshes.append(scene.geometry[key].copy().apply_transform(tf))
        surfaces[role] = trimesh.util.concatenate(meshes) if meshes else None
    return surfaces


def add_north_gate_markings(scene, origin):
    raw = SOURCE.read_bytes()
    surfaces = surfaces_for(scene, TILE, LAYERS)
    if surfaces["asphalt"] is None:
        raise ValueError("The mapped North Gate crossing needs its native road mesh")

    def heights(xz, role):
        mesh = surfaces[role]
        return mesh_heights(mesh, xz) if mesh is not None else np.full(len(xz), np.nan)

    paint = surfaces["paint"]
    existing = (union_all([p for t in paint.triangles if (p := Polygon(t[:, [0, 2]])).area > 1e-10])
                if paint is not None else Polygon())
    rows = []
    for number, entry in enumerate(json.loads(raw)):
        center = np.array(entry["center"]) - origin[[0, 2]]
        corners = np.array(entry["outline"]) - origin[[0, 2]]
        poly = Polygon(corners)
        mids = (corners + np.roll(corners, 1, axis=0))/2
        rays = np.vstack((corners, mids)) - center
        points = np.unique((center + np.linspace(0, 1, 7)[:, None, None]*rays).reshape(-1, 2), axis=0)
        road = heights(points, "asphalt")
        other = np.fmax.reduce([heights(points, role) for role in ("concrete","pavers","ground")])
        detail = {"outline": number, "probes": len(points)}
        rows.append(detail)
        if existing.intersection(poly).area > 1e-8 or np.isfinite(heights(points, "paint")).any():
            detail["status"] = "existing native paint"
            continue
        if not np.isfinite(road).all() or np.any(other > road + .025):
            detail["status"] = "asphalt attachment not supported"
            continue
        mesh = _draped(poly, None, .014, fixed_height=lambda xy: heights(xy, "asphalt"), thickness=.008)
        if mesh is None:
            detail["status"] = "drape failed"
            continue
        inner = center + .999*(points-center)
        clearance = mesh_heights(mesh, inner) - heights(inner, "asphalt")
        if not np.isfinite(clearance).all() or not (.003 < clearance.min() <= clearance.max() < .04):
            detail["status"] = "native road clearance outside tolerance"
            continue
        node = f"{TILE}_survey_crosswalk_{number:02}"
        mesh.visual.vertex_colors = linear_colors(np.tile([225,224,209,255],(len(mesh.vertices),1)).astype("u1"))
        scene.add_geometry(mesh,node_name=node,geom_name=node)
        detail.update(status="fitted", node=node, clearance_m=[float(clearance.min()),float(clearance.max())])
    return {
        "source": str(SOURCE.relative_to(Path(__file__).resolve().parents[3])),
        "source_sha256": sha256(raw).hexdigest(), "tile": TILE,
        "counts": dict(Counter(row["status"] for row in rows)), "markings": rows,
    }


def add_big_c(scene, origin, review_dir, map_source):
    """Replay the verified Big C trace against the current terrain mesh."""
    measured = json.loads((review_dir/"measurements.json").read_bytes())
    mapped_hash = measured["source_osm_sha256"]
    if mapped_hash not in map_source["responses_sha256"].values() or measured["feature_id"] != "n2582763312":
        raise ValueError("The Big C trace needs the matching campus source map")
    outline = Polygon(np.asarray(measured["outline_absolute_east_south_m"])-origin[[0,2]])
    if not outline.is_valid or abs(outline.area-measured["reference_projected_area_m2"]) > .01:
        raise ValueError("The Big C trace area does not match its reviewed control")
    tile = "r00_c10"
    ground = surfaces_for(scene, tile, ("ground",))["ground"]
    if ground is None:
        raise ValueError("The Big C trace needs its native terrain surface")
    with (review_dir/"n2582763312-big-c.glb").open("rb") as source:
        digest = file_digest(source,"sha256").hexdigest()
        if digest != measured["artifact_sha256"]:
            raise ValueError("The Big C trace does not match its reviewed mesh")
        source.seek(0)
        check_glb(source)
        mesh = trimesh.load_scene(source, file_type="glb", process=False).to_geometry()
    mesh.apply_translation(np.asarray(measured["tile_local_to_absolute_grid_translation_m"])-origin)
    samples = raster_centers(outline.bounds,.25,(.125,.125))
    probes = samples[contains_xy(outline,*samples.T)]
    fit = mesh_heights(mesh,probes)-mesh_heights(ground,probes)
    if not np.isfinite(fit).all() or np.min(fit) < .015 or np.max(fit) > .06:
        raise ValueError("The Big C trace does not clear its hillside surface")
    name = f"{tile}_survey_big_c"
    scene.add_geometry(mesh,node_name=name,geom_name=name)
    return dict(node=name, tile=tile, source_id=measured["feature_id"], source_aerial_sha256=measured["source_aerial_sha256"],
                asset_sha256=digest, area_m2=outline.area, clearance_m=[float(fit.min()), float(fit.max())],
                scope="Visible painted outline with inferred canopy-obscured edge")
