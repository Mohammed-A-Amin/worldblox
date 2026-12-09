"""Replay the LiDAR-backed Sather and Wickson crossings on the native Berkeley scene."""

from dataclasses import replace
from hashlib import file_digest
import runpy
from pathlib import Path

import numpy as np
from shapely import Point, STRtree
import trimesh

from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.mapdata import POINT_PROPS

TRANSFER = Path(__file__).resolve().parents[2] / "transfer"
BRIDGE_FOLDERS = {
    "Sather Road Bridge": ("sather-bridge-survey",),
    "Wickson Road": ("wickson-road-survey", "wickson-sidewalk-survey"),
}
SURFACES = {"ground", "asphalt", "concrete", "pavers", "brick", "grass", "gravel"}


def checksum(file):
    with file.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def prepare_crossings(scenery, evidence_root):
    """Return an independent scenery snapshot using both or neither Wickson input crops."""
    selected, missing = [], {}
    for name, folders in BRIDGE_FOLDERS.items():
        crops = [evidence_root / folder for folder in folders]
        gaps = [
            str(path.relative_to(evidence_root)) for crop in crops
            for filename in ("frame.json", "primary-bridge.npy", "primary-surface.npy")
            if not (path := crop / filename).is_file()
        ]
        if gaps:
            missing[name] = gaps
        else:
            selected.extend(crops)
    if not selected:
        return scenery, {"decks": {}, "missing_evidence": missing}
    # apply_decks fits and mutates Feature objects. Keep the original map geometry reusable.
    fitted = replace(scenery, features=[replace(feature) for feature in scenery.features],
                     bridge_approaches={key: list(entries) for key, entries in scenery.bridge_approaches.items()})
    bridge_dir = TRANSFER / "bridge-decks"
    replay = runpy.run_path(str(bridge_dir / "replay.py"))
    trace = runpy.run_path(str(bridge_dir / "rails.py"))["trace"]
    records = replay["apply_decks"](fitted, selected, joins=True, rails=True, trace_rails=trace)
    # Separate surveyed timber paving from benches, fences, and other wood meshes.
    fitted.walkable_wood = frozenset([
        *records,
        *(way for record in records.values() for way in record["approach_ways"]),
    ])
    fitted.index = STRtree([
        feature.geometry.buffer(8) if feature.kind in POINT_PROPS else feature.geometry
        for feature in fitted.features
    ])
    return fitted, {"decks": records, "missing_evidence": missing}


def add_sather_gate(scene, grid, origin, evidence_root):
    """Fit the surveyed gate and seat its footings against the actual native surfaces."""
    data = evidence_root / "sather-gate-survey"
    names = ("frame.json", "primary-ground.npy", "primary-surface.npy")
    gaps = [str((data / name).relative_to(evidence_root)) for name in names if not (data / name).is_file()]
    if gaps:
        return {"status": "missing evidence", "missing_evidence": gaps, "walkable_nodes": []}
    gate = runpy.run_path(str(TRANSFER / "mapped-gates/reconstruct.py"))
    mesh, frame, ground, piers = gate["reconstruct"](data, shared=True)
    center = Point(frame["center"])
    neighbors = {tile.key for tile in grid.tiles() if tile.polygon.intersects(center.buffer(10))}
    support = [
        node for node in scene.graph.nodes_geometry
        if node[:7] in neighbors and node.split("_")[2] in SURFACES
    ]
    if not support:
        raise ValueError("No assembled ground and paving to support Sather Gate")
    feet = np.flatnonzero(mesh.vertices[:, 1] < mesh.bounds[0, 1] + 0.005)
    xyz = mesh.vertices[feet]
    height = mesh_heights(_world_mesh(scene, support, origin), xyz[:, [0, 2]])
    if not np.isfinite(height).all() or np.max(abs(height - xyz[:, 1])) > 1:
        raise ValueError("Sather Gate footings lack continuous nearby support")
    delta = height - xyz[:, 1]
    mesh.vertices[feet, 1] = height - 0.02
    mesh.apply_translation(-origin)
    owner = next(tile.key for tile in grid.tiles() if tile.polygon.covers(center))
    node = f"{owner}_mapped_gate_{frame['node']}"
    scene.add_geometry(mesh, geom_name=node, node_name=node)
    return {
        "status": "fitted", "node": node, "triangles": len(mesh.faces), "frame": frame,
        "ground_m": ground, "piers": piers, "footings_checked": int(len(feet)),
        "support_minus_initial_base_range_m": [float(delta.min()), float(delta.max())],
        "embed_m": 0.02, "source_sha256": {name: checksum(data / name) for name in names},
        "coverage": "central span and piers; profile, tubing and finish inferred",
        "walkable_nodes": [node],
    }
