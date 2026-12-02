"""Transfer G03 measurements to existing interior roof vertices of complete exteriors."""

import argparse
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import trimesh
from points import HERE, digest

from worldblox.campus_building_grade import feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.export import write_json

BASE = Path("build/berkeley-campus-conservative/campus.glb")
PLACEMENT = BASE.parent / "verified-placement.json"
REGION = Path("build/constrained-ground-fit/native")
CROP = Path("build/eave-edges/berkeley")
OUT = CROP / "shell-trial"


def helper(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(path):
    return json.loads(path.read_bytes())


def shell_geometry(mesh):
    # glTF duplicates textured vertices at UV/normal seams. Match exact position
    # copies, never approximate-weld neighboring surface detail.
    groups, inverse = np.unique(mesh.vertices, axis=0, return_inverse=True)
    faces = inverse[mesh.faces]
    weld = trimesh.Trimesh(groups, faces, process=False)
    tri = mesh.vertices[mesh.faces]
    up = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1]
    locked = np.zeros(len(groups), dtype=bool)
    locked[np.unique(faces[up <= 1e-8])] = True
    return weld, ~locked[inverse], inverse


def correction(mesh, world_vertices, interior, edges, estimates, patch):
    xyz = world_vertices
    offers = []
    for edge in edges:
        key = edge["id"]
        if key not in patch.geometry:
            continue
        diff = xyz[:, [0, 2]] - edge["start"]
        along = diff @ edge["axis"]
        across = diff @ edge["outward"]
        keep = interior & (along >= 3) & (along <= edge["length_m"] - 3)
        keep &= (across >= -2.75) & (across <= -0.4) & (across <= estimates[key] - 0.35)
        i = np.flatnonzero(keep)
        offer = np.full(len(xyz), np.nan)
        if len(i):
            offer[i] = mesh_heights(patch.geometry[key], xyz[i][:, [0, 2]]) - xyz[i, 1]
        offers.append(offer)
    shifts = np.zeros(len(mesh.vertices))
    if not offers:
        return shifts, 0
    arr = np.asarray(offers)
    hits = np.isfinite(arr).any(axis=0)
    if hits.any():
        sample = arr[:, hits]
        delta = np.nanmedian(sample, axis=0)
        agree = np.nanmax(sample, axis=0) - np.nanmin(sample, axis=0) <= 0.15
        allowed = agree & (abs(delta) >= 0.06) & (abs(delta) <= 1.50)
        shifts[np.flatnonzero(hits)[allowed]] = np.clip(delta[allowed], -0.40, 0.40)
    return shifts, int(hits.sum())


def primitive(assembly, node):
    part = assembly.tree["meshes"][assembly.nodes[node]["mesh"]]
    if len(part["primitives"]) != 1 or part["name"] != node:
        raise ValueError("Expected one material primitive in each ordinary shell")
    return part["primitives"][0]


def stream(assembly, index):
    a = assembly.tree["accessors"][index]
    view = assembly.tree["bufferViews"][a["bufferView"]]
    assert (
        a["type"] == "VEC3" and a["componentType"] == 5126 and "byteStride" not in view
    )
    off = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    return (
        np.frombuffer(assembly.binary, dtype="<f4", offset=off, count=3 * a["count"])
        .reshape(-1, 3)
        .copy()
    )


def apply(assembly, name, mesh, shifts):
    prim = primitive(assembly, name)
    attrs = prim["attributes"]
    if "TANGENT" in attrs:
        raise ValueError("Would need a new tangent space for this material")
    previous = stream(assembly, attrs["POSITION"])
    assert np.array_equal(previous, mesh.vertices)
    vertices = previous.copy()
    vertices[:, 1] += shifts
    changed = (previous != vertices).any(axis=1)
    assembly._append_vec3(prim, "POSITION", vertices)
    if "NORMAL" in attrs:
        normals = stream(assembly, attrs["NORMAL"])
        normal_ids = np.unique(mesh.faces[changed[mesh.faces].any(axis=1)])
        updated = trimesh.Trimesh(vertices, mesh.faces, process=False)
        normals[normal_ids] = updated.vertex_normals[normal_ids]
        assembly._append_vec3(prim, "NORMAL", normals)


def inputs(crop, patch_dir):
    source = load(crop / "edges.json")
    freeze = load(crop / "frozen-predictions.json")
    estimates = {
        r["id"]: r["predictions_m"]["source_with_zero_fallback"] for r in freeze
    }
    verify = load(patch_dir / "run.json")
    assert (
        digest(patch_dir / "source_with_zero_fallback.glb")
        == verify["outputs"]["source_with_zero_fallback"]["sha256"]
    )
    assert (
        digest(crop / "frozen-predictions.json") == verify["frozen_prediction_sha256"]
    )
    return source, freeze, estimates


def horizontal_gate(source, freeze, crop=CROP):
    file = crop / "primary_lidar.npz"
    assert digest(file) == source["flights"]["primary_lidar"]["cropped_sha256"]
    out = []
    with np.load(file) as raw:
        for r in freeze:
            key = r["id"]
            wall = r["primary"]["median_wall_plane_m"]
            roof = r["primary"]["median_roof_edge_m"]
            along = raw[key][:, 0]
            ends = (
                []
                if not len(along)
                else [float(along.min()), float(r["length_m"] - along.max())]
            )
            ends_covered = len(ends) == 2 and max(ends) <= 0.50
            credible = (
                wall is not None
                and roof is not None
                and abs(wall - roof) <= 0.25
                and abs(roof) >= 0.35
            )
            out.append(
                {
                    "id": key,
                    "roof_m": roof,
                    "wall_m": wall,
                    "both_ends_covered": ends_covered,
                    "distance_to_nearest_return_at_ends_m": ends,
                    "shared_wall_offset_supported": credible,
                    "horizontal_move_eligible": credible and ends_covered,
                }
            )
    return out


def construct(
    *,
    base=BASE,
    region=REGION,
    crop=CROP,
    output=OUT,
    placement=PLACEMENT,
    patch_dir=None,
):
    patch_dir = patch_dir or crop / "roof-preview"
    patch = patch_dir / "source_with_zero_fallback.glb"
    source, frozen, estimates = inputs(crop, patch_dir)
    manifest = load(region / "manifest.json")
    receipt = load(placement) if placement is not None else None
    expected = receipt["output_sha256"] if receipt else manifest["assembly_sha256"]
    assert digest(base) == expected
    sc = trimesh.load(base, force="scene", process=False)
    names = feature_nodes(sc, manifest["features"], receipt)
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    patches = trimesh.load(patch, force="scene", process=False)
    assembly_type = helper(
        "shell_writer", HERE.parent / "roof-residuals/assembly.py"
    ).RoofAssembly
    file = assembly_type(base.read_bytes())
    groups = defaultdict(list)
    for edge in source["features"].values():
        groups[edge["feature"]].append(edge)
    horizontal = horizontal_gate(source, frozen, crop)
    assert not any(e["horizontal_move_eligible"] for e in horizontal), (
        "New endpoint evidence requires joined-wall testing"
    )
    features = []
    for ident, edges in groups.items():
        shells = [n for n in names[ident] if n.endswith("_building")]
        assert len(shells) == 1
        name = shells[0]
        transform, geom = sc.graph[name]
        assert np.array_equal(transform[:3, :3], np.eye(3))
        mesh = sc.geometry[geom]
        weld, interior, inverse = shell_geometry(mesh)
        info = {
            "id": ident,
            "shell_node": name,
            "zone": edges[0]["zone"],
            "edges": [r["id"] for r in edges],
            "original_closed": bool(weld.is_watertight),
            "original_consistent": bool(weld.is_winding_consistent),
            "original_volume_m3": float(weld.volume),
            "original_components": int(weld.body_count),
        }
        if not weld.is_volume:
            features.append({**info, "route": "retain_input_topology"})
            continue
        xyz = mesh.vertices + transform[:3, 3] + origin
        change, hits = correction(mesh, xyz, interior, edges, estimates, patches)
        duplicate_mins = np.full(len(weld.vertices), np.inf)
        duplicate_maxes = np.full(len(weld.vertices), -np.inf)
        np.minimum.at(duplicate_mins, inverse, change)
        np.maximum.at(duplicate_maxes, inverse, change)
        assert (duplicate_maxes == duplicate_mins).all()
        unique = int(np.count_nonzero(duplicate_maxes))
        if unique:
            apply(file, name, mesh, change)
        features.append(
            {
                **info,
                "route": "update_interior" if unique else "retain_no_supported_delta",
                "render_vertex_hits": hits,
                "changed_distinct_roof_vertices": unique,
                "max_shift_m": float(abs(change).max()),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    target = output / "candidate.glb"
    file.write(target)
    record = {
        "input_sha256": digest(base),
        "candidate_sha256": digest(target),
        "protocol_sha256": digest(HERE / "shell-protocol.md"),
        "construction_patch_sha256": digest(patch),
        "origin_east_up_south_m": origin.tolist(),
        "routes": dict(Counter(r["route"] for r in features)),
        "features": features,
        "wall_corner_gates": horizontal,
    }
    write_json(output / "construction.json", record)
    write_json(
        output / "run.json",
        {"outputs": {"candidate": {"sha256": record["candidate_sha256"]}}},
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    construct()
