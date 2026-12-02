"""Assemble source-selected native roof solids into an existing textured campus GLB."""

import argparse
import json
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np
import trimesh
from shapely import polygons, union_all

from research.berkeley.roofer.campus_grade import choose
from research.berkeley.roofer.foundations import bottom, clearances, stations
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.export import MAX_TRIANGLES, write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

glb = import_module("research.berkeley.circulation-refinement.assemble")


def silhouette(mesh):
    roof = mesh.triangles[mesh.face_normals[:, 1] > 1e-8]
    return union_all(polygons(roof[:, :, [0, 2]]))


def textured_native(original, native):
    """Recover the tile's orthographic texture projection and existing solid wall swatch."""
    if original.visual.kind != "texture":
        raise ValueError("no original orthographic atlas")
    up = original.face_normals[:, 1] > 1e-8
    roof = np.unique(original.faces[up])
    uv = original.visual.uv
    support = np.c_[original.vertices[roof][:, [0, 2]], np.ones(len(roof))]
    projection, _, rank, _ = np.linalg.lstsq(support, uv[roof], rcond=None)
    if rank != 3 or np.max(abs(support @ projection - uv[roof])) > 1e-5:
        raise ValueError(
            "original roof has multiple or unsupported texture projections"
        )
    side = np.unique(uv[original.faces[~up]].reshape(-1, 2), axis=0)
    if len(side) != 1:
        raise ValueError("original shell has multiple wall swatches")
    # glTF vertices can carry one normal and UV. Split triangle corners for sharp eaves.
    vertices = native.triangles.reshape(-1, 3)
    face_uv = np.broadcast_to(side[0], (len(vertices), 2)).copy()
    outward = np.repeat(native.face_normals[:, 1] > 1e-8, 3)
    top = vertices[outward]
    face_uv[outward] = np.c_[top[:, [0, 2]], np.ones(len(top))] @ projection
    if face_uv.min() < -1e-4 or face_uv.max() > 1.0001:
        raise ValueError("roof outside assigned atlas")
    return trimesh.Trimesh(
        vertices,
        np.arange(len(vertices)).reshape(-1, 3),
        vertex_normals=np.repeat(native.face_normals, 3, axis=0),
        visual=trimesh.visual.TextureVisuals(
            uv=face_uv, material=original.visual.material
        ),
        process=False,
    )


def assemble(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    info = json.loads((args.region / "manifest.json").read_bytes())
    base_placement = json.loads((args.region / "with-south-hall.json").read_bytes())
    parent_sha = glb.file_hash(args.parent)
    guard = json.loads(args.terrain_receipt.read_bytes())
    if (
        guard["source_sha256"] != base_placement["output_sha256"]
        or parent_sha != guard["assembly_sha256"]
    ):
        raise ValueError("Wrong guarded terrain or landmark parent")
    proof = glb.verify_original_assets(args.region / "with-south-hall.glb", args.parent)
    if any(guard.get(k) != v for k, v in proof.items()):
        raise ValueError("Parent failed independent terrain proof")
    native = json.loads((args.candidates / "run.json").read_bytes())
    grid = Grid(info["bounds_wsen"], info["tile_size_m"])
    survey = prepare_survey(grid, args.cache / "worldblox")
    buildings, _, osm = load_map(grid, args.cache / "osm")
    if (
        native["construction_snapshot"]
        != {
            "map": osm["responses_sha256"],
            "survey": survey.provenance["primary_lidar"]["snapshot_manifest_sha256"],
        }
        or native["imagery_sha256"] != survey.provenance["naip"]["sha256"]
    ):
        raise ValueError("Reconstruction and construction sources must match")
    origin = np.array(info["assembled_origin_east_up_south_m"])
    np.testing.assert_allclose(native["origin"], origin, atol=1e-8, rtol=0)
    polys = {k: p.intersection(grid.polygon) for k, p, _ in buildings}
    scene = trimesh.load(args.parent, force="scene", process=False)
    nodes = feature_nodes(scene, info["features"], base_placement)
    tree, wire = glb.GLB_TOOLS["read_glb"](args.parent, parent_sha)
    binary = bytearray(wire)
    names = {n["name"]: n for n in tree["nodes"]}
    refs = Counter(n["mesh"] for n in tree["nodes"])
    rows, replaced = {}, {}
    tiles = list(grid.tiles()) if args.preserve_ground_contact else []
    for feature in info["features"]:
        ident = feature["id"]
        record = native["features"][ident]
        if ident == base_placement["feature_id"]:
            rows[ident] = {"route": "registered landmark"}
            continue
        if record["status"] != "exported" or record["triangles"] > MAX_TRIANGLES:
            rows[ident] = {
                "route": record["status"]
                if record["status"] != "exported"
                else "mesh budget"
            }
            continue
        if len(nodes[ident]) != 1 or not nodes[ident][0].endswith("_building"):
            rows[ident] = {"route": "attached or multiple exterior meshes"}
            continue
        name = nodes[ident][0]
        transform, body = scene.graph[name]
        np.testing.assert_allclose(transform[:3, :3], np.eye(3), atol=1e-9)
        if refs[names[name]["mesh"]] != 1:
            raise ValueError("Unexpected shared mesh binding")
        baseline = scene.geometry[body]
        candidate_file = args.candidates / "models" / (ident + ".glb")
        if glb.file_hash(candidate_file) != record["sha256"]:
            raise ValueError("Candidate content digest changed")
        mesh = trimesh.load(candidate_file, force="mesh", process=False)
        if len(mesh.faces) >= len(baseline.faces):
            rows[ident] = {"route": "no mesh budget gain"}
            continue
        base_world = baseline.copy()
        base_world.apply_translation(transform[:3, 3] + origin)
        mesh.apply_translation(origin)
        selection = choose(base_world, mesh, polys[ident], survey)
        rows[ident] = selection
        if selection["route"] != "use_native":
            continue
        if args.preserve_ground_contact:
            xy = stations(polys[ident])
            ground_nodes = [
                t.key + "_ground" for t in tiles if t.polygon.intersects(polys[ident])
            ]
            terrain = mesh_heights(_world_mesh(scene, ground_nodes, origin), xy)
            support = clearances(
                bottom(base_world, xy) - terrain, bottom(mesh, xy) - terrain
            )
            rows[ident] = {**selection, "foundation": support}
            if not support["common"] or support["lost"] or support["new_gap"]:
                rows[ident]["route"] = "preserve foundation contact"
                continue
        mesh.apply_translation(-origin - transform[:3, 3])
        a, b = [silhouette(m) for m in (baseline, mesh)]
        overlap = a.intersection(b).area
        if min(a.area, b.area) <= 0 or min(overlap / a.area, overlap / b.area) < 0.99:
            rows[ident] = {**selection, "route": "silhouette coverage"}
            continue
        try:
            textured = textured_native(baseline, mesh)
        except ValueError as e:
            rows[ident] = {**selection, "route": str(e)}
            continue
        glb.replace_ground(tree, binary, names[name], textured)
        replaced[name] = {
            "id": ident,
            "candidate_sha256": record["sha256"],
            "triangles": len(mesh.faces),
            "before_triangles": len(baseline.faces),
            "original_coverage": overlap / a.area,
            "candidate_coverage": overlap / b.area,
        }
    if not replaced:
        raise ValueError("No geometry was eligible for substitution")
    tree["buffers"][0]["byteLength"] = len(binary)
    model = out / "campus.glb"
    model.write_bytes(glb.GLB_TOOLS["wire_glb"](tree, binary))
    original = glb.GLB_TOOLS["read_glb"](args.parent)
    final = glb.GLB_TOOLS["read_glb"](model)
    if bytes(final[1][: len(original[1])]) != bytes(original[1]):
        raise ValueError("Source buffer changed")
    for k in set(original[0]) - {"accessors", "buffers", "bufferViews", "meshes"}:
        if original[0][k] != final[0][k]:
            raise ValueError(f"Scene resource changed: {k}")
    before, after = [
        glb.GLB_TOOLS["scene_signatures"](pair) for pair in (original, final)
    ]
    if before.keys() != after.keys():
        raise ValueError("Node inventory changed")
    for key in before:
        np.testing.assert_array_equal(before[key][1], after[key][1])
        if (before[key][0] != after[key][0]) != (key in replaced):
            raise ValueError(f"Unexpected signature at {key}")
    reloaded = trimesh.load(model, force="scene", process=False)
    for name, record in replaced.items():
        transform, meshname = reloaded.graph[name]
        placed = reloaded.geometry[meshname]
        source = trimesh.load(
            args.candidates / "models" / (record["id"] + ".glb"),
            force="mesh",
            process=False,
        )
        np.testing.assert_allclose(
            placed.triangles + transform[:3, 3], source.triangles, rtol=0, atol=0.00003
        )
        record["roundtrip_max_coordinate_error_m"] = float(
            np.max(abs(placed.triangles + transform[:3, 3] - source.triangles))
        )
    output = {
        "assembly_sha256": glb.file_hash(model),
        "parent_sha256": parent_sha,
        "native_run_sha256": glb.file_hash(args.candidates / "run.json"),
        "mode": native["mode"],
        "route_counts": dict(Counter(r["route"] for r in rows.values())),
        "feature_routes": rows,
        "replaced_nodes": replaced,
        "verified_unchanged_nodes": len(before) - len(replaced),
        "unchanged_transforms": len(before),
        "unchanged_landmark_nodes": len(base_placement["inserted_nodes"]),
        "preserved_images": len(tree["images"]),
        "preserved_materials": len(tree["materials"]),
    }
    write_json(out / "assembly.json", output)
    print(
        {
            k: output[k]
            for k in ("route_counts", "assembly_sha256", "verified_unchanged_nodes")
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("region", "parent", "terrain-receipt", "candidates", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--preserve-ground-contact", action="store_true")
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    assemble(p.parse_args())
