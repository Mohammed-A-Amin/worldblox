"""Place the measured P476 east frontage on Anthropology and Art Practice."""

from hashlib import file_digest
import json

import numpy as np
import trimesh

from worldblox.studio_preview import check_glb


FEATURE = "w24025043"
EDGE = "w24025043-e0013"
SOURCE_HASH = "a1daa9f93c14d46e7b90c97689eb142a3171c06ac8288573bc5e6991a876c1ad"
REFERENCE = "https://odac.berkeley.edu/wayfinding/campus-buildings/anthropology-art-practice"


def add_art_practice(scene, manifest, package, observations):
    """Check the source frame and existing host contact before adding facade detail."""
    source = json.loads((package / "manifest.json").read_bytes())
    provenance = json.loads((package / "sources.json").read_bytes())
    if (tuple(source["bounds_wsen"]) != tuple(manifest["bounds_wsen"])
            or source["axes"] != manifest["axes"]
            or source["meters_per_stud"] != manifest["meters_per_stud"]):
        raise ValueError("Art Practice and native campus use different geographic frames")
    edge = json.loads((observations / "edges.json").read_bytes())["features"][EDGE]
    if edge["feature"] != FEATURE:
        raise ValueError("Art Practice observation has a different map host")
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    source_origin = np.asarray(source["assembled_origin_east_up_south_m"])
    feature, = (f for f in manifest["features"] if f["id"] == FEATURE)
    prefix = feature["owner"] + "_" + FEATURE + "_"
    meshes = []
    for node in sorted(scene.graph.nodes_geometry):
        if node.startswith(prefix) and node.endswith("_building"):
            pose, key = scene.graph[node]
            meshes.append(scene.geometry[key].copy().apply_transform(pose))
    if not meshes:
        raise ValueError("Art Practice facade needs its original shell")
    shell = trimesh.util.concatenate(meshes)
    row, = provenance["bay_backing"]["observations"]
    lo, hi = (row["bay_backing"]["eave"][k] for k in ("start_m", "end_m"))
    start, along, outward = map(np.asarray, (edge["start"], edge["axis"], edge["outward"]))
    centers = start + np.linspace(lo, hi-.25, 37)[:, None] * along
    offsets = centers + 3 * outward
    eyes = np.c_[offsets[:, 0], np.full(37, 101.5), offsets[:, 1]] - origin
    headings = np.tile([-outward[0], 0, -outward[1]], (len(eyes), 1))
    hits, traced, _ = shell.ray.intersects_location(eyes, headings, multiple_hits=False)
    drift = abs((hits[:, [0, 2]] + origin[[0, 2]] - start) @ outward)
    if len(traced) != len(eyes) or max(drift) > .05:
        raise ValueError("Art Practice frontage does not meet the modern shell at the surveyed wall")
    asset = package / "campus.glb"
    with asset.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
        if digest != SOURCE_HASH or source["assembly_sha256"] != digest:
            raise ValueError("Unexpected Art Practice source mesh")
        file.seek(0)
        check_glb(file)
        imported = trimesh.load_scene(file, file_type="glb", process=False)
    wanted = {prefix + "e0013_transfer_ledge_" + part for part in ("repeated_projections", "bay_backing")}
    if not wanted <= set(imported.graph.nodes_geometry):
        raise ValueError("Art Practice balcony and backing nodes are missing")
    placed = []
    for node in sorted(wanted):
        transform, key = imported.graph[node]
        mesh = imported.geometry[key]
        transform = transform.copy()
        transform[:3, 3] += source_origin - origin
        name = prefix + "surveyed_east_" + node.rsplit("_ledge_", 1)[1]
        scene.add_geometry(mesh, node_name=name, geom_name=name, transform=transform)
        placed.append(dict(node=name, triangles=len(mesh.faces)))
    return dict(feature=FEATURE, edge=EDGE, site="Anthropology and Art Practice east frontage",
                photo_reference=REFERENCE, source_sha256=digest, mesh_nodes=placed, contact_probes=len(eyes),
                max_contact_offset_m=float(max(drift)), station_bounds_m=[lo, hi], source_edge=edge,
                elevation_bounds_m=[97.09, row["bay_backing"]["eave"]["height_m"]],
                construction="Surveyed balcony decks, guards, piers and eave. Glazing proportions estimated from the east exterior reference.")
