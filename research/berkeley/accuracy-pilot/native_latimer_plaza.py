"""Replay Latimer Hall's measured north frontage on the native plaza."""

from hashlib import file_digest

import numpy as np
import trimesh

from realism_study import read


FEATURE = "w24024502"
HOST = "r01_c06_w24024502_0_0_0_building"
WALL = FEATURE + "-0-1"
SOURCES = {
    "validation.json": "7e8653295657b8f3b71ba4909f10e66a45bd1d4c2622ec709f16a7fb54ca7d86",
    "latimer-north-patch.glb": "c744da287c66dc1302d53093c524b871e8f652e0ef2e62fee9762b0cb97caeae",
}


def replay_latimer_plaza(scene, manifest, placed, evidence):
    """Install the attributed, survey-graded bays in their verified assembled frame."""
    for name, expected in SOURCES.items():
        with (evidence/name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Latimer north frontage evidence changed: {name}")
    record = read(evidence/"validation.json")
    if (HOST not in scene.graph.nodes_geometry or manifest["meters_per_stud"] != .28 or
            not np.array_equal(manifest["assembled_origin_east_up_south_m"], record["origin_m"])):
        raise ValueError("Latimer plaza patch is assigned to a different campus shell")
    matches = {item["id"] for item in placed if item["wall"] == WALL}
    suppress = set(record["suppress_placement_ids"])
    if len(suppress) != 89 or not suppress <= matches:
        raise ValueError("Latimer's procedural frontage no longer matches its reviewed exclusions")
    overlay = trimesh.load_scene(evidence/"latimer-north-patch.glb", process=False)
    if set(overlay.graph.nodes_geometry) != set(record["patch_faces"]):
        raise ValueError("Latimer north frontage is missing a measured component")
    parts = []
    for node, expected in record["patch_faces"].items():
        pose, key = overlay.graph[node]
        mesh = overlay.geometry[key]
        if len(mesh.faces) != expected or mesh.visual.kind != "vertex":
            raise ValueError("Latimer north frontage geometry or materials changed")
        parts.append((node, mesh, pose))
    for node, mesh, pose in parts:
        scene.add_geometry(mesh, node_name=node, geom_name=node, transform=pose)
    placed[:] = [item for item in placed if item["id"] not in suppress]
    return dict(
        feature=FEATURE, scope="Five north plaza bays between six measured piers",
        wall=WALL, source_photos=["https://www.berkeley.edu/wp-content/uploads/2024/04/latimer.jpg",
                                 "https://odac.berkeley.edu/wayfinding/campus-buildings/latimer-hall"],
        structural_reference="https://peer.berkeley.edu/publications/2006-01",
        photo_mesh_hash=SOURCES["latimer-north-patch.glb"],
        prior_modules_removed=len(suppress), packed_candidate_grade=record["grades"],
        nodes=record["patch_faces"], rendered_materials="Procedural concrete, glazing and metal",
        limits="Glazing, rails and panel depths approximate the photographed arrangement.",
    )
