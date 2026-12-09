"""Replay measured library roofs with materials documented by ground views."""

from hashlib import file_digest

import numpy as np
import shapely
import trimesh

from realism_study import read
from worldblox.architectural_materials import metric_uv


SOURCE_SHA = "06e06c93a0de37085a8b9fc370562b4725f119cca6e37de2b6c0c273d5f3263a"
MATERIAL_REFERENCE = {
    "w24024508": "https://commons.wikimedia.org/wiki/File:Bancroft_Library_-_University_of_California,_Berkeley_-_DSC04902.JPG",
    "r21101411": "https://www.ratcliffarch.com/projects/uc-berkeley-bancroft-library",
}


def footprint(mesh):
    return shapely.union_all(shapely.polygons(mesh.triangles[:, :, [0, 2]]))


def replay_library_roofs(surface, proxies, manifest, evidence_dir):
    """Replace visual and collision top faces without retaining aerial pixels."""
    metadata = read(evidence_dir/"roof-patch.json")
    for key in ("bounds_wsen", "assembled_origin_east_up_south_m", "meters_per_stud"):
        if not np.array_equal(metadata[key], manifest[key]):
            raise ValueError(f"Library roof source frame differs at {key}")
    source = evidence_dir/metadata["glb"]
    with source.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SOURCE_SHA:
            raise ValueError("Unexpected library roof geometry archive")
        stream.seek(0)
        roofs = trimesh.load_scene(stream, file_type="glb", process=False)

    staged = []
    for fid, reference in MATERIAL_REFERENCE.items():
        row = metadata["buildings"][fid]
        visual_node = row["remove_visual"]
        host = row["collision_node"].removeprefix("Collision-")
        visual_matrix, visual_key = surface.graph[visual_node]
        existing = surface.geometry[visual_key].copy().apply_transform(visual_matrix)
        collision_matrix, original_proxy = proxies[host]
        proxy = original_proxy.copy().apply_transform(collision_matrix)
        measured_pose, measured_key = roofs.graph[fid]
        measured = roofs.geometry[measured_key].copy().apply_transform(measured_pose)
        difference = footprint(existing).symmetric_difference(footprint(measured)).area
        if difference > .005:
            raise ValueError(f"Library roof does not meet its original shell: {fid}")
        existing_top = proxy.face_normals[:, 1] > .5
        if np.flatnonzero(existing_top).tolist() != row["remove_collision_face_indices"]:
            raise ValueError(f"The library collision shell differs from the checked source: {fid}")
        sides = proxy.submesh([np.flatnonzero(~existing_top)], append=True, repair=False)
        collision = trimesh.util.concatenate([sides, measured])
        # Ground photos establish continuous tile runs and gray service decks.
        # Smooth the pitch classification across neighbors to reject sampling noise.
        unit_up = measured.face_normals[:, 1]
        area = measured.area_faces
        slope_sum = unit_up * area
        weight = area.copy()
        left, right = measured.face_adjacency.T
        for target, source_face in ((left, right), (right, left)):
            np.add.at(slope_sum, target, unit_up[source_face] * area[source_face])
            np.add.at(weight, target, area[source_face])
        average_up = slope_sum / weight
        pitched = (average_up < .982) & (unit_up > .70)
        visuals = {}
        for mask, material in ((pitched, "clay_tile"), (~pitched, "membrane_roof")):
            if mask.any():
                part = measured.submesh([np.flatnonzero(mask)], append=True, repair=False)
                node = visual_node.removesuffix("-roof-finish") + "_" + material + "-roof-finish"
                visuals[node] = metric_uv(part, material)
        result = dict(feature=fid, photo_reference=reference, replacement_triangles=len(measured.faces),
                      nodes=list(visuals), footprint_drift_m2=difference,
                      independent_holdout=row["independent_holdout"],
                      materials="Ground-photo tile and service-deck finish. Slope classification approximates boundaries.")
        staged.append((host, visual_node, collision, visuals, result))

    for host, original, collision, visuals, _ in staged:
        surface.graph.transforms.remove_node(original)
        proxies[host] = (np.eye(4), collision)
        for node, mesh in visuals.items():
            surface.add_geometry(mesh, node_name=node, geom_name=node)
    return [row[-1] for row in staged]
