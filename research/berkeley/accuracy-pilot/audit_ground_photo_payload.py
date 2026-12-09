"""Check that every recorded photo and roof component is present in the packed place."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re

from audit_native_walls import streamed_values
from benchmark_native import once, read
from worldblox.export import write_json


def audit(build):
    receipt = read(build/"Generation evidence.json")
    place = once(build)
    with place.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != receipt["studio_places"][0]["sha256"]:
        raise ValueError("Native place differs from the recorded photo build")
    match = re.compile(r"r\d+_c\d+_(.+)_\d+_ground_photo_(.+)")
    _, payload = next(streamed_values(place, {"manifest"}))
    native = json.loads(payload)
    found, counts = defaultdict(dict), defaultdict(int)
    for row in native["meshes"]:
        if parsed := match.fullmatch(row["node"]):
            fid, material = parsed.groups()
            found[fid][material] = found[fid].get(material, 0) + row["faces"]
        counts[row["node"]] += row["faces"]

    refinement = receipt["campus_refinement"]
    expected_facades = defaultdict(dict)
    for data in refinement["ground_photo_facades"]:
        section = data.get("section")
        for role, faces in data["mesh_triangles"].items():
            material = f"{section}_{role}" if section else role
            expected_facades[data["feature"]][material] = faces
    eave = refinement.get("bancroft_east_eave", {})
    eave_replacements = {name: row["faces"] for name, row in eave.get("replaced_native_nodes", {}).items()}
    for node, faces in eave_replacements.items():
        if parsed := match.fullmatch(node):
            feature, material = parsed.groups()
            if material not in expected_facades[feature]:
                raise ValueError(f"Bancroft replay replaced an unknown photo component: {node}")
            expected_facades[feature][material] = faces
    photos = {}
    for feature, expected in expected_facades.items():
        if found[feature] != expected:
            raise ValueError(f"Packed facade material triangle counts differ for {feature}")
        photos[feature] = found[feature]
    roofs = {}
    for roof in refinement.get("library_roofs", ()):
        expected = roof["replacement_triangles"]
        if set(roof["nodes"]) <= eave_replacements.keys():
            expected = sum(eave_replacements[node] for node in roof["nodes"])
        if sum(counts[node] for node in roof["nodes"]) != expected:
            raise ValueError(f"Packed library roof triangles differ for {roof['feature']}")
        roofs[roof["feature"]] = {node: counts[node] for node in roof["nodes"]}
    latimer = refinement.get("latimer_north_plaza", {}).get("nodes", {})
    trees = refinement.get("esplanade_trees", {}).get("replacement_nodes", {})
    eave_nodes = eave.get("added_native_nodes", {})
    doe_nodes = refinement.get("doe_north_portico", {}).get("mesh_triangles", {})
    clerestory = refinement.get("physics_south_clerestory", {}).get("mesh_triangles", {})
    mccone = refinement.get("mccone_south_canopy", {}).get("nodes", {})
    for node, expected in {**latimer, **trees, **eave_nodes, **doe_nodes, **eave_replacements, **clerestory, **mccone}.items():
        if counts[node] != expected:
            raise ValueError(f"Packed native triangle counts differ for {node}")
    gate = refinement.get("ground_photo_gate", {}).get("fixture_nodes", ())
    if not all(counts[node] > 0 for node in gate):
        raise ValueError("Packed campus is missing Sather Gate photo fixtures")
    return dict(place=str(place), sha256=digest, meters_per_stud=native["metersPerStud"],
                facades=photos, roofs=roofs, latimer=latimer, esplanade_trees=trees,
                bancroft_east_eave=eave_nodes, doe_north_portico=doe_nodes,
                physics_south_clerestory=clerestory, mccone_south_canopy=mccone,
                sather_gate={node: counts[node] for node in gate})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.build))
