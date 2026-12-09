"""Apply the measured Bancroft east eave delta to an exact native shell."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _placement_edits, _publish, _value, _verify_mesh
from surveyed_crossings import checksum
from worldblox.studio import put_bytes


ARCHIVE_SHA = "c2aedd7986c1ee2a16d5fe27df46887b06eac05577295b6b62ddb2f1571d1e85"
FEATURE = "w24024508"
HOST = "r02_c04_w24024508_0_0_0_building"
PREFIX = "r02_c04_w24024508_0_"
REPLACEMENTS = {
    "Collision-" + HOST,
    HOST + "-wall-finish",
    HOST + "_clay_tile-roof-finish",
    HOST + "_membrane_roof-roof-finish",
    PREFIX + "ground_photo_attic_granite",
}
ADDITIONS = {PREFIX + item for item in (
    "east_eave_granite", "east_eave_clay_tile", "east_eave_south_cornice_tail",
)}


def without_key(info):
    return {name: value for name, value in info.items() if name != "key"}


def archived_mesh(bundle, row, key, metadata):
    info = {**row["replacement"], "key": key}
    blob = bundle.read(row["file"])
    if sha256(blob).hexdigest() != row["sha256"]:
        raise ValueError(f"Bancroft east archived geometry changed: {info['node']}")
    try:
        _verify_mesh(info, blob, metadata)
    except ValueError as exc:
        raise ValueError(f"Invalid Bancroft east mesh: {info['node']}") from exc
    return info, blob


def replacement_meshes(spec, bundle, metadata, arrays):
    records = {(row["source"]["node"], row["source"]["chunk"]): row for row in spec}
    if records.keys() != {(name, 1) for name in REPLACEMENTS} or len(spec) != len(records):
        raise ValueError("Bancroft east archive has an unexpected replacement scope")
    targets = {}
    for index, current in enumerate(metadata["meshes"]):
        identity = current["node"], current["chunk"]
        if identity not in records:
            continue
        row = records[identity]
        if identity in targets or without_key(current) != row["source"]:
            raise ValueError(f"Bancroft east source mesh properties changed: {identity}")
        blob = _native_blob(arrays[current["key"]])
        if sha256(blob).hexdigest() != row["source_sha256"]:
            raise ValueError(f"Bancroft east source mesh payload changed: {identity}")
        info, replacement = archived_mesh(bundle, row, current["key"], metadata)
        same_metadata = {k: v for k, v in info.items() if k not in {"counts", "faces"}}
        if same_metadata != {k: v for k, v in current.items() if k not in {"counts", "faces"}}:
            raise ValueError(f"Bancroft east replacement changed its material or native placement: {identity}")
        keep = np.ones(current["faces"], dtype=bool)
        keep[row["remove_faces"]] = False
        original_columns = geometry_columns(current, blob)
        updated_columns = geometry_columns(info, replacement)
        if any(not np.array_equal(before[keep], after[:keep.sum()])
               for before, after in zip(original_columns, updated_columns, strict=True)):
            raise ValueError(f"Bancroft east would change retained native corners: {identity}")
        targets[identity] = index, info, replacement, int(keep.sum())
    if targets.keys() != records.keys():
        raise ValueError("The current package lacks a verified Bancroft east host chunk")
    return list(targets.values())


def addition_meshes(spec, bundle, metadata, arrays):
    existing = {row["node"] for row in metadata["meshes"]}
    names = {row["replacement"]["node"] for row in spec}
    if names != ADDITIONS or len(spec) != len(names) or names & existing:
        raise ValueError("Bancroft east archive has duplicate or unrecognized additions")
    additions = []
    offset = len(metadata["meshes"])
    for row in spec:
        while f"mesh_{offset:05}" in arrays:
            offset += 1
        info, blob = archived_mesh(bundle, row, f"mesh_{offset:05}", metadata)
        if info["chunk"] != 1 or info["walkable"] or info.get("collisionProxy"):
            raise ValueError(f"Unsafe Bancroft east visual addition: {info['node']}")
        additions.append((info, blob))
        offset += 1
    return additions


def replay_bancroft_eave(place, geometry_manifest, evidence_dir):
    """Stage an exact native Bancroft patch after the full campus package is emitted."""
    place = Path(place)
    archive = (Path(evidence_dir) / "native-bancroft-eave.zip").read_bytes()
    if sha256(archive).hexdigest() != ARCHIVE_SHA:
        raise ValueError("The Bancroft east replay archive differs from the graded source")
    with ZipFile(BytesIO(archive)) as bundle:
        spec = json.loads(bundle.read("replay.json"))
        if not (np.array_equal(geometry_manifest["bounds_wsen"], spec["bounds_wsen"])
                and np.array_equal(geometry_manifest["assembled_origin_east_up_south_m"], spec["origin"])
                and geometry_manifest["meters_per_stud"] == spec["meters_per_stud"]):
            raise ValueError("The native Bancroft east eave uses a different coordinate frame")
        original_sha = checksum(place)
        conversion = place.with_name("conversion.json")
        prior_conversion = conversion.read_bytes()
        tree = ET.parse(place)
        storage = children_by_name(tree.getroot())["ReplicatedStorage"]
        payload = children_by_name(children_by_name(storage)["WorldbloxPreview"])
        manifest = _value(payload["manifest"])
        metadata = json.loads(manifest.text)
        if json.loads(prior_conversion) != {"place": place.name, **metadata}:
            raise ValueError("Bancroft east native package and conversion sidecar are out of sync")
        if metadata["metersPerStud"] != spec["meters_per_stud"]:
            raise ValueError("Bancroft east native package has a different scale")
        geometry = payload["Geometry"]
        arrays = children_by_name(geometry)
        replacements = replacement_meshes(spec["replaced"], bundle, metadata, arrays)
        additions = addition_meshes(spec["added"], bundle, metadata, arrays)
        if len(spec["placements"]) != 16:
            raise ValueError("Bancroft east grade requires the 16 exact obsolete upper fixtures")
        try:
            edits = _placement_edits(payload, spec["placements"])
        except ValueError as exc:
            raise ValueError("An archived Bancroft east upper fixture differs from the graded source") from exc

    before = sum(row["faces"] for row in metadata["meshes"])
    for index, info, blob, _ in replacements:
        geometry.remove(arrays[info["key"]])
        put_bytes(geometry, info["key"], blob)
        metadata["meshes"][index] = info
    for info, blob in additions:
        put_bytes(geometry, info["key"], blob)
        metadata["meshes"].append(info)
    for value, content in edits:
        value.text = json.dumps(content, separators=(",", ":"), allow_nan=False)
    metadata["triangles"] = sum(row["faces"] for row in metadata["meshes"])
    manifest.text = json.dumps(metadata, separators=(",", ":"), allow_nan=False)
    published_sha = _publish(place, tree, metadata, conversion, prior_conversion)
    verification = spec["verification"]
    return dict(
        feature=FEATURE, input_place_sha256=original_sha, place_sha256=published_sha,
        scope="East cornice, recessed attic, roof transition and end-wall seam",
        suppressed_stock_ids=sorted(spec["placements"]),
        replaced_native_nodes={info["node"]:dict(faces=info["faces"], untouched_faces=retained)
                               for _, info, _, retained in replacements},
        added_native_nodes={info["node"]:info["faces"] for info, _ in additions},
        native_triangle_delta=metadata["triangles"]-before,
        candidate_photo_opening_rays=verification["candidate_photo_opening_rays"],
        independent_older_lidar=verification["vertical_samples"]["older"]["edited_strip"],
        roof_footprint_error_m2=verification["roof_footprint_symmetric_difference_m2"],
    )
