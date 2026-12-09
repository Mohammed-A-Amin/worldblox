"""Replay the measured Doe north portico onto a compatible packed campus place."""

import base64
from hashlib import sha256
import json
from pathlib import Path
import os
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import children_by_name, geometry_columns
from surveyed_crossings import checksum
from worldblox.studio import put_bytes

FEATURE = "r21101411"
TILE = "r02_c04"
HOST = f"{TILE}_{FEATURE}_0_0_0_building"
COLLISION = "Collision-" + HOST
WALL = HOST + "-wall-finish"
ROOF_NODES = {f"{HOST}_clay_tile-roof-finish", f"{HOST}_membrane_roof-roof-finish"}
ORIGIN = [783.0683062573597, 57.0, 405.1282866519269]
APPROACH_TILE_ORIGIN = [-209.62830625735967, 0.0, -118.40828665192686]
ARCHIVE_SHA = "c7ab2c53187ad37a30db065d6770888ef1cfc2ac3192c39d89159f1d84dd5455"
PLACEMENT_SHA = "778948304a5de026ca093836da7df10d450c74e9633ca81c265832583b904ecf"
RECESS = "Doe-North-Recess"


def _value(item):
    return item.find('Properties/string[@name="Value"]')


def _read_archive_file(directory, name, digest):
    source = directory / name
    if source.parent != directory or not source.is_file():
        raise ValueError(f"Missing Doe north portico archive input: {name}")
    data = source.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Doe north portico archive input changed: {name}")
    return data


def _native_blob(folder):
    parts = children_by_name(folder)
    return base64.b64decode("".join(_value(part).text for _, part in sorted(parts.items())), validate=True)


def _placement_edits(payload, frozen):
    """Verify the exact old trims and preserve every unrelated placement and batch."""
    config = _value(payload["LocalFacadePlacements"])
    recipe = json.loads(config.text)
    batches = children_by_name(payload["FacadeBatches"]) if "FacadeBatches" in payload else {}
    sources = [(config, recipe["modules"], recipe), *[
        (value, json.loads(value.text), None)
        for _, item in sorted(batches.items()) if (value := _value(item)) is not None
    ]]
    edits, found = [], {}
    for value, entries, root in sources:
        retained = []
        for row in entries:
            ident = row["id"]
            if ident not in frozen:
                retained.append(row)
                continue
            if ident in found or row != frozen[ident]:
                raise ValueError(f"Doe north facade placement drifted: {ident}")
            found[ident] = row
        if len(retained) < len(entries):
            if root is not None:
                root["modules"] = retained
            edits.append((value, retained if root is None else root))
    if found.keys() != frozen.keys():
        raise ValueError("The current Doe north facade recipe is missing archived stock trims")
    return edits


def _verify_mesh(info, blob, metadata):
    if not 0 < info["faces"] <= 20_000 or not set(info["maps"].values()) <= metadata["images"].keys():
        raise ValueError(f"Doe north archive mesh has invalid triangles or texture maps: {info['node']}")
    columns = geometry_columns(info, blob)
    if not all(np.isfinite(column).all() for column in columns):
        raise ValueError(f"Nonfinite Doe north archive mesh attributes: {info['node']}")
    positions = columns[0] + info["center"]
    low, high = np.asarray(metadata["bounds"])
    if (positions < low - 1e-4).any() or (positions > high + 1e-4).any():
        raise ValueError(f"Doe north archive mesh exceeds the original regional bounds: {info['node']}")


def _replacement_meshes(bundle, metadata, arrays, evidence_dir):
    verified = {(row["manifest_mesh"]["node"], row["manifest_mesh"]["chunk"]): row
                for row in bundle["replacement_meshes"]}
    if verified.keys() != {(WALL, 1), (COLLISION, 1)}:
        raise ValueError("Doe north archive must contain only the known wall and localized collision replacements")
    targets = {}
    for index, current in enumerate(metadata["meshes"]):
        identity = current["node"], current["chunk"]
        if identity not in verified:
            continue
        if identity in targets:
            raise ValueError(f"Doe north package has duplicate chunks: {identity}")
        row = verified[identity]
        archived = row["manifest_mesh"]
        expected = {k: v for k, v in archived.items() if k not in {"key", "counts", "faces"}}
        actual = {k: v for k, v in current.items() if k not in {"key", "counts", "faces"}}
        if actual != expected:
            raise ValueError(f"Doe north host metadata changed: {identity}")
        old = _native_blob(arrays[current["key"]])
        if sha256(old).hexdigest() != row["old_geometry_sha256"]:
            raise ValueError(f"Doe north host geometry changed: {identity}")
        new = {**current, "counts": archived["counts"], "faces": archived["faces"]}
        blob = _read_archive_file(evidence_dir, row["replacement_file"], row["replacement_geometry_sha256"])
        _verify_mesh(new, blob, metadata)
        targets[identity] = index, new, blob
    if targets.keys() != verified.keys():
        raise ValueError("The current package is missing one of the exact Doe north host chunks")
    return list(targets.values())


def _addition_meshes(bundle, metadata, arrays, evidence_dir):
    existing = {row["node"] for row in metadata["meshes"]}
    seen = set(arrays)
    additions = []
    for row in bundle["addition_meshes"]:
        info = row["manifest_mesh"]
        if (
            not info["node"].startswith("Doe-North-")
            or info["node"] in existing
            or info["key"] in seen
            or info.get("collisionProxy")
            or bool(info["walkable"]) != (info["node"] == RECESS)
        ):
            raise ValueError(f"Unsafe or duplicate Doe north portico mesh: {info['node']}")
        blob = _read_archive_file(evidence_dir, row["file"], row["sha256"])
        _verify_mesh(info, blob, metadata)
        additions.append((info, blob))
        seen.add(info["key"])
    recesses = [info for info, _ in additions if info["walkable"]]
    if len(recesses) != 1:
        raise ValueError("Expected one closed Doe north recess with its measured walkable tread")
    return additions


def _publish(place, tree, metadata, conversion, original_conversion):
    """Validate both staged files, then commit the complete Roblox place last."""
    next_conversion = json.dumps({"place": place.name, **metadata}, indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(prefix=".doe-portico-", dir=place.parent) as scratch:
        staged = Path(scratch)
        new_place = staged / place.name
        new_conversion = staged / conversion.name
        backup = staged / "prior-conversion.json"
        tree.write(new_place, encoding="utf-8", xml_declaration=True)
        new_conversion.write_text(next_conversion)
        backup.write_bytes(original_conversion)
        new_sha = checksum(new_place)
        with new_place.open("rb") as stream:
            os.fsync(stream.fileno())
        with new_conversion.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(new_conversion, conversion)
        try:
            os.replace(new_place, place)
        except OSError:
            os.replace(backup, conversion)
            raise
    return new_sha


def replay_doe_north_portico(place, geometry_manifest, evidence_dir):
    """Finish the native package while retaining its surveyed roof and exterior routes."""
    place = Path(place)
    evidence_dir = Path(evidence_dir)
    origin = geometry_manifest["assembled_origin_east_up_south_m"]
    assembly, = (tile for tile in geometry_manifest["tiles"] if tile["id"] == TILE)
    if (
        not np.allclose(origin, ORIGIN, atol=1e-7, rtol=0)
        or not np.allclose(assembly["translation_in_assembled_m"], APPROACH_TILE_ORIGIN, atol=1e-7, rtol=0)
        or geometry_manifest["meters_per_stud"] != 0.28
    ):
        raise ValueError("The current Doe north portico uses a different Berkeley assembly frame")
    bundle = json.loads(_read_archive_file(evidence_dir, "native-delta.json", ARCHIVE_SHA))
    frozen = json.loads(_read_archive_file(evidence_dir, "compiler-targets.json", PLACEMENT_SHA))["placements"]
    if set(bundle["suppress_placement_ids"]) != frozen.keys():
        raise ValueError("Doe north archive conflicts with its pinned facade trim recipe")

    source_sha = checksum(place)
    conversion = place.with_name("conversion.json")
    original = conversion.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())["ReplicatedStorage"]
    payload = children_by_name(children_by_name(storage)["WorldbloxPreview"])
    manifest = _value(payload["manifest"])
    metadata = json.loads(manifest.text)
    if json.loads(original) != {"place": place.name, **metadata}:
        raise ValueError("Doe north conversion sidecar is out of sync with its native package")
    if metadata["metersPerStud"] != 0.28 or not ROOF_NODES <= {info["node"] for info in metadata["meshes"]}:
        raise ValueError("Doe north requires the measured Doe roof and the correct native scale")
    layouts = _placement_edits(payload, frozen)
    geometry = payload["Geometry"]
    arrays = children_by_name(geometry)
    replacements = _replacement_meshes(bundle, metadata, arrays, evidence_dir)
    additions = _addition_meshes(bundle, metadata, arrays, evidence_dir)
    for index, info, blob in replacements:
        geometry.remove(arrays[info["key"]])
        put_bytes(geometry, info["key"], blob)
        metadata["meshes"][index] = info
    for info, blob in additions:
        put_bytes(geometry, info["key"], blob)
        metadata["meshes"].append(info)
    for value, data in layouts:
        value.text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    metadata["triangles"] = sum(row["faces"] for row in metadata["meshes"])
    manifest.text = json.dumps(metadata, separators=(",", ":"), allow_nan=False)
    new_sha = _publish(place, tree, metadata, conversion, original)
    return {
        "feature": FEATURE,
        "scope": "Central north entrance, sealed recessed vestibule and seven retained trim fragments",
        "input_place_sha256": source_sha,
        "place_sha256": new_sha,
        "mesh_triangles": {info["node"]: info["faces"] for info, _ in additions},
        "replaced_native_nodes": [info["node"] for _, info, _ in replacements],
        "suppressed_stock_ids": sorted(frozen),
        "walkable_recess": RECESS,
        "roof_nodes_retained": sorted(ROOF_NODES),
        "collider": "The existing Doe shell is trimmed only behind the measured north opening.",
        "photo": "https://commons.wikimedia.org/wiki/File:Doe_Library,_main_facade,_July_2018.jpg",
        "close_photo": "https://dac.berkeley.edu/node/1710",
        "engineering_plan": "https://digicoll.lib.berkeley.edu/record/265186/files/berkeley_space_plan_v3_1-4.pdf#page=127",
    }
