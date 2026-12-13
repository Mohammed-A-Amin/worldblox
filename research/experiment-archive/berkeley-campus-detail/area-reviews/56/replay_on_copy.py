"""Publish a Bancroft eave trial in a separate copy of a finished native build."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from benchmark_native import load_place
from native_bancroft_eave import FEATURE, PREFIX, replay_bancroft_eave
from native_doe_north_portico import replay_doe_north_portico
from surveyed_crossings import checksum
from worldblox.export import write_json


EVIDENCE = Path(__file__).resolve().parent


def run(source, destination, *, doe=False):
    source = source.resolve()
    destination = destination.resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("Choose a new output directory outside the source campus build")
    receipt = json.loads((source / "Generation evidence.json").read_bytes())
    [place_entry] = receipt["studio_places"]
    relative_place = Path(place_entry["path"])
    source_place = (source / relative_place).resolve()
    source_sha = place_entry["sha256"]
    if not source_place.is_relative_to(source) or checksum(source_place) != source_sha:
        raise ValueError("The source campus place differs from its completed generation receipt")
    geometry_dir = source / "Rebuilt/geometry"
    manifest = json.loads((geometry_dir / "manifest.json").read_bytes())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bancroft-eave-copy-", dir=destination.parent) as scratch:
        stage = Path(scratch) / "campus"
        place = stage / relative_place
        place.parent.mkdir(parents=True)
        shutil.copy2(source_place, place)
        for filename in ("conversion.json", "Open in Roblox Studio.command", "open_preview.py"):
            companion = source_place.with_name(filename)
            if companion.is_file():
                shutil.copy2(companion, place.with_name(filename))
        for filename in ("manifest.json", "sources.json", "verification.json"):
            original = geometry_dir / filename
            if original.is_file():
                target = stage / "Rebuilt/geometry" / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, target)
        for filename in ("cameras.json", "survey-canopy.json"):
            if (source / filename).is_file():
                shutil.copy2(source / filename, stage / filename)
        refinement = receipt["campus_refinement"]
        if doe:
            refinement["doe_north_portico"] = replay_doe_north_portico(place, manifest, EVIDENCE.parent / "54")
            receipt["photographed_building_overrides"] += 1
        detail = replay_bancroft_eave(place, manifest, EVIDENCE)
        metadata, recipe, *_ = load_place(place)
        [place_entry] = receipt["studio_places"]
        place_entry["sha256"] = detail["place_sha256"]
        receipt["facade_modules"] = len(recipe["modules"])
        receipt["native_triangles"] = metadata["triangles"]
        receipt["window_modules_by_kit"] = dict(Counter(row["kit"] for row in recipe["modules"]
            if row["id"].startswith("facade-") and row["kit"] not in {"Entry", "Storefront"}))
        if "recessed_facades" in receipt:
            actual = [row for row in recipe["modules"] if row["kit"].startswith("Inset-")]
            receipt["recessed_facades"].update(recessed_modules=len(actual),
                doorways=sum(row["kit"].endswith("Entry") for row in actual))
        refinement["bancroft_east_eave"] = detail
        native_counts = Counter()
        for row in metadata["meshes"]:
            native_counts[row["node"]] += row["faces"]
        [attic] = [row for row in refinement["ground_photo_facades"]
                   if row["feature"] == FEATURE and row.get("section") == "attic"]
        attic["mesh_triangles"]["granite"] = native_counts[PREFIX + "ground_photo_attic_granite"]
        [roof] = [row for row in refinement["library_roofs"] if row["feature"] == FEATURE]
        roof["replacement_triangles"] = sum(native_counts[node] for node in roof["nodes"])
        write_json(stage / "Generation evidence.json", receipt)
        assert checksum(source_place) == source_sha
        assert checksum(place) == place_entry["sha256"]
        stage.rename(destination)
    print(destination / relative_place, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--doe", action="store_true", help="Replay the verified Doe north portico before Bancroft")
    run(**vars(parser.parse_args()))
