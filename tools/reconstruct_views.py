"""Recover sparse multi-view geometry from an explicitly selected capture session."""

import argparse
import json
import re
import shutil
import tempfile
import time
from hashlib import file_digest, sha1, sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from worldblox.export import write_json


def checked_inputs(packet):
    inputs = packet["construction"]
    hashes = [image["sha1"] for image in inputs]
    reserved = {image["sha1"] for image in packet["reserved_for_future_review"]}
    if (
        len(inputs) < 2
        or len(set(hashes)) != len(hashes)
        or reserved.intersection(hashes)
    ):
        raise ValueError(
            "Supply distinct construction photographs disjoint from reserved captures"
        )
    if not all(re.fullmatch("[0-9a-f]{40}", digest) for digest in hashes):
        raise ValueError("A photo lacks a pinned content digest")
    return inputs


def copy_cached_photo(record, cache, destination):
    # Preserve original JPEG/EXIF camera metadata for focal length and lens grouping.
    path = cache / (record["sha1"] + ".jpg")
    if not path.is_file():
        request = Request(
            record["original"],
            headers={
                "User-Agent": "Worldblox/0.1 (UC Berkeley CS180; educational photogrammetry)"
            },
        )
        for attempt in range(5):
            try:
                with urlopen(request, timeout=60) as response:
                    data = response.read()
                break
            except HTTPError as error:
                if error.code not in (429, 502, 503, 504) or attempt == 4:
                    raise
                retry = error.headers.get("Retry-After", "")
                delay = int(retry) if retry.isdigit() else 10 * 2**attempt
                print(
                    f"Source returned {error.code}; retrying after {delay} s",
                    flush=True,
                )
                time.sleep(delay)
        if sha1(data).hexdigest() != record["sha1"]:
            raise ValueError(f"New source revision for {record['file']}")
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as file:
            file.write(data)
        Path(file.name).replace(path)
        time.sleep(2)
    with path.open("rb") as file:
        if file_digest(file, "sha1").hexdigest() != record["sha1"]:
            raise ValueError(f"Cached photograph changed: {record['file']}")
    shutil.copyfile(path, destination)


def reconstruct(packet_path, cache, output):
    import pycolmap

    raw = packet_path.read_bytes()
    packet = json.loads(raw)
    inputs = checked_inputs(packet)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "reconstruction"
        images, sparse = work / "images", work / "sparse"
        images.mkdir(parents=True)
        sparse.mkdir()
        sources = {}
        for source in inputs:
            name = source["sha1"] + ".jpg"
            copy_cached_photo(source, cache, images / name)
            sources[name] = source["file"]
        database = work / "colmap.db"
        pycolmap.extract_features(
            database,
            images,
            extraction_options={"max_image_size": 2000, "num_threads": 4},
            device=pycolmap.Device.cpu,
        )
        pycolmap.match_exhaustive(
            database,
            matching_options={"num_threads": 4},
            verification_options={"ransac": {"random_seed": 42}},
            device=pycolmap.Device.cpu,
        )
        models = pycolmap.incremental_mapping(
            database,
            images,
            sparse,
            options={"num_threads": 4, "random_seed": 42, "min_model_size": 3},
        )
        components = []
        for key, model in sorted(models.items()):
            model.export_PLY(work / f"component-{key}.ply")
            components.append(
                {
                    "component": key,
                    "reconstruction_directory": f"sparse/{key}",
                    "registered": sorted(
                        sources[model.image(i).name] for i in model.reg_image_ids()
                    ),
                    "sparse_points": model.num_points3D(),
                    "mean_track_length": model.compute_mean_track_length(),
                    "mean_reprojection_px": model.compute_mean_reprojection_error(),
                }
            )
        result = {
            "feature_id": packet["feature_id"],
            "method": "COLMAP CPU SIFT, exhaustive geometrically filtered matching, incremental mapping",
            "pycolmap_version": pycolmap.__version__,
            "split_sha256": sha256(raw).hexdigest(),
            "construction_images": len(inputs),
            "reserved_images_read": 0,
            "components": components,
            "metric_alignment": "unregistered",
            "campus_geometry_promoted": False,
            "sources": sources,
        }
        write_json(work / "result.json", result)
        work.rename(output)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("packet", type=Path)
    cli.add_argument("--cache", type=Path, default=Path(".cache/construction-photos"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(reconstruct(args.packet, args.cache, args.output)))
