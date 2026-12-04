"""Repackage pinned Berkeley exports with the compiler's optional ground detail."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from PIL import Image

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.groundcover import ground_detail_domain
from worldblox.street_review import pinned_scenery
from worldblox.survey import prepare_survey
from worldblox.terrain import detail_ground_texture
from worldblox.verify import verify

HERE = Path(__file__).resolve().parent


def aerial_view(scene, tile_id):
    tree = scene.tree
    material, = (m for m in tree["materials"] if m.get("name") == f"aerial_{tile_id}")
    texture = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    return tree["images"][tree["textures"][texture]["source"]]


def replace_image(scene, image, payload):
    scene.binary.extend(b"\0" * (-len(scene.binary) % 4))
    views = scene.tree["bufferViews"]
    image["bufferView"] = len(views)
    views.append({"buffer": 0, "byteOffset": len(scene.binary), "byteLength": len(payload)})
    scene.binary.extend(payload)


def repackage(base, composite, output, cache):
    raw = runpy.run_path(str(HERE / "roof-residuals/assembly.py"))["RoofAssembly"]
    glb = runpy.run_path(str(HERE / "south-hall/place_in_campus.py"))
    digest = glb["sha"]
    manifest = json.loads((base / "manifest.json").read_text())
    sources = json.loads((base / "sources.json").read_text())
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    tiles = {tile.key: tile for tile in grid.tiles()}
    scenery = pinned_scenery(grid, cache, sources["map"]["responses_sha256"])
    with patch("urllib.request.urlopen", side_effect=RuntimeError("Missing frozen Berkeley survey")):
        survey = prepare_survey(grid, cache / "worldblox", source="alameda")
    if survey.provenance != sources["survey"]:
        raise ValueError("The survey cache differs from this build")
    clean = (base / manifest["assembly"]).read_bytes()
    if digest(clean) != manifest["assembly_sha256"]:
        raise ValueError("The input assembly differs from its manifest")
    scene = raw(clean)
    combined = raw(composite.read_bytes())
    output.mkdir()
    (output / "tiles").mkdir()
    (output / "terrain").symlink_to((base / "terrain").resolve(), target_is_directory=True)
    for filename in ("scale-28m.glb", "place_tiles.luau"):
        os.link(base / filename, output / filename)

    rows = []
    for tile in manifest["tiles"]:
        tile_id = tile["id"]
        path = base / tile["glb"]
        wire = path.read_bytes()
        if digest(wire) != tile["sha256"]:
            raise ValueError(f"Tile differs from its manifest: {tile_id}")
        piece = raw(wire)
        images = [aerial_view(r, tile_id) for r in (piece, scene, combined)]
        packets = [glb["view_bytes"](r.tree["bufferViews"][img["bufferView"]], r.binary)
                   for r, img in zip((piece, scene, combined), images, strict=True)]
        if packets[1:] != [packets[0], packets[0]]:
            raise ValueError(f"Input textures disagree between tile and assembly: {tile_id}")
        with Image.open(BytesIO(packets[0])) as image:
            grass = ground_detail_domain(scenery, tiles[tile_id])
            updated = detail_ground_texture(image, tile["bounds_east_south_m"], survey, grass)
            if updated is image:
                os.link(path, output / tile["glb"])
                continue
            reduced = np.asarray(updated.resize(image.size, Image.Resampling.BOX), dtype=float)
            old = np.asarray(image, dtype=float)
            payload = BytesIO()
            updated.save(payload, format="PNG", compress_level=3)
            rows.append({
                "tile": tile_id,
                "input_pixels": list(image.size),
                "output_pixels": list(updated.size),
                "mean_absolute_native_rgb_change": float(np.mean(abs(reduced - old))),
                "encoded_bytes": len(payload.getvalue()),
            })
        for r, img in zip((piece, scene, combined), images, strict=True):
            replace_image(r, img, payload.getvalue())
        piece.write(output / tile["glb"])
        tile["sha256"] = digest((output / tile["glb"]).read_bytes())
    if not rows:
        raise ValueError("The supplied scene has no usable vegetation colour and near-infrared support")
    scene.write(output / manifest["assembly"])
    combined.write(output / "campus-with-south-hall.glb")
    campus = output / manifest["assembly"]
    manifest.update(
        assembly_sha256=digest(campus.read_bytes()),
        assembly_bytes=campus.stat().st_size,
        ground_detail="Synthesized vegetation detail from aerial colour, near-infrared support and mapped land cover (v2)",
    )
    write_json(output / "manifest.json", manifest)
    write_json(output / "sources.json", sources)
    write_json(output / "ground-detail-receipt.json", {
        "input_composite_sha256": digest(composite.read_bytes()),
        "output_composite_sha256": digest((output / "campus-with-south-hall.glb").read_bytes()),
        "tiles": rows,
    })
    verify(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("composite", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    repackage(args.base, args.composite, args.output, args.cache)
