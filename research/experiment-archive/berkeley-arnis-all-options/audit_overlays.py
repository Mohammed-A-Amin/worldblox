"""Validate the direct imagery and confirm the previous geometry shards still match."""
from itertools import zip_longest
import json
from pathlib import Path
import sys

import ijson
from PIL import Image

reference, manifest, output = map(Path, sys.argv[1:])
with reference.open("rb") as a, manifest.open("rb") as b:
    for field in ("schemaVersion", "meta", "chunkRefs"):
        a.seek(0)
        b.seek(0)
        assert next(ijson.items(a, field, use_float=True)) == next(ijson.items(b, field, use_float=True)), field
    a.seek(0)
    b.seek(0)
    count = 0
    black = 0
    over_vertex = 0
    over_face = 0
    geom_a = ijson.items(a, "chunks.item", use_float=True)
    geom_b = ijson.items(b, "chunks.item", use_float=True)
    for left, right in zip_longest(geom_a, geom_b):
        assert left is not None and right is not None
        png = manifest.parent / right.pop("terrainTexturePath")
        rgba = manifest.parent / right.pop("terrainTextureRgbaPath")
        assert left == right, right["id"]
        mesh = right["terrain"]["terrainMesh"]
        def item_count(encoded):
            byte_count = len(encoded) // 4 * 3 - (len(encoded) - len(encoded.rstrip("=")))
            assert byte_count % 12 == 0
            return byte_count // 12
        over_vertex += item_count(mesh["verticesB64"]) > 60_000
        over_face += item_count(mesh["trianglesB64"]) > 20_000
        with Image.open(png) as image:
            assert image.size == (512, 512) and image.mode == "RGB"
            assert image.convert("RGBA").tobytes() == rgba.read_bytes(), rgba
            null = image.getcolors(512*512)
            black += next((n for n, color in null if color == (0, 0, 0)), 0)
        count += 1
assert count == 437 and black == 0, (count, black)
result = {"verified_textures": count, "texture_dimensions": [512, 512],
          "black_pixels": black, "base_payloads_identical": count,
          "terrain_over_60000_vertices": over_vertex, "terrain_over_20000_faces": over_face}
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
