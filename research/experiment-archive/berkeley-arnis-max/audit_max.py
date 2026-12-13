"""Compare the native balanced and maximum Arnis manifests one chunk at a time."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import ijson

LAYERS = ("buildings", "roads", "rails", "water", "props", "landuse", "barriers")

def audit(path, spacing):
    counts, materials = Counter(), Counter()
    chunks, shell_digests = set(), {}
    with path.open("rb") as stream:
        metadata = next(ijson.items(stream, "meta", use_float=True))
    with path.open("rb") as stream:
        for chunk in ijson.items(stream, "chunks.item", use_float=True):
            cid = chunk["id"]
            assert cid not in chunks
            chunks.add(cid)
            terrain = chunk["terrain"]
            assert terrain["cellSizeStuds"] == spacing
            cells = (256 // spacing) ** 2
            assert len(terrain["heights"]) == cells
            assert terrain["terrainMesh"]["trianglesB64"]
            counts["terrain_cells"] += cells
            if grid := terrain.get("materials"):
                assert len(grid) == cells
                counts["material_grid_cells"] += len(grid)
                materials.update(grid)
            for layer in LAYERS:
                counts[layer] += len(chunk.get(layer, []))
            for building in chunk["buildings"]:
                counts["buildings_with_roof_color"] += bool(building.get("roofColor"))
                shell = building["shellMesh"]
                counts["shell_triangles"] += shell["triangleCount"]
                assert building["id"] not in shell_digests
                key = hashlib.sha256()
                for field in ("verticesB64", "trianglesB64"):
                    key.update(shell[field].encode("ascii"))
                shell_digests[building["id"]] = (cid, key.hexdigest())
    counts["chunks"] = len(chunks)
    return metadata, chunks, shell_digests, {"counts": counts, "terrain_materials": materials}

base, maximum, out = map(Path, sys.argv[1:])
base_meta, base_chunks, base_shells, base_report = audit(base, 4)
maximum_meta, maximum_chunks, maximum_shells, max_report = audit(maximum, 1)
assert base_meta["bbox"] == maximum_meta["bbox"]
assert base_meta["metersPerStud"] == maximum_meta["metersPerStud"] == 0.28
assert maximum_chunks
result = {
    "bbox": maximum_meta["bbox"],
    "meters_per_stud": 0.28,
    "balanced": base_report,
    "maximum": max_report,
    "same_chunk_ids": base_chunks == maximum_chunks,
    "matching_building_geometry": sum(base_shells.get(k) == v for k,v in maximum_shells.items()),
}
out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
