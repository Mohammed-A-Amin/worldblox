"""Screen mapped stair centerlines against the native outdoor triangles."""
import json
from pathlib import Path
import re

import numpy as np
from shapely.geometry import box

from check_native import OUT, CASING, MANIFEST, PLACE, selected_payloads, unpack
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def main():
    meta = json.loads((CASING / "conversion.json").read_bytes())
    manifest = json.loads(MANIFEST.read_bytes())
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    ids = ("r03_c03", "r03_c04", "r03_c05")
    tiles = {t["id"]: box(*t["bounds_east_south_m"]) for t in manifest["tiles"] if t["id"] in ids}
    outdoor = re.compile(r"_(brick|concrete|asphalt|pavers|gravel|stone|wood)_|_ground$")
    selected = [r for r in meta["meshes"] if r["node"].startswith(ids) and outdoor.search(r["node"])]
    payloads = selected_payloads(PLACE, {r["key"] for r in selected})
    _, map_scenery, _ = load_map(Grid(manifest["bounds_wsen"]), Path(".cache/osm"))
    output = {}
    for tile, boundary in tiles.items():
        chunks = [(r["node"], unpack(r, payloads[r["key"]], origin, meta["metersPerStud"]))
                  for r in selected if r["node"].startswith(tile)]
        starts, stations, rows = [], [], []
        for f in map_scenery.features:
            if f.kind != "steps" or not f.centerline.intersects(boundary):
                continue
            points = [p.coords[0] for d in np.linspace(0, 1, max(4, int(np.ceil(f.centerline.length / .25))),
                                                       endpoint=False) + .001
                      if boundary.covers(p := f.centerline.interpolate(d, normalized=True))]
            if points:
                starts.append(len(stations))
                stations.extend(points)
                rows.append({"way": f.id, "mapped_material": f.material, "probes": len(points)})
        q = np.array(stations)
        paving = np.full(len(q), np.nan)
        ground = np.full(len(q), np.nan)
        for node, mesh in chunks:
            target = ground if node.endswith("_ground") else paving
            target[:] = np.fmax(target, mesh_heights(mesh, q))
        for row, start in zip(rows, starts, strict=True):
            stop = start + row["probes"]
            p, g = paving[start:stop], ground[start:stop]
            paired = np.isfinite(p) & np.isfinite(g)
            row["pavement_hits"] = int(np.isfinite(p).sum())
            row["paired_hits"] = int(paired.sum())
            row["under_ground_by_over_25mm"] = int(np.count_nonzero(paired & (g > p + .025)))
        output[tile] = rows
    (OUT / "stair-screen.json").write_text(json.dumps({"method": "A ray may hit any overlapping outdoor pavement. Counts flag candidates and do not identify individual treads or prove traversability.", "tiles": output}, indent=2) + "\n")


if __name__ == "__main__":
    main()
