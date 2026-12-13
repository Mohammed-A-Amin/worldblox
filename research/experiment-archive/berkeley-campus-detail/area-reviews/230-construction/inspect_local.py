import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import box

from probe import OUT, PLACE, V21, Grid, load_map, read, surfaces

manifest = read(V21 / "Rebuilt/geometry/manifest.json")
origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
_, scenery, _ = load_map(grid, Path(".cache/osm"), building_passages=True)
for f in scenery.features:
    if f.geometry.intersects(box(1071,521,1101,554)) and f.kind in {"bridge","steps","road","area","building"}:
        print(f.id, f.kind, f.tags.get("name"), f.tags.get("highway"), np.round(f.geometry.bounds,2),
              getattr(f, "centerline", None))
print("Photos", np.round(grid.project(-122.25445278,37.87130556),2), np.round(grid.project(-122.25431111,37.87135278),2))
scope = sys.argv[1]
east, south, output = {
    "west": (np.arange(1074.5, 1084.6, .5), np.arange(525.5, 527.6, .5), "paired-stations.json"),
    "east": (np.arange(1086.5, 1096.6, .5), np.arange(543.5, 550.6, .5), "paired-eastern-stations.json"),
}[scope]
samples = np.array([(x, y) for x in east for y in south])
levels = surfaces(PLACE, samples, origin, grid)
clouds = [np.load(p)["points"] for p in sorted(OUT.glob("*.npz"))]
records = []
for i, point in enumerate(samples):
    packed = {node: round(h[i],3) for (node,_,_),h in levels.items() if np.isfinite(h[i])}
    if "r03_c07_concrete_3" not in packed:
        continue
    a = []
    for cloud in clouds:
        p = cloud[(abs(cloud[:,:2]-point)<=.25).all(axis=1)&(cloud[:,3]==2),2]
        a.append([len(p), *np.round(np.quantile(p,[0,.5,1]),3).tolist()] if len(p) else [0])
    records.append([point.tolist(),packed,a])
(OUT / output).write_text(json.dumps(records, indent=2)+"\n")
