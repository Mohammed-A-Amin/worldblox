"""Extract only the cupola and the ground immediately below it."""
from pathlib import Path
import sys
import numpy as np
from benchmark_native import geometry_columns, once
from inspect_area import OUT, package_records, read, mesh
from worldblox.experiment import mesh_heights

label = sys.argv[1] if len(sys.argv) > 1 else "p516"
folders = {"p516": "build/berkeley-native-p516", "complete": "build/berkeley-campus-detail/complete"}
folder = Path(folders[label])
manifest = read(folder / "Rebuilt/geometry/manifest.json")
origin = manifest["assembled_origin_east_up_south_m"]
place = once(folder)
native = next(package_records(place))
selected = {
    row["key"]: row for row in native["meshes"]
    if any(fid in row["node"] for fid in ("w1248812994", "w24025036")) or row["node"] == "r02_c06_ground"
}
cupola, ground, host = [], [], []
for key, blob in package_records(place, selected):
    entry = selected[key]
    points = (geometry_columns(entry, blob)[0].astype(float) + entry["center"]) * native["metersPerStud"] + origin
    (ground if entry["node"].endswith("_ground") else host if "w24025036" in entry["node"] else cupola).append(points)
shell = mesh(cupola)
center = shell.bounds.mean(axis=0)[[0, 2]]
terrain = mesh_heights(mesh(ground), center[None])[0]
host_top = mesh_heights(mesh(host), center[None])[0]
print(shell.bounds, center, terrain, host_top, shell.is_watertight, len(shell.faces))
np.savez(OUT / f"cupola-{label}.npz", vertices=shell.vertices, faces=shell.faces, ground=terrain, host_top=host_top)
