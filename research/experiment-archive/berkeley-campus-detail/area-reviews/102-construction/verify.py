"""Replay in a worker-local copy and compare packed geometry and runtime."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from benchmark_native import geometry_columns, load_place
from replay import EDGE, FEATURE, HEIGHT, HOST, NODE, ORIGIN, PHOTO, SCALE, SILL, STATION, WIDTH
from replay import _project, replay_mulford_entrance

build = Path("build/berkeley-campus-detail")
source = build / "ground-photo-campus-v11-verified"
original, = source.rglob("*.rbxlx")
worker = Path(__file__).parent
local = worker / "verified"
local.mkdir(exist_ok=True)
candidate = local / original.name
if "--existing" in sys.argv:
    with candidate.open("rb") as stream:
        place_sha = hashlib.file_digest(stream, "sha256").hexdigest()
else:
    for item in (original, original.with_name("conversion.json")):
        shutil.copyfile(item, local / item.name)
    manifest = json.loads((source / "Rebuilt/geometry/manifest.json").read_text())
    place_sha = replay_mulford_entrance(candidate, manifest)
before, recipe, blobs, images, runtime = load_place(original)
after, new_recipe, new_blobs, new_images, new_runtime = load_place(candidate)
assert (recipe, images, runtime) == (new_recipe, new_images, new_runtime)
assert before["bounds"] == after["bounds"] and before["metersPerStud"] == after["metersPerStud"]
assert json.loads(candidate.with_name("conversion.json").read_text()) == {"place": candidate.name, **after}
assert len(after["meshes"]) == len(before["meshes"]) + 1
for old, new in zip(before["meshes"], after["meshes"][:-1], strict=True):
    if old["node"] != HOST:
        assert old == new and blobs[old["key"]] == new_blobs[new["key"]]
        continue
    columns = geometry_columns(old, blobs[old["key"]])
    points = _project((columns[0] + old["center"]) * SCALE + ORIGIN)
    other_door = (points[..., 0] < 2).all(axis=1)
    assert other_door.sum() == 48
    for original_column, new_column in zip(columns, geometry_columns(new, new_blobs[new["key"]]), strict=True):
        np.testing.assert_array_equal(original_column[other_door], new_column)
addition = after["meshes"][-1]
assert addition["node"] == NODE and not addition["walkable"] and addition["faces"] == 264
xyz, *attributes = geometry_columns(addition, new_blobs[addition["key"]])
points = _project((xyz + addition["center"]) * SCALE + ORIGIN)
np.testing.assert_allclose(points.min(axis=(0, 1)), [STATION - WIDTH / 2, SILL - .125, -.025], atol=1e-6)
np.testing.assert_allclose(points.max(axis=(0, 1)), [STATION + WIDTH / 2, SILL + HEIGHT, .28], atol=1e-6)
assert all(np.isfinite(column).all() for column in [xyz, *attributes])
receipt = {
    "feature": FEATURE, "survey_edge": EDGE, "native_addition": NODE, "procedural_parent": HOST,
    "scope": "North accessible double-door assembly",
    "removed_stock_faces": 48, "added_faces": addition["faces"],
    "meters_per_stud": SCALE,
    "measurements_m": {"station": STATION, "width": WIDTH, "height": HEIGHT,
                       "sill_NAVD88": SILL, "maximum_outward_projection": .28},
    "photo": {"file": PHOTO, "url": "https://odac.berkeley.edu/wayfinding/campus-buildings/mulford-hall",
              "sha256": "f3c773262b80ba97fbc221d8b5cb8d640e48dda47c371c3c6bc02a0b2f8db3ee"},
    "survey": {"primary": "build/wall-observability/primary_lidar.npz",
               "edge_station_start_east_south_m": [183.31717034673503, 289.57238001246134],
               "approach_median_NAVD88_m": [73.955, 73.960, 73.940, 73.940],
               "approach_offsets_outward_m": [[.1,.3],[.3,.6],[.6,1],[1,1.5]]},
    "fit_notes": "Station uses the stock mapped door. Photo ratios inform estimated width, frame and transom. The mouth is a shallow exterior assembly on the host wall. The older east entrance and canopy remain outside this patch.",
    "verification": "Local packed copy successfully replayed and decoded. Added bounds, preserved stock door faces, all unrelated mesh blobs, images, facade placements and runtime verified. Roblox Studio was not run.",
    "place_sha256": place_sha,
}
(worker / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
