"""Replay on a local campus copy and verify the serialized native payload."""
import shutil
from benchmark_native import load_place
from native_anthony_entrance import *

out = Path(__file__).parent
base = out.parents[1] / "ground-photo-campus-v11-verified"
geometry_manifest = json.loads((base / "Rebuilt/geometry/manifest.json").read_text())
original, = (base / "Roblox Studio/Campus").glob("*.rbxlx")
verification = out / "verified-final"
verification.mkdir(exist_ok=True)
candidate = verification / original.name
shutil.copyfile(original, candidate)
shutil.copyfile(original.with_name("conversion.json"), candidate.with_name("conversion.json"))
receipt = replay_anthony_entrance(candidate, geometry_manifest)
left, old_recipe, old_meshes, old_images, old_runtime = load_place(original)
right, recipe, meshes, images, runtime = load_place(candidate)
sidecar = json.loads(candidate.with_name("conversion.json").read_text())
assert sidecar == {"place": candidate.name, **right}
assert right["meshes"][:len(left["meshes"])] == left["meshes"]
assert all(meshes[key] == blob for key, blob in old_meshes.items())
assert old_images == images and old_runtime == runtime
assert recipe["modules"] == [row for row in old_recipe["modules"] if row["id"] != CORNICE]
assert right["triangles"] - left["triangles"] == 48
assert (right["bounds"], right["metersPerStud"]) == (left["bounds"], left["metersPerStud"])
spec = json.loads((out / "anthony-input.json").read_text())
site = np.asarray(spec["wall_anchor_east_south_m"])
along = np.asarray(spec["placements"][DOOR]["along"])
outward = along[::-1] * [1, -1]
new_positions = {}
for info in right["meshes"][len(left["meshes"]):]:
    assert info["node"] in receipt["added_meshes"] and not info["walkable"] and not info["collisionProxy"]
    positions, normals, *_ = geometry_columns(info, meshes[info["key"]])
    assert np.isfinite(positions).all() and np.isfinite(normals).all()
    assert (np.linalg.norm(np.cross(positions[:,1]-positions[:,0], positions[:,2]-positions[:,0]), axis=1) > 0).all()
    absolute = (positions + info["center"]) * SCALE + ORIGIN
    new_positions[info["node"].split("-historic-entry-")[1]] = absolute.reshape(-1,3)
roof = new_positions["low-roof"]
depth = (roof[:, [0,2]] - site) @ outward
assert np.isclose(depth.min(), -.20) and np.isclose(depth.max(), PROJECTION)
assert np.isclose(roof[depth > 1, 1].max(), FRONT_HEIGHT)
posts = new_positions["square-posts"]
tile, = [row for row in geometry_manifest["tiles"] if row["id"] == TILE]
terrain = np.load(base / f"Rebuilt/geometry/terrain/{TILE}.npy")
west, north, east, south = tile["bounds_east_south_m"]
overlap = []
for sign, grade in zip((-1, 1), spec["post_ground_m"], strict=True):
    post = posts[((posts[:,[0,2]]-site) @ along)*sign > 0]
    assert np.isclose(post[:,1].min(), grade-POST_EMBED)
    for px, py, pz in np.unique(post[post[:, 1] < grade], axis=0):
        u, v = (np.array([px, pz]) - [west, north]) / [east-west, south-north] * 32
        col, row = int(u), int(v)
        u, v = u-col, v-row
        a, b = terrain[row, col:col+2]
        c, d = terrain[row+1, col:col+2]
        grade_at_corner = (1-u-v)*a + u*b + v*c if u+v <= 1 else (1-v)*b + (1-u)*c + (u+v-1)*d
        overlap.append(float(grade_at_corner - py))
    assert post[:,1].max() > new_positions["timber-edge"][:,1].min()
assert len(overlap) == 8 and min(overlap) > 0
receipt.update(
    status="verified native payload",
    source_photo={"url": SOURCE_PHOTO, "cache": "photo-reference/3c90760d844abe9e.jpg"},
    surveys=[".cache/return-roofs-campus/w24025030-primary.npy",
             ".cache/return-roofs-campus/w24025030-reference.npy",
             "Rebuilt/geometry/terrain/r03_c05.npy"],
    measurements_m={"span": WIDTH, "projection": PROJECTION, "outer_roof_top_elevation": FRONT_HEIGHT,
                    "wall_anchor_east_south": site.tolist(), "post_ground_elevations": spec["post_ground_m"],
                    "square_post_width": 0.23, "roof_fall_per_meter": SLOPE},
    verification={"original_mesh_blobs_unchanged": len(old_meshes), "net_triangles": 48, "minimum_post_corner_ground_overlap_m": min(overlap),
                  "local_place": str(candidate.relative_to(out)),
                  "checks": "Saved native mesh corners, rear wall overlap, sampled post ground contact, scale, all original mesh blobs and runtime, exact single stock band suppression."},
    limitations="Photo-guided porch width, projection, slope and timber profile are estimates. Front height uses adjacent cached roof returns; post ground comes from the compiled terrain grid. Existing door and collision retained. Studio rendering was not run."
)
(out / "anthony-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
