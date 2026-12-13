"""Export and check a May 2022 aerial texture for the exact P516 pitch top."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window
from shapely import intersects_xy, union_all
from shapely.geometry import MultiPoint, Polygon
import trimesh

from worldblox.grid import Grid
from benchmark_native import geometry_columns, virtual_blobs

OUT = Path(__file__).resolve().parent
BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/berkeley-native-p516")
NAIP = Path(".cache/worldblox/survey/raw/naip-2022/24e46ae809798600/rgba-nir.tif")
STEM = "r03_c10_r1734979.0_special-stadium-"
TILES = ("r03_c09", "r03_c10")
NODES = {STEM + kind for kind in ("pitch", "yardlines")}
NODES.add("r03_c10_w311941949_0_0_0_building")
NODES.update(tile + "_ground" for tile in TILES)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def selected_blobs(path, keys):
    """Parse the place stream and discard each unselected mesh before decoding."""
    stack = []
    found = {}
    for event, item in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            stack.append(item)
            continue
        if item.tag == "Item" and item.get("class") == "Folder":
            name = item.findtext('Properties/string[@name="Name"]', "")
            if name in keys:
                folder = ET.Element("Item")
                folder.append(item)
                found.update(virtual_blobs(folder))
                if found.keys() == keys:
                    return found
            if name.startswith(("mesh_", "image_")):
                stack[-2].remove(item)
        stack.pop()
    raise ValueError(f"Missing selected geometry payloads: {sorted(keys - found.keys())}")


def generate():
    native = next(BASE.glob("Roblox Studio/**/*.rbxlx"))
    meta_path = native.with_name("conversion.json")
    meta = read(meta_path)
    manifest = read(BASE / "Rebuilt/geometry/manifest.json")
    entries = {e["node"]: e for e in meta["meshes"] if e["node"] in NODES}
    blobs = selected_blobs(native, {e["key"] for e in entries.values()})
    scale = meta["metersPerStud"]
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    pitch = entries[STEM + "pitch"]
    positions, _, _, colors = geometry_columns(pitch, blobs[pitch["key"]])
    absolute = (positions.astype(float) + pitch["center"]) * scale + origin
    top = absolute[np.all(absolute[:, :, 1] > absolute[:, :, 1].max() - .001, axis=1)]
    assert len(top) == 2
    footprint = MultiPoint(top.reshape(-1, 3)[:, [0, 2]]).convex_hull
    assert abs(sum(Polygon(t[:, [0, 2]]).area for t in top) - footprint.area) < .001
    grid = Grid(manifest["bounds_wsen"])
    assert digest(NAIP) == "fcb830e8cda45b8d6d760349252e815e47417919a54175cd438cb68c44db633f"
    with rasterio.open(NAIP) as raster:
        assert raster.crs.to_epsg() == 4326
        lon, lat = grid.lonlat(top[:, :, 0], top[:, :, 2])
        col, row = (~raster.transform) * (lon, lat)
        left, upper = int(np.floor(col.min())) - 2, int(np.floor(row.min())) - 2
        width = int(np.ceil(col.max())) - left + 2
        height = int(np.ceil(row.max())) - upper + 2
        window = Window(left, upper, width, height)
        crop = raster.read((1, 2, 3), window=window).transpose(1, 2, 0)
        vtx_uv = np.stack(((col-left)/width, 1-(row-upper)/height), axis=-1).reshape(-1, 2)
        texture = Image.fromarray(crop)
        texture.save(OUT / "memorial-field-naip-2022.png")
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=texture, roughnessFactor=1.0)
        visual = trimesh.visual.TextureVisuals(uv=vtx_uv, material=material)
        mesh = trimesh.Trimesh((top-origin).reshape(-1, 3), [[0, 1, 2], [3, 4, 5]],
                               visual=visual, process=False)
        artifact = OUT / "memorial-field-top.glb"
        trimesh.Scene({"w109191425_naip_2022": mesh}).export(artifact)
        reopened = trimesh.load_scene(artifact).to_mesh()
        delta = np.max(np.abs(reopened.vertices + origin - top.reshape(-1, 3)))
        uv_delta = np.max(np.abs(reopened.visual.uv - vtx_uv))
        assert delta < .0001 and uv_delta < .000001
        rr, cc = np.indices(crop.shape[:2])
        lon, lat = raster.transform * (cc + left + .5, rr + upper + .5)
        east, south = grid.project(lon, lat)
        covered = intersects_xy(footprint, east, south)
        samples = np.moveaxis(raster.read((1, 2, 3), window=window), 0, 2)
        got = np.asarray(reopened.visual.material.baseColorTexture.convert("RGB"))
        matched = np.all(got == samples, axis=2) & covered
        assert matched.sum() == covered.sum() and covered.sum() > 10000

    inventory = Counter()
    named_nodes = {}
    for entry in meta["meshes"]:
        name = entry["node"]
        region = (np.asarray(entry["center"])*scale+origin)[[0, 2]]
        tile = next((t.key for t in grid.tiles() if t.key in TILES
                     and t.bounds[0] <= region[0] < t.bounds[2]
                     and t.bounds[1] <= region[1] < t.bounds[3]), None)
        declared = next((t for t in TILES if name.startswith(t + "_")), None)
        if declared or tile:
            family = name.removeprefix((declared or tile) + "_").split("_", 1)[0]
            if family.startswith(("w", "r")) and family[1:2].isdigit():
                family = "mapped_feature"
            named_nodes[name] = named_nodes.get(name, 0) + 1
            inventory[f"{declared or tile}:{family}"] += 1
    for node in (STEM + "pitch", STEM + "yardlines", "r03_c10_w311941949_0_0_0_building"):
        assert node in named_nodes
    yardlines = entries[STEM + "yardlines"]
    mark_pos, _, _, mark_colors = geometry_columns(yardlines, blobs[yardlines["key"]])
    mark_abs = (mark_pos.astype(float) + yardlines["center"]) * scale + origin
    mark_tops = mark_abs[np.all(mark_abs[:, :, 1] > mark_abs[:, :, 1].max() - .001, axis=1)]
    mark_footprints = union_all([Polygon(t[:, [0, 2]]) for t in mark_tops])
    painted = intersects_xy(mark_footprints, east, south)
    base_rgb = np.where(painted[..., None], mark_colors[0, 0, :3], colors[0, 0, :3])
    linear = base_rgb.astype(float) / 255
    base_srgb = np.rint(255 * np.where(linear < .0031308, 12.92 * linear,
                                       1.055 * linear ** (1 / 2.4) - .055)).astype("u1")
    baseline_matches = covered & np.all(base_srgb == samples, axis=2)
    ground_arrays = [np.load(BASE / f"Rebuilt/geometry/terrain/{tile}.npy") for tile in TILES]
    west, east_ground = ground_arrays
    assert west.shape[0] == east_ground.shape[0]
    assert np.all(reopened.face_normals[:, 1] > .999)
    grade = dict(id="w109191425", parent="r1734979.0", source_date="2022-05-18",
                 source_sha256=digest(NAIP), native_conversion_sha256=digest(meta_path),
                 native_sample_sha256={node: hashlib.sha256(blobs[entry["key"]]).hexdigest()
                                       for node, entry in entries.items()},
                 glb_sha256=digest(artifact),
                 texture_window_col_row_width_height=[left, upper, width, height],
                 regional_origin_east_up_south_m=origin.tolist(), glb_units="meters",
                 meters_per_stud=scale, native_top_absolute_vertices_m=top.tolist(),
                 pitch_top_elevation_m=float(top[0, 0, 1]), area_m2=footprint.area,
                 pitch_rgba_linear=np.unique(colors.reshape(-1, 4), axis=0).tolist(),
                 verified_top_faces=len(reopened.faces), max_position_delta_m=float(delta),
                 max_uv_delta=float(uv_delta), naip_matching_rgb_texels=int(matched.sum()),
                 naip_covered_texels=int(covered.sum()),
                 baseline_matching_rgb_texels=int(baseline_matches.sum()),
                 baseline_painted_texels=int((covered & painted).sum()),
                 baseline_unique_covered_rgb=int(len(np.unique(base_srgb[covered], axis=0))),
                 terrain_seam_posts=west.shape[0],
                 maximum_terrain_grid_seam_delta_m=float(np.max(np.abs(west[:, -1] - east_ground[:, 0]))),
                 unique_covered_rgb=int(len(np.unique(got[covered], axis=0))),
                 tile_scene_chunk_inventory=dict(sorted(inventory.items())),
                 nearby_native_nodes=named_nodes)
    (OUT / "field-grade.json").write_text(json.dumps(grade, indent=2) + "\n")
    print(json.dumps({k: v for k, v in grade.items() if k != "nearby_native_nodes"}, indent=2))


if __name__ == "__main__":
    generate()
