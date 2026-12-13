"""Build and grade a ground-photo-based Campanile Esplanade foliage variant."""

import base64
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from audit_native_walls import geometry_columns, once, read_manifest, streamed_values
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import _prop, load_map
from worldblox.studio_preview import pack_compiled_region
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers


ROOT = Path(__file__).resolve().parent
BUILD = Path("build/berkeley-campus-detail/refined")
ZONE = shapely.box(773, 298, 817, 357)
TILE = "r02_c05"
HEADROOM = 2.50
PHOTO_SOURCES = {
    "esplanade.jpg": "https://visit.berkeley.edu/campus-attractions/campanile-sather-tower/history-campanile/pictures",
    "mcconnell-esplanade.jpg": "https://newsarchive.berkeley.edu/news/media/releases/2004/01/26_trees.shtml",
}


def decode(place, origin, selector):
    [(_, data)] = streamed_values(place, {"manifest"})
    meta = json.loads(data)
    parts = {row["key"]: row for row in meta["meshes"] if selector(row)}
    chunks = {key: [] for key in parts}
    for (_, key, index), value in streamed_values(place, {"Geometry"}, keys=parts):
        chunks[key].append((index, value))
    meshes = {}
    for key, row in parts.items():
        payload = base64.b64decode("".join(value for _, value in sorted(chunks[key])), validate=True)
        positions = geometry_columns(row, payload)[0].reshape(-1, 3)
        vertices = (positions + row["center"]) * meta["metersPerStud"] + origin
        mesh = trimesh.Trimesh(vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3), process=False)
        meshes.setdefault(row["node"], []).append(mesh)
    return {node: trimesh.util.concatenate(parts) for node, parts in meshes.items()}


def tube(start, end, lower_radius, upper_radius, *, color, sides=6):
    axis = end - start
    length = np.linalg.norm(axis)
    mesh = trimesh.creation.cylinder(radius=lower_radius, height=length, sections=sides)
    top = mesh.vertices[:, 2] > 0
    mesh.vertices[top, :2] *= upper_radius / lower_radius
    mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], axis / length))
    mesh.apply_translation((start + end) * .5)
    mesh.visual.vertex_colors = color
    return mesh


def pollarded(original_crown, original_trunk, point, route_floor, seed):
    rng = np.random.default_rng(seed)
    crown_low, crown_high = original_crown.bounds.copy()
    h = crown_high[1] - original_trunk.bounds[0, 1]
    floor = original_trunk.bounds[0, 1]
    center = np.array([point[0], floor, point[1]])
    clearance = crown_low[1] if not len(route_floor) else max(crown_low[1], route_floor.max() + HEADROOM + .08)
    if clearance > crown_high[1] - .28*h:
        return original_crown, None
    # Bulging cut heads and upright regrowth sit on a small number of open forks.
    angles = np.arange(6) * np.pi/3 + rng.uniform(-.21,.21,6) + rng.uniform(0, np.pi)
    nominal = np.c_[np.cos(angles)*rng.uniform(.48,.75,6), rng.uniform(.40,.63,6),
                     np.sin(angles)*rng.uniform(.48,.75,6)]
    crowns = []
    for i, tip in enumerate(nominal):
        for j in range(3):
            tuft = trimesh.creation.icosphere(subdivisions=1)
            spike = rng.uniform(.78, 1.26, len(tuft.vertices))
            tuft.vertices *= spike[:, None]
            tuft.apply_transform(trimesh.transformations.rotation_matrix(rng.uniform(0,2*np.pi), [0,1,0]))
            tuft.apply_scale(rng.uniform([.14,.18,.14],[.31,.31,.31]))
            tuft.apply_translation(tip + [rng.uniform(-.18,.18), .12+j*.17, rng.uniform(-.18,.18)])
            red, green, blue = rng.integers(46, 78), rng.integers(86, 136), rng.integers(37, 63)
            base = np.array([red, green, blue]) + (i % 3) * 5
            mottling = rng.uniform(.82,1.15,len(tuft.vertices))[:,None]
            tuft.visual.vertex_colors = np.c_[base*mottling, np.full(len(tuft.vertices),255)].astype(np.uint8)
            crowns.append(tuft)
    foliage = trimesh.util.concatenate(crowns)
    unit_min, unit_max = foliage.bounds
    low = np.array([crown_low[0], clearance, crown_low[2]])
    scales = (crown_high - low) / (unit_max - unit_min)
    foliage.vertices = (foliage.vertices - unit_min) * scales + low
    tips = (nominal - unit_min)*scales + low

    bark = []
    for i, tip in enumerate(tips):
        main = center + [0, max(clearance + .16, floor+h*.38)-floor, 0]
        tip[1] = max(tip[1], main[1] + h*.10)
        delta = tip - main
        elbow = main + delta * [.65,.29,.65] + [np.sin(angles[i])*.08, .06, np.cos(angles[i])*.08]
        elbow[1] = max(elbow[1], clearance+.12)
        radius = float(np.clip(h*.017,.07,.14))
        flavor = [int(rng.integers(91,115)), int(rng.integers(83,104)), int(rng.integers(67,86)), 255]
        bark.extend((tube(main, elbow, radius, .74*radius, color=flavor),
                     tube(elbow, tip, .78*radius, .50*radius, color=flavor)))
        knot = trimesh.creation.icosphere(subdivisions=1, radius=radius*1.15)
        knot.apply_translation(tip)
        knot.visual.vertex_colors = flavor
        bark.append(knot)
        for _ in range(2):
            reach = rng.uniform([-.19,.14,-.19],[.19,.39,.19])
            endpoint = np.minimum(np.maximum(tip+reach, low+.04), crown_high-.04)
            if np.linalg.norm(endpoint-tip) > .04:
                bark.append(tube(tip, endpoint, radius*.30, radius*.11,color=flavor,sides=5))
    wood = trimesh.util.concatenate(bark)
    wood.vertices = np.minimum(np.maximum(wood.vertices, [crown_low[0], floor, crown_low[2]]), crown_high)
    return foliage, wood


def underside(mesh, xy):
    flipped = mesh.copy()
    flipped.vertices[:, 1] *= -1
    flipped.invert()
    return -mesh_heights(flipped, xy)


def tall_support(survey, definition):
    bounds = definition["bounds"]
    xy = raster_centers((bounds[0][0],bounds[0][2],bounds[1][0],bounds[1][2]), .5, (.25,.25))
    above = survey.surface(*xy.T) - survey.ground(*xy.T)
    older = survey.reference_surface(*xy.T) - survey.reference_ground(*xy.T)
    height = definition["height_m"]
    primary = np.isfinite(above) & (above >= .62*height)
    held = np.isfinite(older) & (older >= .62*height)
    return int(len(xy)), int(primary.sum()), int(held.sum())


def run():
    manifest, baseline = read_manifest(BUILD), once(BUILD)
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    _, scenery, source = load_map(grid, Path(".cache/osm"), building_passages=True)
    packed_source = json.loads((BUILD/"Rebuilt/geometry/sources.json").read_text())
    if source["responses_sha256"] != packed_source["map"]["responses_sha256"]:
        raise ValueError("The prototype map differs from the native map snapshot")
    survey = prepare_survey(grid, Path(".cache/worldblox"), source="alameda", imagery=False)
    if survey.provenance["primary_lidar"]["snapshot_manifest_sha256"] != packed_source["survey"]["primary_lidar"]["snapshot_manifest_sha256"]:
        raise ValueError("Tree heights do not use the native primary LiDAR snapshot")
    tile, = (item for item in grid.tiles() if item.key == TILE)
    trees = [item for item in scenery.features if item.kind == "tree" and ZONE.covers(item.geometry)
             and item.tags.get("species:en") == "London Plane"]
    if len(trees) < 36:
        raise ValueError("The pinned map no longer identifies the Esplanade plantings")
    routes = shapely.union_all([item.geometry for item in scenery.features if item.kind == "road"
                               and item.tags.get("highway") in {"footway","path","pedestrian"}
                               and ZONE.intersects(item.geometry)]).buffer(.85).intersection(ZONE)
    route_points = raster_centers(ZONE.bounds, .28, (.14,.14))
    route_points = route_points[shapely.intersects_xy(routes, *route_points.T)]
    subset = lambda row: row["node"].startswith(TILE + "_") and (row.get("walkable") or "_foliage" in row["node"])
    meshes = decode(baseline, origin, subset)
    floors = [mesh for name, mesh in meshes.items() if name.split("_")[2] in {
        "ground", "concrete", "pavers", "asphalt", "gravel", "brick", "wood", "wood-deck"}]
    floor_mesh = trimesh.util.concatenate(floors)
    floor_heights = mesh_heights(floor_mesh, route_points)
    supported = np.isfinite(floor_heights)
    route_points, floor_heights = route_points[supported], floor_heights[supported]
    if not len(route_points):
        raise ValueError("No mapped path samples hit the packed walking surface")
    native_foliage = trimesh.util.concatenate([v for k,v in meshes.items() if k.split("_")[2] == "foliage"])
    baseline_crowns, scene = [], trimesh.Scene()
    source_scene = trimesh.Scene()
    evidence = []
    for feature in trees:
        point = feature.geometry.coords[0]
        meshes = dict(_prop(feature, tile, survey))
        trunk, crown = meshes["bark"], meshes["foliage"]
        low, high = crown.bounds
        near = ((route_points >= low[[0,2]]) & (route_points <= high[[0,2]])).all(axis=1)
        seed = int.from_bytes(sha256(feature.id.encode()).digest()[:4], "big")
        leafy, branches = pollarded(crown, trunk, point, floor_heights[near], seed)
        baseline_crowns.append(crown)
        old = {"foliage": crown.copy(), "bark": trunk.copy()}
        old["foliage"].visual.vertex_colors = [98,127,96,255]
        old["bark"].visual.vertex_colors = [103,96,75,255]
        assigned = {"foliage": leafy, "bark": old["bark"]}
        if branches is not None:
            assigned["branches"] = branches
        for role in assigned:
            name = f"{TILE}_{role}_{feature.id}"
            scene.add_geometry(assigned[role].copy().apply_translation(-origin), node_name=name)
            if role in old:
                source_scene.add_geometry(old[role].apply_translation(-origin), node_name=name)
        bounds = trimesh.util.concatenate([trunk,crown]).bounds
        item = dict(id=feature.id, center_east_south_m=list(point), bounds=bounds.tolist(),
                    height_m=float(bounds[1,1]-bounds[0,1]), changed=branches is not None)
        sampled_top = float(survey.surface(np.array([point[0]]), np.array([point[1]]))[0])
        item["measured_center_top_m"] = sampled_top if np.isfinite(sampled_top) else None
        item["native_top_matches_primary_center"] = bool(np.isclose(sampled_top, bounds[1,1], atol=.002))
        n, support, earlier = tall_support(survey, item)
        item.update(survey_sites=n, primary_tall_sites=support, earlier_tall_sites=earlier)
        evidence.append(item)
    before_path = underside(trimesh.util.concatenate(baseline_crowns), route_points) - floor_heights
    center = np.asarray([row["center_east_south_m"] for row in evidence])
    original_top = mesh_heights(native_foliage, center)
    reproduced_top = mesh_heights(trimesh.util.concatenate(baseline_crowns), center)
    if not np.allclose(original_top, reproduced_top, atol=.002):
        raise ValueError("The reconstructed starting crowns disagree with the native payload")

    place = ROOT / "Campanile Esplanade foliage trial.rbxlx"
    photo_hashes = {name: sha256((ROOT/name).read_bytes()).hexdigest() for name in PHOTO_SOURCES}
    packed = pack_compiled_region(scene, place, photo_hashes["esplanade.jpg"])
    reread = decode(place, origin, lambda row: True)
    for item in evidence:
        foliage, bark = [reread[f"{TILE}_{role}_{item['id']}"] for role in ("foliage","bark")]
        parts = [foliage, bark]
        if item["changed"]:
            parts.append(reread[f"{TILE}_branches_{item['id']}"])
        after = trimesh.util.concatenate(parts).bounds
        item["packed_bounds_max_delta_m"] = float(abs(after-item["bounds"]).max())
        foot = bark.vertices[np.isclose(bark.vertices[:,1],after[0,1],atol=1e-4)]
        measured_center = (foot[:, [0,2]].min(axis=0) + foot[:, [0,2]].max(axis=0)) * .5
        item["packed_trunk_center_delta_m"] = float(np.linalg.norm(measured_center-item["center_east_south_m"]))
        if max(item["packed_bounds_max_delta_m"], item["packed_trunk_center_delta_m"]) > 2e-5:
            raise ValueError(f"Native foliage bounds or trunk center changed for {item['id']}")
    crowns = [mesh for key, mesh in reread.items() if "_foliage_" in key or "_branches_" in key]
    after_path = underside(trimesh.util.concatenate(crowns), route_points) - floor_heights
    previous_bad = np.isfinite(before_path) & (before_path < HEADROOM)
    bad = np.isfinite(after_path) & (after_path < HEADROOM)
    if np.any(bad & ~previous_bad):
        raise ValueError("The prototype introduced a packed pedestrian-headroom violation")
    # Both proof GLBs include the same native floor geometry and metric camera frame.
    ground = floor_mesh.copy().apply_translation(-origin)
    ground.visual.vertex_colors = [144,130,110,255]
    for name, model in (("before", source_scene), ("after", scene)):
        model.add_geometry(ground, node_name="original_ground")
        model.export(ROOT/f"esplanade-{name}.glb")
    old_over, new_over = np.isfinite(before_path), np.isfinite(after_path)
    write_json(ROOT/"canopy-grade.json", dict(
        photos={name: dict(page=url, sha256=photo_hashes[name]) for name,url in PHOTO_SOURCES.items()},
        source_model=str(baseline), native_model=str(place), native_chunks=len(packed["meshes"]),
        native_triangles=sum(row["faces"] for row in packed["meshes"]),
        selected_trees=len(evidence), changed_trees=sum(row["changed"] for row in evidence),
        tops_matching_primary_tree_center=sum(row["native_top_matches_primary_center"] for row in evidence),
        route_points=len(route_points), route_headroom_threshold_m=HEADROOM,
        route_overhead_points=[int(old_over.sum()),int(new_over.sum())],
        route_min_clearance_m=[float(before_path[old_over].min()),float(after_path[new_over].min())],
        route_points_below_threshold=[int(previous_bad.sum()),int(bad.sum())],
        new_points_below_threshold=int((bad & ~previous_bad).sum()),
        source_center_height_max_delta_m=float(abs(original_top-reproduced_top).max()),
        trees=evidence,
        notes="Tree centers follow the pinned map. Primary LiDAR constrains the native height, foliage radius retains its existing prior. Ground photos are references for the group pruning form. Actual tree branch paths, current leaf state, and crown extents have not been independently reconstructed."))


if __name__ == "__main__":
    run()
