"""Grade photo-free streetscape candidates against the frozen city scenes."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from refinement_review import crop_review
from streetscape import tagged_sidewalks
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def scene_metrics(scene):
    nodes = tuple(scene.graph.nodes_geometry)
    windows = Counter()
    wall_rows = defaultdict(list)
    for node in nodes:
        if not node.startswith("facade-") or "w24024509" in node:
            continue
        matrix, key = scene.graph[node]
        if any(word in key.lower() for word in ("entry", "storefront")):
            continue
        wall, bay, row = node.rsplit("-", 2)
        windows[key] += 1
        wall_rows[wall, row].append((int(bay), matrix[:3, 3]))
    irregular = 0
    eligible = 0
    for bays in wall_rows.values():
        if len(bays) < 5:
            continue
        spans = np.linalg.norm(np.diff([p for _, p in sorted(bays)], axis=0), axis=1)
        eligible += 1
        irregular += int(np.std(spans) / np.mean(spans) >= .12)
    return dict(instanced_triangles=sum(len(scene.geometry[scene.graph[n][1]].faces) for n in nodes),
                fitted_storefront_triangles=sum(len(scene.geometry[scene.graph[n][1]].faces)
                                               for n in nodes if n.startswith("fitted-shop-")),
                facade_window_count=sum(windows.values()), window_kits=len(windows),
                most_common_window_kits=windows.most_common(4), window_rows_with_5_or_more=eligible,
                irregular_window_rows=irregular)


def by_suffix(scene, suffix):
    return {n: scene.geometry[scene.graph[n][1]].copy().apply_transform(scene.graph[n][0])
            for n in scene.graph.nodes_geometry if n.endswith(suffix) and "w24024509" not in n}


def roof_metrics(before, after):
    before_roofs, after_roofs = [by_suffix(s, "_building-roof-finish") for s in (before, after)]
    paired = sorted(before_roofs.keys() & after_roofs.keys())
    changed = 0
    peaks = []
    for node in paired:
        old, new = before_roofs[node], after_roofs[node]
        if not (np.array_equal(old.vertices, new.vertices) and np.array_equal(old.faces, new.faces)):
            changed += 1
        peaks.append(abs(float(old.bounds[1,1] - new.bounds[1,1])))
    before_shells, after_shells = [by_suffix(s, "_building") for s in (before, after)]
    shared = before_shells.keys() & after_shells.keys()
    base = [abs(float(before_shells[n].bounds[0,1] - after_shells[n].bounds[0,1])) for n in shared]
    return dict(paired_roof_meshes=len(paired), changed_meshes=changed,
                missing_candidate_roof_meshes=len(before_roofs.keys()-after_roofs.keys()),
                new_candidate_roof_meshes=len(after_roofs.keys()-before_roofs.keys()),
                max_roof_peak_delta_m=max(peaks,default=0), paired_building_bases=len(base),
                max_building_base_delta_m=max(base,default=0))


def terrain_seams(scene, grid, origin):
    terrain = by_suffix(scene, "_ground")
    gaps = []
    for tile in grid.tiles():
        west,north,east,south = tile.bounds
        neighbors = ((tile.col, 0, f"r{tile.row:02d}_c{tile.col-1:02d}",west,north,south),
                     (tile.row, 1, f"r{tile.row-1:02d}_c{tile.col:02d}",north,west,east))
        for shared, axis, other, edge, start, end in neighbors:
            if not shared:
                continue
            xy = np.zeros((19, 2))
            xy[:,axis] = edge
            xy[:,1-axis] = np.linspace(start+.01,end-.01,len(xy))
            xy -= origin[[0,2]]
            estimate = []
            for key, sign in ((tile.key,1),(other,-1)):
                samples = np.broadcast_to(xy,(2,*xy.shape)).copy()
                samples[:,:,axis] += sign*np.array([.003,.009])[:,None]
                height = mesh_heights(terrain[key+"_ground"], samples.reshape(-1,2)).reshape(2,-1)
                if not np.isfinite(height).all():
                    raise ValueError(f"Missing terrain at {key}")
                estimate.append(1.5*height[0]-.5*height[1])
            gaps.append(abs(estimate[0]-estimate[1]))
    return dict(edges=len(gaps), stations=sum(map(len,gaps)),
                maximum_gap_m=max((float(g.max()) for g in gaps),default=0.0))


def sidewalk_check(scenes, grid, origin, cache):
    buildings, scenery, _ = load_map(grid, cache/"osm", building_passages=True)
    changed, stats = tagged_sidewalks(scenery, buildings)
    probes = defaultdict(list)
    for feature in changed.features[len(scenery.features):]:
        for part in shapely.get_parts(feature.geometry):
            point = part.representative_point()
            col = min(grid.cols-1,int(point.x//grid.tile_size))
            row = min(grid.rows-1,int(point.y//grid.tile_size))
            probes[f"r{row:02d}_c{col:02d}"].append((point.x-origin[0],point.y-origin[2]))
    hits = []
    for scene in scenes:
        covered = 0
        for tile, xy in probes.items():
            meshes = []
            for node in scene.graph.nodes_geometry:
                if node.startswith(tile+"_concrete_"):
                    transform, key = scene.graph[node]
                    meshes.append(scene.geometry[key].copy().apply_transform(transform))
            if meshes:
                covered += int(np.isfinite(mesh_heights(trimesh.util.concatenate(meshes),np.asarray(xy))).sum())
        hits.append(covered)
    return dict(**stats, polygon_probes=sum(map(len,probes.values())),
                baseline_concrete_hits=hits[0], candidate_concrete_hits=hits[1])


def check(frozen, candidate, out, cache, crops):
    for path, expected in frozen["snapshots"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Frozen input changed: {path}")
    baseline = Path(frozen["baseline"])
    roots = (baseline,candidate)
    sources = [read(p/"Rebuilt/geometry/sources.json") for p in roots]
    normalized = {k:v for k,v in sources[1]["survey"].items() if k!="streetscape_finish"}
    if sources[0]["map"] != sources[1]["map"] or sources[0]["survey"] != normalized:
        raise ValueError("Candidate changed the input snapshots")
    old,new = [read(p/"Generation evidence.json") for p in roots]
    manifests = [read(p/"Rebuilt/geometry/manifest.json") for p in roots]
    if any(manifests[0][k] != manifests[1][k] for k in ("bounds_wsen","assembled_origin_east_up_south_m")):
        raise ValueError("Candidate changed the coordinate frame")
    grid = Grid(manifests[0]["bounds_wsen"])
    origin = np.asarray(manifests[0]["assembled_origin_east_up_south_m"])
    paths = [p/"Rebuilt"/frozen["scene"] for p in roots]
    models = [trimesh.load_scene(p,process=False) for p in paths]
    metrics = dict(roof=roof_metrics(*models),sidewalk=sidewalk_check(models,grid,origin,cache),
                   candidate_streetscape=new["streetscape"], matched_camera_count=len(frozen["cameras"]))
    for name, report, model in zip(("baseline","candidate"),(old,new),models,strict=True):
        metrics[name]=dict(paving=report["paving"],roof_shapes=report["coordinated_roof_shapes"],
                           facade_modules=report["facade_modules"],unsupported=report["unsupported_facade_modules"],
                           paved_unmatched_seam_area_m2=report["tile_checks"]["paved_surface_unmatched_seam_area_m2"],
                           mesh_topology_defects=report["tile_checks"]["meshes_with_topology_defects"],
                           reloaded_terrain=terrain_seams(model,grid,origin),**scene_metrics(model))
    metrics["gates"] = dict(
        zero_unsupported_facades=new["unsupported_facade_modules"]==0,
        base_positions_preserved=metrics["roof"]["max_building_base_delta_m"]<=.001,
        no_new_buried_paving=new["paving"]["buried"]<=old["paving"]["buried"],
        mapped_route_hits_preserved=new["paving"]["paired"]>=old["paving"]["paired"],
        tagged_sidewalks_hit=metrics["sidewalk"]["candidate_concrete_hits"]==metrics["sidewalk"]["polygon_probes"],
        terrain_seams_within_5mm=metrics["candidate"]["reloaded_terrain"]["maximum_gap_m"]<=.005,
        zero_tile_topology_defects=not new["tile_checks"]["meshes_with_topology_defects"],
    )
    if "primary_lidar" in sources[0]["survey"]:
        metrics["gates"]["surveyed_roof_look_preserved"] = (metrics["roof"]["changed_meshes"] == 0
            and metrics["roof"]["missing_candidate_roof_meshes"] == 0)
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"Metrics.json",metrics)
    if crops:
        write_json(out/"Refinement cameras.json",frozen["cameras"])
        for name, path in zip(("Baseline","Candidate"),paths,strict=True):
            crop_review(out,path,name)
    print(json.dumps(metrics,indent=2),flush=True)
    if not all(metrics["gates"].values()):
        raise ValueError(f"{candidate} failed the streetscape gates")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen",type=Path)
    parser.add_argument("city",choices=("Berkeley","Fremont"))
    parser.add_argument("candidate",type=Path)
    parser.add_argument("--cache",type=Path,default=Path(".cache"))
    parser.add_argument("--crops",action="store_true")
    args=parser.parse_args()
    check(read(args.frozen)[args.city],args.candidate,args.frozen.parent/args.city,args.cache,args.crops)
