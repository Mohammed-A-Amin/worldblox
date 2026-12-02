"""Refit existing tread components in a full campus export; retain all other geometry."""
import json
import sys
import shutil
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from worldblox.grid import Grid
from worldblox.export import write_json
from worldblox.mapdata import load_map
from worldblox.verify import verify
from tread_profile import fit
from spacing import profile as fit_spacing
HERE = Path(__file__).resolve().parents[1]
sys.path.extend(str(HERE/k) for k in ("return-roofs","walkway-obstructions","terrace-ground"))
from stair_crossing import match
from package import RoofAssembly,digest,replace_mesh


def package(base, samples, out, ids, close_risers=False, layout=None):
    manifest, sources = [json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","sources")]
    assert digest(base/"campus.glb") == manifest["assembly_sha256"]
    grid = Grid(manifest["bounds_wsen"])
    _, scenery, _ = load_map(grid,Path(".cache/osm"))
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    scene = trimesh.load_scene(base/"campus.glb",process=False)
    changes = {}
    cameras = []
    results = {}
    for rec in samples:
        if rec["feature"] not in ids:
            continue
        heights = None if layout else fit(rec)
        feature = next(f for f in scenery.features if f.id == rec["feature"] and f.kind == "steps")
        bounds = None
        if layout:
            if len(feature.centerline.coords) != 2 or not feature.tags.get("step_count"):
                raise ValueError("Spacing experiment requires a straight stair with a tagged count")
            bounds,heights = fit_spacing(rec["samples"],rec["length_m"],int(feature.tags["step_count"]),layout!="uniform",rec.get("terminal_height_m"))
            if layout=="terminal":
                original_bounds,original_levels = fit_spacing(rec["samples"],rec["length_m"],len(heights),True)
                # Preserve surveyed lower treads. Admit the shortest transition whose
                # modeled risers stay within the observed range plus survey uncertainty.
                limit = np.quantile(abs(np.diff(original_levels)),.90)+.06
                for start_index in range(len(heights)-2,-1,-1):
                    weight=np.clip((np.arange(len(heights))-start_index)/(len(heights)-1-start_index),0,1)
                    levels=original_levels+weight*(heights-original_levels)
                    if max(abs(np.diff(levels))) <= limit:
                        edge_weight=np.r_[weight,1.]
                        bounds=original_bounds+edge_weight*(bounds-original_bounds)
                        heights=levels
                        break
            start,end = np.asarray(feature.centerline.coords)
            axis = (end-start)/feature.centerline.length
        matched = []
        for tile in grid.tiles():
            if not tile.polygon.intersects(feature.geometry):
                continue
            verts = {}
            matches = match(base,feature.id,tile.key,verts)
            for tread in matches["treads"]:
                i = tread["tread"]
                if not np.isfinite(heights[i]):
                    continue
                name = tread["owner"]
                transform,key = scene.graph[name]
                offset = origin+transform[:3,3]
                if name not in changes:
                    changes[name] = scene.geometry[key].copy()
                original = scene.geometry[key].vertices
                distance,_ = cKDTree(verts[i]-offset).query(original)
                mask = distance < 0.0001
                if not mask.any():
                    raise ValueError("Tread failed to match tile-local vertices")
                if bounds is not None:
                    xy = original[mask][:,[0,2]]+offset[[0,2]]
                    station = (xy-start)@axis
                    width = feature.centerline.length/len(heights)
                    fraction = np.clip(station/width-i,0,1)
                    shift = bounds[i] + fraction*(bounds[i+1]-bounds[i])-station
                    changes[name].vertices[np.ix_(mask,[0,2])] += shift[:,None]*axis
                changes[name].vertices[mask,1] += heights[i]-tread["top_m"]
                if close_risers:
                    # A closed riser must reach the lower adjacent tread even on steep runs.
                    neighbors = heights[max(0,i-1):i+2]
                    floor = np.nanmin(neighbors)-0.04
                    bottom = mask & (original[:,1]+offset[1] < tread["top_m"]-0.01)
                    changes[name].vertices[bottom,1] = np.minimum(
                        changes[name].vertices[bottom,1],floor-offset[1])
                matched.append(i)
        if not matched:
            raise ValueError(f"No identifiable tread geometry for {feature.id}")
        if bounds is not None and len(set(matched))!=len(heights):
            raise ValueError(f"Incomplete spacing geometry for {feature.id}: {len(set(matched))}")
        results[feature.id] = dict(matched=sorted(set(matched)),
                                   unmatched=sorted(set(map(int,np.flatnonzero(np.isfinite(heights))))-set(matched)))
        if bounds is not None:
            results[feature.id].update(bounds_m=bounds.tolist(),heights_m=heights.tolist())
        line = feature.centerline
        def station(fraction):
            return np.array(line.interpolate(fraction,normalized=True).coords[0])
        lower = 0.18 if heights[0]<heights[-1] else 0.82
        target = 0.55
        def xyz(t,above):
            x,z = station(t)
            return ([x,heights[int(len(heights)*t)]+above,z]-origin).tolist()
        cameras.append(dict(eye=xyz(lower,1.65),target=xyz(target,.65)))
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg"))
    assembly = RoofAssembly((base/"campus.glb").read_bytes())
    for t in manifest["tiles"]:
        parts = {k:v for k,v in changes.items() if k.startswith(t["id"]+"_")}
        if not parts:
            continue
        path = out/t["glb"]
        raw = RoofAssembly(path.read_bytes())
        for name,mesh in parts.items():
            for target in (raw,assembly):
                replace_mesh(target,name,mesh)
        raw.write(path)
        t["sha256"] = digest(path)
    assembly.write(out/"campus.glb")
    manifest.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    sources.setdefault("stair_profile_trial",{}).update(results)
    sources["stair_closed_risers_trial"] = close_risers
    for k,v in [("manifest",manifest),("sources",sources),("cameras",cameras)]:
        write_json(out/(k+".json"),v)
    verify(out)


if __name__ == "__main__":
    base,data,out = map(Path,sys.argv[1:4])
    package(base,json.loads(data.read_bytes()),out,set(sys.argv[4:]),"--close-risers" in sys.argv,
            next((k for k in ("uniform","variable","terminal") if "--"+k in sys.argv),None))
