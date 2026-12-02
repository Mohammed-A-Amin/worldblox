"""Probe five longitudinal strips on every in-bounds mapped staircase."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import _stair_count, load_map

base = Path("build/cambridge-bike-stands" if "--cambridge" in sys.argv else "build/berkeley-bike-stands")
trial = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/berkeley-terrain-fit-stairs")
manifest = json.loads((base / "manifest.json").read_bytes())
grid = Grid(manifest["bounds_wsen"])
_, scene, _ = load_map(grid, Path(".cache/osm"), building_passages=True)
pairs = [(p, trial / "terrain" / p.name) for p in (base / "terrain").glob("*.npy")]
assert len(pairs) == len(manifest["tiles"])
if "--new-spacing" in sys.argv:
    trial_manifest = json.loads((trial/"manifest.json").read_bytes())
    assert trial_manifest["bounds_wsen"] == manifest["bounds_wsen"] and len(trial_manifest["tiles"]) == len(pairs)
    assert all(np.load(b).ndim == 2 and np.isfinite(np.load(b)).all() for _,b in pairs)
elif "--changed-ground" in sys.argv:
    assert all(np.load(a).shape == np.load(b).shape for a,b in pairs)
else:
    assert all(np.array_equal(np.load(a), np.load(b)) for a,b in pairs)
wide_ends = "--wide-ends" in sys.argv
endpoints = "--endpoints" in sys.argv or wide_ends
risers = "--risers" in sys.argv
include_grass = "--grass" in sys.argv
xy, materials, ids, end_distances = [], [], [], []
for f in scene.features:
    line = f.centerline
    if f.kind != "steps" or line.length < 1 or not grid.polygon.covers(f.geometry):
        continue
    width = f.geometry.area / line.length
    if risers:
        count = _stair_count(f)
        span = line.length / count
        for station in np.arange(1,count)*span:
            p, q = [np.asarray(line.interpolate(station+k*min(.05,.2*span)).coords[0]) for k in (-1,1)]
            normal = (q-p)[::-1]*[-1,1]/max(np.linalg.norm(q-p),1e-9)
            for frac in (-.4,0,.4):
                xy.extend((p+normal*frac*width, q+normal*frac*width))
                materials.extend((f.material,f.material))
                ids.extend((f.id,f.id))
        continue
    if endpoints:
        for start in (True, False):
            tip = np.asarray(line.coords[0 if start else -1])
            inside = np.asarray(line.interpolate(.15 if start else line.length-.15).coords[0])
            tangent = (inside-tip)/max(np.linalg.norm(inside-tip),1e-9)
            normal = tangent[::-1]*[-1,1]
            for fraction in ([-.4,-.2,0,.2,.4] if wide_ends else [0]):
                shift = fraction * width * normal
                xy.extend((inside+shift, 2*tip-inside+shift))
                materials.extend((f.material, "landing"))
                ids.extend((f.id,f.id))
        continue
    for station in np.arange(0.25, line.length, 0.5):
        center = np.array(line.interpolate(station).coords[0])
        delta = np.subtract(line.interpolate(station+.1).coords[0], line.interpolate(station-.1).coords[0])
        if np.linalg.norm(delta) == 0:
            continue
        normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
        for frac in [-.4,-.2,0,.2,.4]:
            xy.append(center + width * frac * normal)
            materials.append(f.material)
            ids.append(f.id)
            end_distances.append(min(station, line.length-station))
xy, materials = np.array(xy), np.array(materials)
report = {}
for folder in (base, trial):
    folder_origin = json.loads((folder/"manifest.json").read_bytes())["assembled_origin_east_up_south_m"]
    assembled = trimesh.load(folder / "campus.glb", process=False)
    ground, tread = np.full(len(xy), np.nan), np.full(len(xy), np.nan)
    for node in assembled.graph.nodes_geometry:
        material = node.rsplit("_", 2)[-2]
        land = node.endswith("_ground") or (include_grass and material == "grass")
        landing_material = endpoints and material in {"concrete", "asphalt", "brick", "gravel", "pavers", "stone"}
        if not land and material not in materials and not landing_material:
            continue
        t, key = assembled.graph[node]
        mesh = assembled.geometry[key].copy()
        mesh.apply_transform(t)
        mesh.apply_translation(folder_origin)
        lo, hi = mesh.bounds[:, [0, 2]]
        chosen = ((xy >= lo) & (xy <= hi)).all(axis=1)
        if not land:
            chosen &= (materials == material) | ((materials == "landing") & landing_material)
        if chosen.any():
            z = ground if land else tread
            z[chosen] = np.fmax(z[chosen], mesh_heights(mesh, xy[chosen]))
    relief = tread-ground
    if risers:
        visible = np.fmax(ground,tread).reshape(-1,2)
        rise = np.abs(visible[:,1]-visible[:,0])
        report[folder.name] = dict(pairs=len(rise),finite=int(np.isfinite(rise).sum()),
                                   p90_m=float(np.nanquantile(rise,.9)),over_25cm=int((rise>.25).sum()))
        continue
    if endpoints:
        inside, outside = tread.reshape(-1,2).T
        if wide_ends:
            inside = np.fmax(ground[::2],inside)
        adjacent_ground = ground[1::2]
        # The nearest exterior surface may be bare terrain. Include terrain when it occludes paving.
        rise = np.abs(inside - np.fmax(adjacent_ground, outside))
        if "--camera" in sys.argv and folder == trial and wide_ends:
            # Use the largest jump in the unchanged control to select a repeatable view.
            pair = int(np.nanargmax(rise))
            point, landing = xy[2*pair:2*pair+2]
            outward = landing-point
            outward /= max(np.linalg.norm(outward),1e-9)
            side = outward[::-1]*[-1,1]
            eye = landing+outward*2.8+side*1.0
            origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
            level = np.fmax(adjacent_ground[pair],outside[pair])
            camera = dict(eye=([eye[0],level+1.55,eye[1]]-origin).tolist(),
                          target=([point[0],inside[pair]+.16,point[1]]-origin).tolist(),
                          way=ids[2*pair])
            Path(__file__).with_name("landing-camera.json").write_text(json.dumps([camera],indent=2)+"\n")
        report[folder.name] = dict(ends=len(rise), finite=int(np.isfinite(rise).sum()),
                                   median_m=float(np.nanmedian(rise)), p90_m=float(np.nanquantile(rise,.9)),
                                   over_20cm=int((rise>.20).sum()), over_30cm=int((rise>.30).sum()))
        continue
    report[folder.name] = dict(stair_ways=len(set(ids)), samples=len(xy), missing=int((~np.isfinite(relief)).sum()),
                               buried_over_2cm=int((relief < -.02).sum()), above_30cm=int((relief > .30).sum()),
                               supported=int(((relief >= -.02)&(relief <= .30)).sum()),
                               minimum_m=float(np.nanmin(relief)), median_m=float(np.nanmedian(relief)),
                               buried_ways=len(set(np.asarray(ids)[relief < -.02])),
                               buried_within_15cm_of_end=int(((relief < -.02) & (np.asarray(end_distances) <= .15)).sum()))
print(report)
Path(__file__).with_name(trial.name + ("-risers.json" if risers else "-wide-ends.json" if wide_ends else "-ends.json" if endpoints else "-with-grass.json" if include_grass else "-readback.json")).write_text(json.dumps(report,indent=2)+"\n")
