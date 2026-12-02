"""Recover individually observed treads on mapped two-step gallery approaches."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from shapely.ops import substring

from returns_fit import extract
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def fit(stations, heights, length, sign):
    best = None
    # Search both break positions independently, with a physical minimum tread run.
    for first in np.arange(.12, length-.30, .025):
        for second in np.arange(first+.22, length-.08, .025):
            labels = np.searchsorted([first, second], stations)
            groups = [heights[labels == i] for i in range(3)]
            if min(map(len, groups)) < 5:
                continue
            levels = np.array([np.median(g) for g in groups])
            rises = sign*np.diff(levels)
            if np.min(rises) < .08 or np.max(rises) > .24:
                continue
            errors = abs(heights-levels[labels])
            if np.quantile(errors, .90) > .08:
                continue
            loss = errors.mean()
            if best is None or loss < best[0]:
                best = loss, [first, second], levels
    return best


def run(folder, trace, output, datasets):
    m = json.loads((folder/'manifest.json').read_bytes())
    grid = Grid(m['bounds_wsen'])
    origin = np.array(m['assembled_origin_east_up_south_m'])
    _, scenery, _ = load_map(grid, Path('.cache/osm'), building_passages=True)
    scene = trimesh.load_scene(folder/'campus.glb', process=False)
    result = {}
    for f in scenery.features:
        rows = [r for e in trace for r in e['samples'] if r['way'] == f.id]
        if not rows or f.kind != 'steps' or f.tags.get('step_count') != '2' or f.tags.get('incline') not in ('up','down'):
            continue
        measured = [r[datasets[0]]['median_m'] for r in rows if r[datasets[0]]['count'] >= 12]
        if len(measured) < 2 or len(f.centerline.coords) != 2:
            continue
        a, b = np.array(f.centerline.coords)
        line = f.centerline
        axis = (b-a)/line.length
        normal = axis[::-1]*[-1,1]
        width = f.geometry.area/line.length
        def cloud(dataset):
            raw = extract(grid, f.geometry.buffer(.4), dataset, classes=(0,1,2,6,8), point_source_ids=True)
            uv = (raw[:,:2]-a) @ np.column_stack((axis,normal))
            keep = ((abs(uv[:,1]) < min(.65,width*.45)) & (abs(raw[:,2]-np.median(measured)) < .8)
                    & (raw[:,3] == raw[:,4]))
            return uv[keep,0],raw[keep]
        station, raw = cloud(datasets[0])
        direction = 1 if f.tags['incline']=='up' else -1
        model = fit(station,raw[:,2],line.length,direction)
        if model is None:
            result[f.id] = dict(selected=False)
            continue
        loss, breaks, levels = model
        pieces = []
        for lo,hi,y in zip([0,*breaks],[*breaks,line.length],levels):
            polygon = substring(line,lo,hi).buffer(width/2,cap_style='flat')
            base = min(levels)-.1
            mesh = trimesh.creation.extrude_polygon(polygon,y-base)
            x,s,z = mesh.vertices.T
            mesh.vertices = np.column_stack((x,z+base,s))-origin
            mesh.invert()
            pieces.append(mesh)
        mesh = trimesh.boolean.union(pieces,engine='manifold')
        assert mesh.is_volume
        file = output/(f.id+'.glb')
        mesh.export(file)
        actual = trimesh.load_mesh(file,process=False)
        actual.apply_translation(origin)
        ref_station, ref = cloud(datasets[1])
        # Score the same physical points for the assembled control, candidate, ramp and flat landing.
        inner = (ref_station>0)&(ref_station<line.length)
        points = ref[inner,:2]
        baseline = np.full(len(points),np.nan)
        for node in scene.graph.nodes_geometry:
            if node.rsplit('_',2)[-2] not in {'concrete','pavers','brick','gravel','asphalt'} and not node.endswith('_ground'):
                continue
            surface = _world_mesh(scene,[node],origin)
            lo,hi = surface.bounds[:,[0,2]]
            mask = ((points>=lo)&(points<=hi)).all(axis=1)
            if mask.any():
                baseline[mask] = np.fmax(baseline[mask],mesh_heights(surface,points[mask]))
        z = ref[inner,2]
        prediction = mesh_heights(actual,points)
        ramp = np.polyfit(station,raw[:,2],1)
        def mae(values):
            return float(np.mean(abs(values-z))) if len(z) else None
        assert np.isfinite(baseline).all() and np.isfinite(prediction).all()
        strips = {}
        for strip in np.unique(raw[:,5]):
            mask = raw[:,5]!=strip
            trial = fit(station[mask],raw[mask,2],line.length,direction)
            if trial is None:
                continue
            _,cuts,hs = trial
            labels = np.searchsorted(cuts,station[~mask])
            strips[str(int(strip))] = dict(count=int((~mask).sum()),per_level=np.bincount(labels,minlength=3).tolist(),
                mae_m=float(abs(hs[labels]-raw[~mask,2]).mean()))
        result[f.id] = dict(selected=True,fit_mae_m=loss,breaks_m=breaks,levels_m=levels.tolist(),strip_holdouts=strips,
            older_returns_by_level=np.bincount(np.searchsorted(breaks,ref_station[inner]),minlength=3).tolist(),
            older_mae_m=dict(campus=mae(baseline),level=mae(np.median(raw[:,2])),ramp=mae(np.polyval(ramp,ref_station[inner])),steps=mae(prediction)))
        np.savez(output/(f.id+'.npz'),station=station,z=raw[:,2],ref_station=ref_station[inner],ref=z,
                 baseline=baseline,length=line.length,breaks=breaks,levels=levels)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','trace','output','grade'):
        p.add_argument(key,type=Path)
    p.add_argument('datasets',nargs=2)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    result=run(args.folder,json.loads(args.trace.read_bytes()),args.output,args.datasets)
    args.grade.write_text(json.dumps(result,indent=2)+'\n')
