"""Extend asphalt to paired curb estimates, preserving the original terrain facets."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import shapely
from shapely.geometry import Polygon,LineString,Point
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map,_draped
from worldblox.terrain import TerrainFaces
sys.path.append(str(Path(__file__).resolve().parents[1]/'world-feature-inventory'))
from package_hedges import RoofAssembly,append_mesh

HERE=Path(__file__).resolve().parent

def run(base,reference,out):
    rows=json.loads((HERE/'curbs.json').read_bytes());fit={};checks=[]
    for key in sorted(set(r['way'] for r in rows)):
        for side in [-1,1]:
            approach=[r for r in rows if r['side']==side and r['way']==key and 20<abs(r['along'])<39 and r['candidates']]
            train=approach[::2];test=approach[1::2]
            if len(train)<4:raise ValueError('Insufficient independent curb stations')
            width=float(np.median([r['candidates'][0][1] for r in train]))
            fit[key,side]=width
            checks.extend(abs(r['candidates'][0][1]-width) for r in test)
    meta=json.loads((reference/'manifest.json').read_bytes());g=Grid(meta['bounds_wsen'])
    _,features,_=load_map(g,Path('.cache/osm'))
    ways=[f for f in features.features if (f.id,1) in fit];coords=[];l=[];r=[]
    for way in ways:
        line=way.centerline
        for d in np.arange(0,line.length+.5,.5):
            pt=np.array(line.interpolate(d).coords[0])
            if not 573.9<pt[0]<643:continue
            vec=np.array(line.interpolate(min(d+.25,line.length)).coords[0])-np.array(line.interpolate(max(0,d-.25)).coords[0])
            if np.linalg.norm(vec)<1e-7:continue
            if vec[0]<0:vec=-vec
            normal=np.array([-vec[1],vec[0]])/np.linalg.norm(vec)
            default=way.geometry.area/line.length/2
            taper=np.clip(min(pt[0]-574,643-pt[0])/7,0,1)
            # Width transitions through the intersection between its two measured approaches.
            ordered=sorted(ways,key=lambda f:f.centerline.centroid.x)
            alpha=np.clip((pt[0]-594)/16,0,1)
            def width(side):
                w=(1-alpha)*fit[ordered[0].id,side]+alpha*fit[ordered[-1].id,side]
                return default+taper*(w-default)
            coords.append(pt[0]);l.append(pt-normal*width(-1));r.append(pt+normal*width(1))
    idx=np.argsort(coords);poly=Polygon(np.vstack((np.array(l)[idx],np.array(r)[idx][::-1]))).buffer(0)
    origin=np.array(meta['assembled_origin_east_up_south_m'])
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    ground='r00_c04_ground'; road='r00_c04_asphalt_0'
    t,k=scene.graph[road];m=scene.geometry[k];off=origin+t[:3,3]
    tris=m.triangles[m.face_normals[:,1]>.1][:,:,[0,2]]+off[[0,2]]
    old=shapely.union_all(shapely.polygons(tris),grid_size=.0001)
    addition=poly.difference(old)
    tile=next(t for t in g.tiles() if t.key=='r00_c04')
    terrain=TerrainFaces(tile.bounds,np.load(reference/'terrain/r00_c04.npy'))
    parts=[_draped(p,None,.204,terrain=terrain,thickness=.18) for p in shapely.get_parts(addition) if p.area>.01]
    mesh=trimesh.util.concatenate([p for p in parts if p is not None])
    mesh.apply_translation(-off);mesh.visual.vertex_colors=m.visual.vertex_colors[0]
    raw=RoofAssembly((base/'campus.glb').read_bytes())
    name='r00_c04_measured_asphalt_margin'
    append_mesh(raw,name,mesh,ground)
    out.mkdir();raw.write(out/'campus.glb')
    shutil.copyfile('build/north-gate-survey-crosswalk/cameras.json',out/'cameras.json')
    candidate=trimesh.load_scene(out/'campus.glb',process=False);tr,k=candidate.graph[name]
    delta=origin+tr[:3,3]
    reports=[]
    for mark in json.loads((HERE/'survey-crosswalk.json').read_bytes()):
        xy=np.vstack([mark['center'],mark['outline']]);h0=mesh_heights(m,xy-off[[0,2]])
        h1=mesh_heights(candidate.geometry[k],xy-delta[[0,2]])
        reports.append(dict(original=bool(np.isfinite(h0).all()),candidate=bool(np.isfinite(np.fmax(h0,h1)).all())))
    return dict(half_widths={f'{k}/{s}':v for (k,s),v in fit.items()},held_stations=len(checks),held_median_m=float(np.median(checks)),held_p90_m=float(np.percentile(checks,90)),added_area_m2=addition.area,marks=reports)

if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
