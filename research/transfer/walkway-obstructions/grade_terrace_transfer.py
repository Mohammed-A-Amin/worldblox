"""Check neighboring survey cell elevations against actual route surfaces at nearest stations."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree

from worldblox.campus_building_grade import _world_mesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def run():
    root=Path(__file__).parent
    observations=json.loads((root/'evans-terrace-cells.json').read_bytes())
    _,scene,_=load_map(Grid(),Path('.cache/osm'),building_passages=True)
    ring=next(f.centerline for f in scene.features if f.id=='w1365665765')
    results={}
    for folder,trial in [('campus-evans-stair-link','current-covered-ring'),('campus-terrace-link','terrace-ring-model'),('campus-flush-link','terrace-flush-model')]:
        p=Path('build')/folder
        manifest=json.loads((p/'manifest.json').read_bytes())
        terrain_origin=np.array(manifest['assembled_origin_east_up_south_m'])
        assembly=trimesh.load_scene(p/'campus.glb',process=False)
        probes=np.array_split(np.load(Path('build')/trial/'w1365665765-probes.npy'),9)[1]
        index=cKDTree(probes[:,[0,2]])
        results[folder]={}
        for flight,record in observations.items():
            cells=np.array(record['cells'])
            mask=shapely.distance(shapely.points(cells[:,:2]),ring)<1.3
            c=cells[mask]
            nearest=shapely.line_interpolate_point(ring,shapely.line_locate_point(ring,shapely.points(c[:,:2])))
            xy=shapely.get_coordinates(nearest)
            _,i=index.query(xy)
            eye=np.column_stack((xy[:,0],probes[i,1]+.9,xy[:,1]))
            height=np.full(len(xy),np.nan)
            for n in assembly.graph.nodes_geometry:
                if not (n.endswith('_ground') or n.rsplit('_',2)[-2] in {'concrete','brick','pavers','asphalt','stone','gravel'} or ('_r6411209_' in n and n.endswith('_building'))):continue
                tr,k=assembly.graph[n]
                bounds=assembly.geometry[k].bounds+tr[:3,3]+terrain_origin
                if np.any(xy.min(axis=0)>bounds[1,[0,2]]) or np.any(xy.max(axis=0)<bounds[0,[0,2]]):continue
                mesh=_world_mesh(assembly,[n],terrain_origin)
                hits,ids,_=mesh.ray.intersects_location(eye,np.tile([0,-1.,0],(len(eye),1)),multiple_hits=False)
                if len(ids):height[ids]=np.fmax(height[ids],hits[:,1])
            if not np.isfinite(height).all():raise ValueError('Missing exported floor')
            errs=abs(height-c[:,2])
            results[folder][flight]=dict(n=len(c),mae_m=float(errs.mean()),median_error_m=float(np.median(errs)),
                                      p90_error_m=float(np.quantile(errs,.9)),within_25cm=int(sum(errs<=.25)))
    return results


if __name__=='__main__':print(json.dumps(run(),indent=2))
