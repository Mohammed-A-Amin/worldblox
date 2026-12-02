"""Measure covered-gallery connections along the mapped exterior walking routes."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from shapely.geometry import Point

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def grade(campus, candidates):
    manifest=json.loads((campus/'manifest.json').read_bytes())
    grid=Grid(manifest['bounds_wsen'])
    _,scenery,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    galleries={p['mapped_colonnade']['way'] for f in manifest['features'] for p in f['pieces'] if 'mapped_colonnade' in p}
    ends=[Point(f.centerline.coords[i]) for f in scenery.features if f.id in galleries for i in (0,-1)]
    routes=[f for f in scenery.features if f.kind=='road' and f.id not in galleries and f.centerline is not None
            and f.centerline.length<10 and any(f.centerline.distance(end)<.01 for end in ends)]
    output={}
    for candidate in candidates:
        mesh=trimesh.load_mesh(candidate,process=False)
        mesh.apply_translation(manifest['assembled_origin_east_up_south_m'])
        rows={}
        for f in routes:
            stations=np.arange(.05,f.centerline.length,.10)
            points=[f.centerline.interpolate(s).coords[0] for s in stations]
            z=mesh_heights(mesh,np.asarray(points))
            rows[f.id]=dict(length_m=f.centerline.length, probes=len(z), supported=int(np.isfinite(z).sum()),
                            missing_stations_m=np.round(stations[~np.isfinite(z)],2).tolist())
        output[candidate.parent.name]=rows
    return output


if __name__=='__main__':
    campus, dest, *models=map(Path,sys.argv[1:])
    dest.write_text(json.dumps(grade(campus,models),indent=2)+'\n')
