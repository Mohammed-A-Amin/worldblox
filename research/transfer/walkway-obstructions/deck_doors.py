"""Place mapped doors where a surveyed outdoor deck meets a wall on another part."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Point

from covered_route_portals import FLIGHTS, route
from door_readback import depths
from mapped_deck_candidates import candidates
from returns_fit import extract
from worldblox.campus_building_grade import _world_mesh
from worldblox.entrances import _wall_basis
from worldblox.buildings import _meters


def doors(base):
    manifest=json.loads((base/'manifest.json').read_bytes())
    source=json.loads((base/'sources.json').read_bytes())['map']['responses_sha256']
    objects={}
    for url,digest in source.items():
        data=(Path('.cache/osm')/(sha256(url.encode()).hexdigest()[:24]+'.json')).read_bytes()
        if sha256(data).hexdigest()!=digest:raise ValueError('OSM snapshot changed')
        for e in json.loads(data)['elements']:objects[e['type'],e['id']]=e
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    rows={}
    for row in candidates(base):
        way=objects['way',int(row['way'][1:])]
        deck=next(f for f in manifest['features'] if f['id']==row['building'])
        fit=deck['pieces'][0].get('surveyed_roof_deck')
        if not fit:continue
        grid,path,_=route(row['way'],row['building'])
        for endpoint in (0,-1):
            nid=way['nodes'][endpoint]
            tags=objects['node',nid].get('tags',{})
            if tags.get('entrance','no')=='no' or tags.get('door') not in ('hinged','double','swinging','yes'):continue
            owners=[f for f in manifest['features'] if f['id'].startswith('w') and f['id'][1:].isdigit() and
                    nid in objects.get(('way',int(f['id'][1:])),{}).get('nodes',[]) and f['id']!=deck['id']]
            if len(owners)!=1:continue
            host=owners[0]['id'];_,_,poly=route(row['way'],host)
            q=np.array(path.centerline.coords[endpoint])
            width=_meters(tags.get('width')) or (1.8 if tags['door']=='double' else .95)
            height=_meters(tags.get('height')) or 2.1
            basis=_wall_basis(poly,Point(q),width+.16)
            if basis is None:continue
            axis,normal=basis
            z=float((q-np.array(fit['center']))@fit['plane'][:2]+fit['plane'][2])
            shell_name=next(n for n in scene.graph.nodes_geometry if '_'+host+'_' in n and n.endswith('_building'))
            wall=_world_mesh(scene,[shell_name],np.array(manifest['assembled_origin_east_up_south_m']))
            xz=q+np.outer([-.5,0,.5],width*axis)+2*normal
            probes=np.vstack([np.c_[xz[:,0],np.full(3,z+h),xz[:,1]] for h in (.2,1.,height+.07)])
            depth=depths(wall,probes,normal)
            observations={}
            for flight in FLIGHTS:
                pts=extract(grid,Point(q).buffer(2),flight,classes=(0,1,2,3,4,5,6,8))
                xy=pts[:,:2]-q
                near=pts[(np.abs(xy@axis)<width/2+.15)&(xy@normal>=0)&(pts[:,3]==pts[:,4])&(abs(pts[:,2]-z)<.3)]
                observations[flight]=dict(samples=len(near),median_z=float(np.median(near[:,2])) if len(near) else None)
            eligible=np.isfinite(depth).all() and np.all(abs(depth)<.10) and observations[FLIGHTS[0]]['samples']>=3
            rows[nid]=dict(status='eligible' if eligible else 'insufficient wall or survey support',host=shell_name,
                           building=host,way=row['way'],path_level=row['level'],grade=z,origin=q.tolist(),normal=normal.tolist(),
                           axis=axis.tolist(),door=tags['door'],width_m=width,height_m=height,surveys=observations,
                           wall_sample_count=int(np.isfinite(depth).sum()),dimensions='estimated' if not {'width','height'}<=tags.keys() else 'tagged')
    return rows


if __name__=='__main__':
    import sys
    print(json.dumps(doors(Path(sys.argv[1])),indent=2))
