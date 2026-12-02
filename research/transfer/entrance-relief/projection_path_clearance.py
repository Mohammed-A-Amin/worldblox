"""Read vertical separation of exported pavement and roof undersides along intersecting footways."""
import json
from pathlib import Path
import numpy as np
import shapely
import trimesh
from part_roof_heights import Grid,load_map,mesh_heights


def run():
    base=Path('build/campus-coverage-preserving-roofs')
    m=json.loads((base/'manifest.json').read_bytes())
    grid=Grid(m['bounds_wsen']);_,scenery,_=load_map(grid,Path('.cache/osm'))
    rows=json.loads(Path('research/transfer/entrance-relief/covered-roof-grades.json').read_bytes())
    result=[]
    for r in rows:
        tile=next(t for t in m['tiles'] if t['id']==r['owner'])
        sc=trimesh.load_scene(base/tile['glb'],process=False)
        def mesh(name):
            tr,k=sc.graph[name];g=sc.geometry[k].copy();g.apply_transform(tr);return g
        off=np.array(m['assembled_origin_east_up_south_m'])+tile['translation_in_assembled_m']
        upper=mesh(r['owner']+'_'+r['key'])
        area=shapely.union_all(shapely.polygons(upper.vertices[upper.faces[upper.face_normals[:,1]>.35]][:,:,[0,2]]+off[[0,2]]))
        xyz=[]
        for i in scenery.index.query(area,predicate='intersects'):
            f=scenery.features[i]
            if f.kind!='road' or f.tags.get('highway') not in ('footway','path','pedestrian'):continue
            for seg in shapely.get_parts(f.centerline.intersection(area)):
                if seg.geom_type=='LineString' and seg.length>.1:
                    xyz.extend(seg.interpolate(x).coords[0] for x in np.arange(.05,seg.length,.25))
        if not xyz:continue
        xy=np.array(xyz)-off[[0,2]]
        # Invert the lower faces to read the downward-facing roof underside.
        underside=upper.submesh([upper.face_normals[:,1]<-.35],append=True);underside.invert()
        h=mesh_heights(underside,xy)
        pavement=np.full(len(xy),np.nan)
        for n in sc.graph.nodes_geometry:
            if any('_'+s+'_' in n for s in ('asphalt','concrete','brick','gravel','paving')):
                pavement=np.fmax(pavement,mesh_heights(mesh(n),xy))
        terrain=mesh_heights(mesh(r['owner']+'_ground'),xy)
        clear=h-pavement
        result.append(dict(key=r['key'],name=r['name'],sampled=len(xy),measured=int(np.isfinite(clear).sum()),
                           pavement_above_terrain_range_m=[float(np.nanmin(pavement-terrain)),float(np.nanmax(pavement-terrain))] if np.isfinite(pavement-terrain).any() else None,
                           elevation_samples=np.round(np.column_stack([xy+off[[0,2]],terrain+off[1],pavement+off[1],h+off[1]]),3).tolist(),
                           minimum_m=float(np.nanmin(clear)) if np.isfinite(clear).any() else None,under_2m=int((clear<2).sum())))
    return result


if __name__=='__main__':print(json.dumps(run(),indent=2))
