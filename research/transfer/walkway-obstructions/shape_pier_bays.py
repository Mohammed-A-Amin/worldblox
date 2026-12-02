"""Recover a connected run of supported pier faces and bays in an existing terrace shell."""
import json
from pathlib import Path
import sys

import manifold3d
import numpy as np
import trimesh
import shapely
from shapely.geometry import Polygon

from worldblox.campus_building_grade import _world_mesh
from pier_profile import frame
from terrace_apertures import geometry, package_shell


def run(output,profile=None,clip=False):
    _,manifest,host,line,level=geometry()
    base=Path('build/campus-welded-apertures')
    profiles=json.loads((profile or Path(__file__).with_name('evans-pier-fit.json')).read_bytes())
    rays=np.load('build/evans-terrace-rays/CA_AlamedaCo_3_2021.npz')['rays']
    xy=rays[:,:2]+rays[:,3:5]*(level+1.45-rays[:,2,None])
    center=np.array(line.centroid.coords[0])
    corners=np.array(line.simplify(.2).coords)
    cuts=[];piers=[];accepted=[];rectangles=[]
    cut_floor=level
    cut_soffit=level+2.65
    for entry in profiles:
        m=entry['model'];side=entry['side']
        # Require at least one independent strip to support the face spacing and width.
        good=any(f and f['held_points']>=12 and f['median_distance_m']<.10 and
                 abs(f['pitch_m']-m['pitch_m'])<.12 and abs(f['width_m']-m['width_m'])<.12 for f in entry['folds'].values())
        if not good:continue
        a,b=corners[side:side+2];u,v=frame(a,b,center)
        along=(xy-a)@u;depth=(xy-a)@v
        def prism(s0,s1,d0,d1,lo,hi):
            poly=Polygon([a+u*s+v*d for s,d in ((s0,d0),(s1,d0),(s1,d1),(s0,d1))])
            mesh=trimesh.creation.extrude_polygon(poly,hi-lo)
            x,s,y=mesh.vertices.T.copy();mesh.vertices=np.column_stack((x,lo+y,s));mesh.invert()
            return mesh
        ends={}
        for left,right in zip(m['sites'],m['sites'][1:]):
            lo=left['station_m'];hi=right['station_m']-m['width_m']
            if abs(right['station_m']-lo-m['pitch_m'])>.12:continue
            visible=(along>lo)&(along<hi)&(depth>.25)&(depth<min(left['front_m'],right['front_m']))
            sectors=np.histogram(along[visible],np.linspace(lo,hi,9))[0]
            if np.count_nonzero(sectors)<6:continue
            cuts.append(prism(lo,hi,-.35,6.,cut_floor,cut_soffit))
            accepted.append(dict(side=side,left_m=lo,right_m=hi,ray_sectors=sectors.tolist()))
            for site in (left,right):ends[site['station_m']]=site
        for s,site in ends.items():
            front=site['front_m'];inner=site['observed_inner_m']
            cuts.append(prism(s-m['width_m'],s,front,6.,cut_floor,cut_soffit))
            # Connect the measured side extent to floor and soffit; the unseen back face is inferred.
            rectangles.append((a.copy(),u.copy(),v.copy(),s-m['width_m'],s,inner,front))
            piers.append(prism(s-m['width_m'],s,inner,front,level-.02,level+2.67))
    if not cuts:raise ValueError('No adjacent supported pier bays')
    def build(shell):
        def solid(mesh):
            value=manifold3d.Manifold(manifold3d.Mesh64(mesh.vertices.astype('f8'),mesh.faces.astype('u8')))
            if value.status()!=manifold3d.Error.NoError:raise ValueError('Invalid input solid')
            return value
        opened=manifold3d.Manifold.batch_boolean([solid(m) for m in [shell,*cuts]],manifold3d.OpType.Subtract)
        supports=list(map(solid,piers))
        if clip:
            source=Path('build/campus-rsf-gallery')
            source_manifest=json.loads((source/'manifest.json').read_bytes())
            tile=next(t for t in source_manifest['tiles'] if t['id']=='r01_c05')
            scene=trimesh.load_scene(source/tile['glb'],process=False)
            node=next(n for n in scene.graph.nodes_geometry if '_r6411209_' in n and n.endswith('_building'))
            offset=np.asarray(source_manifest['assembled_origin_east_up_south_m'])+tile['translation_in_assembled_m']
            envelope=_world_mesh(scene,[node],offset)
            envelope.merge_vertices(merge_tex=True,merge_norm=True)
            roof=envelope.triangles[envelope.face_normals[:,1]>.001][:,:,[0,2]]
            outline=shapely.union_all(shapely.polygons(roof)).buffer(-.002)
            supports=[]
            for a,u,v,s0,s1,d0,d1 in rectangles:
                def rectangle(d):
                    return Polygon([a+u*s+v*t for s,t in ((s0,d0),(s1,d0),(s1,d),(s0,d))])
                if not outline.covers(rectangle(d0+.01)):
                    continue
                lo,hi=d0,d1
                for _ in range(15):
                    mid=(lo+hi)/2
                    if outline.covers(rectangle(mid)):lo=mid
                    else:hi=mid
                part=rectangle(lo-.001)
                mesh=trimesh.creation.extrude_polygon(part,2.69)
                x,s,y=mesh.vertices.T.copy()
                mesh.vertices=np.column_stack((x,y+level-.02,s));mesh.invert()
                supports.append(solid(mesh))
        joined=manifold3d.Manifold.batch_boolean([opened,*supports],manifold3d.OpType.Add)
        result=joined.simplify(.0002).to_mesh64()
        return trimesh.Trimesh(result.vert_properties[:,:3],result.tri_verts,process=False)
    return package_shell(base,output,'r6411209','fitted_pier_bays',dict(bays=accepted,piers=len(piers)),build)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('profile',type=Path,nargs='?')
    parser.add_argument('--clip',action='store_true')
    print(json.dumps(run(**vars(parser.parse_args())),indent=2))
