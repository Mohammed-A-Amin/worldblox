"""Fit conservative courtyard crowns from joint spectral, local relief and map evidence."""
import argparse
import json
from pathlib import Path
from runpy import run_path
import shutil

import numpy as np
from scipy import ndimage
import shapely
import trimesh
from shapely.geometry import Point,Polygon

from worldblox.canopy import _exclusions
from worldblox.export import PALETTE,linear_colors,write_json
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import Feature,_prop,load_map
from worldblox.survey import prepare_survey
from worldblox.verify import verify


def peaks(hole,survey,exclusions):
    x0,z0,x1,z1=hole.bounds
    x,z=np.meshgrid(np.arange(np.floor(x0)-2,np.ceil(x1)+2)+.5,
                    np.arange(np.floor(z0)-2,np.ceil(z1)+2)+.5)
    rgb=survey.color(x,z).astype(float)
    red,green,blue=rgb.transpose(2,0,1)[:3]
    nir=survey.nir(x,z).astype(float)
    h=survey.surface(x,z)-survey.ground(x,z)
    inside=shapely.contains_xy(hole.buffer(-1),x,z)
    mask=inside&(h>=3)&(h<=45)&(nir-red>=.10*(nir+red))&(green>blue+4)&(green>=red)
    # Courtyard roofs and pool decks may be green. Require local variation in canopy height.
    supported=ndimage.uniform_filter(mask.astype(float),5,mode='constant')>=.48-1e-8
    radius=ndimage.distance_transform_edt(supported)
    score=np.where(mask,np.minimum(radius,5)+np.nan_to_num(h)/100,0)
    indices=np.argwhere((score==ndimage.maximum_filter(score,9))&mask&(radius>=1.5))
    centers=[]
    for i,j in sorted(indices,key=lambda ij:-score[tuple(ij)]):
        point=Point(x[i,j],z[i,j])
        r=min(radius[i,j],5.,point.distance(exclusions.geometries[exclusions.nearest(point)])-.05)
        for cx,cz,_,cr in centers:
            r=min(r,np.hypot(point.x-cx,point.y-cz)-cr)
        disk=(x-point.x)**2+(z-point.y)**2<=r**2
        heights=h[disk&mask]
        if r>=1.5 and len(heights)>=7 and np.ptp(np.percentile(heights,[15,85]))>=1.2:
            centers.append((point.x,point.y,float(np.percentile(heights,90)),float(r)))
    return centers


def run(base,out):
    utility=run_path(str(Path(__file__).resolve().parents[1]/'world-feature-inventory/package_hedges.py'))
    assembly_type,append,digest=(utility[k] for k in ('RoofAssembly','append_mesh','digest'))
    m,src,quality=[json.loads((base/(k+'.json')).read_bytes()) for k in ('manifest','sources','quality')]
    grid=Grid(m['bounds_wsen'])
    survey=prepare_survey(grid,Path('.cache/worldblox'))
    b,sc,prov=load_map(grid,Path('.cache/osm'))
    assert prov['responses_sha256']==src['map']['responses_sha256']
    exclusions=_exclusions(b,sc)
    origin=np.array(m['assembled_origin_east_up_south_m'])
    crowns={}
    for fid,p,t in b:
        for i,ring in enumerate(p.interiors):
            court=Polygon(ring).intersection(grid.polygon)
            if court.is_empty:continue
            for cx,cz,h,r in peaks(court,survey,exclusions):
                key=f'court_{fid}_{i}_{cx}_{cz}'
                crowns[key]=(cx,cz,h,r)
    shutil.copytree(base,out,ignore=shutil.ignore_patterns('*.jpg','*.png','*.log'))
    assembly=assembly_type((base/'campus.glb').read_bytes())
    added=[]
    for tile,row in zip(grid.tiles(),m['tiles'],strict=True):
        raw=None
        for key,(x,z,h,r) in crowns.items():
            point=Point(x,z)
            if not tile.polygon.intersects(point.buffer(r)):continue
            feature=Feature(key,'tree','',point,{'height':str(h),'diameter_crown':str(2*r)})
            for mat,mesh in _prop(feature,tile.polygon,survey):
                name=tile.key+'_'+key+'_'+mat
                mesh.apply_translation(-origin-np.array(row['translation_in_assembled_m']))
                mesh.visual.vertex_colors=linear_colors([[*PALETTE[mat],255]])[0]
                if raw is None:raw=assembly_type((base/row['glb']).read_bytes())
                for target in (raw,assembly):append(target,name,mesh,tile.key+'_ground')
                faces=len(mesh.faces)
                row['triangles']+=faces;row['meshes']+=1
                quality['triangles']+=faces;quality['mesh_count']+=1
                added.append((name,mat,key))
        if raw:
            raw.write(out/row['glb'])
            row['sha256']=digest(out/row['glb'])
    assembly.write(out/'campus.glb')
    m.update(assembly_sha256=digest(out/'campus.glb'),assembly_bytes=(out/'campus.glb').stat().st_size)
    scene=trimesh.load_scene(out/'campus.glb',process=False)
    checks=[]
    for name,mat,key in added:
        if mat!='foliage':continue
        transform,k=scene.graph[name];mesh=scene.geometry[k]
        x,z,h,r=crowns[key]
        xx,zz=np.meshgrid(np.arange(np.floor(x-r),np.ceil(x+r))+.5,np.arange(np.floor(z-r),np.ceil(z+r))+.5)
        xy=np.column_stack((xx.ravel(),zz.ravel()))
        off=origin+transform[:3,3]
        top=mesh_heights(mesh,xy-off[[0,2]])+off[1]
        ground=survey.ground(*xy.T); ref=survey.reference_surface(*xy.T)
        ok=np.isfinite(top)&np.isfinite(ref)&np.isfinite(ground)
        checks.append(dict(key=key,samples=int(ok.sum()),older_above_3m=int((ref[ok]-ground[ok]>=3).sum()),
            ground_absolute_sum_m=float(abs(ref[ok]-ground[ok]).sum()),crown_absolute_sum_m=float(abs(ref[ok]-top[ok]).sum())))
    report=dict(crowns=crowns,mesh_count=len(added),readback=checks,base_sha256=digest(base/'campus.glb'))
    src['courtyard_canopy_experiment']=report
    for k,v in [('manifest',m),('quality',quality),('sources',src),('court-grade',report)]:write_json(out/(k+'.json'),v)
    verify(out)
    print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path);p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))
