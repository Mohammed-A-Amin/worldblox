"""Trial terrain clearance under confirmed radial seating, with independent composed height checks."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from shapely import contains_xy, union_all
from shapely.geometry import shape, box

from assembly import RoofAssembly
from returns_fit import extract
from worldblox.campus_building_grade import feature_nodes,_world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.export import write_json
from worldblox.verify import verify
from hashlib import sha256


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(src,sectors,out,survey,confine=False):
    m=json.loads((src/'manifest.json').read_bytes())
    scene=trimesh.load_scene(src/'campus.glb',process=False)
    grid=Grid(m['bounds_wsen'])
    bs,_,_=load_map(grid,Path('.cache/osm'))
    owners=feature_nodes(scene,m['features'],None)
    origin=np.array(m['assembled_origin_east_up_south_m'])
    deltas={};rasters={};stats={}
    for fid,poly,_ in bs:
        areas=[shape(r['polygon']) for r in sectors if r['feature']==fid]
        if not areas:continue
        region=union_all(areas)
        host=_world_mesh(scene,[n for n in owners[fid] if n.endswith('_building')],origin)
        bounds=region.bounds
        xx,zz=np.meshgrid(np.arange(bounds[0],bounds[2],.4),np.arange(bounds[1],bounds[3],.4))
        sample=np.column_stack((xx.ravel(),zz.ravel()))
        sample=sample[contains_xy(region,sample[:,0],sample[:,1])]
        tops=mesh_heights(host,sample)
        valid=np.isfinite(tops);sample=sample[valid];tops=tops[valid]
        tree=cKDTree(sample)
        raw=extract(grid,poly,survey,classes=(0,1,2,6,8))
        raw=raw[(raw[:,3]==raw[:,4]) & contains_xy(region,raw[:,0],raw[:,1])]
        seat=mesh_heights(host,raw[:,:2])
        before=np.full(len(raw),np.nan);after=before.copy()
        for tile in m['tiles']:
            w,n,e,s=tile['bounds_east_south_m']
            if not box(w,n,e,s).intersects(poly):continue
            node=tile['id']+'_ground'
            mesh=_world_mesh(scene,[node],origin)
            loc=src/'terrain'/(tile['id']+'.npy')
            y=np.load(loc)
            nz,nx=y.shape
            xs,zs=np.meshgrid(np.linspace(w,e,nx),np.linspace(n,s,nz))
            xy=np.column_stack((xs.ravel(),zs.ravel()))
            spacing=max((e-w)/(nx-1),(s-n)/(nz-1))
            # Guard the exterior by the largest distance from a post to a supported triangle vertex.
            inner=poly.buffer(-spacing*1.42)
            support=region.buffer(-spacing*1.42 if confine else spacing*.5)
            nearby=contains_xy(inner,xy[:,0],xy[:,1]) & contains_xy(support,xy[:,0],xy[:,1])
            adjust=np.zeros(len(xy))
            for k in np.flatnonzero(nearby):
                ids=tree.query_ball_point(xy[k],spacing*.95)
                if len(ids)>=10:
                    adjust[k]=np.clip(np.quantile(tops[ids],.05)-.08-y.ravel()[k],-2.,0.)
            mask=(raw[:,0]>=w)&(raw[:,0]<=e)&(raw[:,1]>=n)&(raw[:,1]<=s)
            if mask.any():before[mask]=np.fmax(before[mask],mesh_heights(mesh,raw[mask,:2]))
            if adjust.min()<0:
                # Extra vertices can be present from stair cuts. Interpolate the same post field there.
                from worldblox.terrain import TerrainFaces
                d=TerrainFaces((w,n,e,s),adjust.reshape(y.shape)).height(mesh.vertices[:,[0,2]])
                if node in deltas:
                    d=np.minimum(d,deltas[node])
                deltas[node]=d
                rasters[tile['id']]=np.minimum(rasters.get(tile['id'],y),y+adjust.reshape(y.shape))
            if node in deltas:mesh.vertices[:,1]+=deltas[node]
            if mask.any():after[mask]=np.fmax(after[mask],mesh_heights(mesh,raw[mask,:2]))
        mask=np.isfinite(seat)&np.isfinite(before)&np.isfinite(after)
        z=raw[mask,2]
        stats[fid]=dict(points=int(mask.sum()))
        for label,h in [('before',before[mask]),('candidate',after[mask])]:
            upper=np.maximum(h,seat[mask]);stats[fid][label]=dict(terrain_above_4cm=int((h>seat[mask]+.04).sum()),
                mae_m=float(abs(upper-z).mean()),p90_m=float(np.quantile(abs(upper-z),.9)))
    out.mkdir(parents=True,exist_ok=True)
    for name in ('construction.json','place_tiles.luau','scale-28m.glb','quality.json','cameras.json'):
        shutil.copyfile(src/name,out/name)
    shutil.copytree(src/'terrain',out/'terrain',dirs_exist_ok=True)
    (out/'tiles').mkdir(exist_ok=True)
    def update(raw,node):
        _,geom=scene.graph[node];mesh=scene.geometry[geom].copy()
        mesh.vertices[:,1]+=deltas[node]
        prim,=raw.tree['meshes'][raw.nodes[node]['mesh']]['primitives']
        raw._append_vec3(prim,'POSITION',mesh.vertices)
        if 'NORMAL' in prim['attributes']:raw._append_vec3(prim,'NORMAL',mesh.vertex_normals)
    assembly=RoofAssembly((src/'campus.glb').read_bytes())
    for node in deltas:update(assembly,node)
    assembly.write(out/'campus.glb')
    for t in m['tiles']:
        node=t['id']+'_ground';loc=t['glb']
        if node in deltas:
            tile=RoofAssembly((src/loc).read_bytes());update(tile,node);tile.write(out/loc)
            np.save(out/'terrain'/(t['id']+'.npy'),rasters[t['id']]);t['sha256']=digest(out/loc)
        else:shutil.copyfile(src/loc,out/loc)
    m.update(assembly_sha256=digest(out/'campus.glb'),assembly_bytes=(out/'campus.glb').stat().st_size)
    write_json(out/'manifest.json',m)
    sources=json.loads((src/'sources.json').read_bytes());sources['seating_subgrade']=dict(program_sha256=digest(Path(__file__)),base_sha256=digest(src/'campus.glb'))
    write_json(out/'sources.json',sources)
    verify(out)
    return dict(venues=stats,changed_tiles=sorted(deltas))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','sectors','out','receipt'):p.add_argument(k,type=Path)
    p.add_argument('survey');p.add_argument('--confine',action='store_true');a=p.parse_args()
    write_json(a.receipt,run(a.source,json.loads(a.sectors.read_bytes()),a.out,a.survey,a.confine))
