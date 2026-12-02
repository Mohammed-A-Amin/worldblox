"""Install reconstructed patches by tile and score the reopened result on held returns."""
import json
from pathlib import Path
import shutil
from hashlib import sha256

import numpy as np
import trimesh
from grade_projection_transfer import top
from li_ka_members import RoofAssembly,append_mesh
from worldblox.export import linear_colors
from worldblox.verify import verify
from worldblox.survey import prepare_survey
from part_roof_heights import FLIGHTS,Grid,mesh_heights


def shell(v,faces):
    # Coordinates in the cache are east, south, elevation. GLB uses east, elevation, south.
    f=faces.copy()
    tri=v[f];reversed_faces=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]<0
    f[reversed_faces]=f[reversed_faces,::-1]
    # At a pinched hole, two boundary loops share a vertical extrusion edge.
    # Drop the incident fan before closing the surface; keep the hole open.
    while len(f):
        edge=f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
        _,first,counts=np.unique(np.sort(edge,axis=1),axis=0,return_index=True,return_counts=True)
        boundary=edge[first[counts==1]]
        degree=np.bincount(boundary.ravel(),minlength=len(v))
        pinched=np.flatnonzero(degree>2)
        if not len(pinched):break
        f=f[~np.isin(f,pinched).any(axis=1)]
    if not len(f):raise ValueError('No supported surface after boundary repair')
    a,b=edge[first[counts==1]].T
    n=len(v)
    all_f=np.vstack([f,f[:,::-1]+n,np.stack([b,a,a+n],axis=1),np.stack([b,a+n,b+n],axis=1)])
    verts=np.vstack([v,v-[0,0,.10]])
    mesh=trimesh.Trimesh(verts[:,[0,2,1]],all_f[:,::-1],process=False)
    if not mesh.is_volume or not mesh.is_winding_consistent or not mesh.is_watertight:
        raise ValueError('Non-solid patch')
    return mesh


def run(base,out,*,screen=False,spectral=False,root=Path('build/wall-projection-transfer'),rows=None):
    if rows is None:
        rows=json.loads(Path('research/transfer/entrance-relief/projection-patches.json').read_bytes())
    m=json.loads((base/'manifest.json').read_bytes())
    quality=json.loads((base/'quality.json').read_bytes())
    survey=prepare_survey(Grid(m['bounds_wsen']),Path('.cache/worldblox'),source='alameda')
    shutil.copytree(base,out,ignore=shutil.ignore_patterns('*.png','*.jpg','*.npz','verification.json'))
    assembly=RoofAssembly((base/'campus.glb').read_bytes())
    for tile in m['tiles']:
        group=[r for r in rows if r['owner']==tile['id']]
        if not group:continue
        path=out/tile['glb'];raw=RoofAssembly(path.read_bytes())
        off=np.array(m['assembled_origin_east_up_south_m'])+tile['translation_in_assembled_m']
        old=trimesh.load_scene(path,process=False)
        samples=[]
        installed=[]
        for r in group:
            geo=np.load(root/(r['key']+'.npz'));v=geo['vertices'];mesh=shell(v,geo['faces'])
            if screen:
                obs=np.load(root/(r['id']+'-'+FLIGHTS[0]+'.npz'))['points']
                lo,hi=mesh.bounds[:,[0,2]]
                obs=obs[((obs[:,:2]>=lo)&(obs[:,:2]<=hi)).all(axis=1)]
                h=mesh_heights(mesh,obs[:,:2]);valid=np.isfinite(h);obs=obs[valid];h=h[valid]
                strong=0
                for strip in np.unique(obs[:,5]):
                    mask=obs[:,5]==strip
                    if mask.sum()>=12 and np.mean(abs(h[mask]-obs[mask,2])<=.3)>=.9:
                        strong+=1
                gain=np.nanmedian(h-top(old,obs[:,:2],off))
                r.update(strong_strips=strong,primary_median_top_gain_m=float(gain))
                rgb=survey.color(*v[:,:2].T).astype(float);red=rgb[:,0]
                nir=survey.nir(*v[:,:2].T).astype(float)
                low=((nir-red)/np.maximum(nir+red,1)<.08)&(rgb.mean(axis=1)>45)
                r['low_ndvi_well_lit_fraction']=float(low.mean())
                if strong<2 or gain<2 or (spectral and low.mean()<.5):
                    r['installed']=False
                    continue
            r['installed']=True
            installed.append(r)
            pts=np.load(root/(r['id']+'-'+FLIGHTS[1]+'.npz'))['points']
            # Grade all independent returns where the actual reconstructed top has support.
            xy=pts[:,:2];lo,hi=mesh.bounds[:,[0,2]];pts=pts[((xy>=lo)&(xy<=hi)).all(axis=1)]
            surface=mesh_heights(mesh,pts[:,:2]);pts=pts[np.isfinite(surface)]
            samples.append(pts)
            mesh.visual.vertex_colors=linear_colors(np.column_stack([survey.color(mesh.vertices[:,0],mesh.vertices[:,2]),np.full(len(mesh.vertices),255)]).astype('uint8'))
            mesh.apply_translation(-off);name=tile['id']+'_'+r['key']
            for target in [raw,assembly]:append_mesh(target,name,mesh,tile['id']+'_ground')
            tile['meshes']+=1;tile['triangles']+=len(mesh.faces)
            quality['mesh_count']+=1;quality['triangles']+=len(mesh.faces)
            quality['largest_mesh_triangles']=max(quality['largest_mesh_triangles'],len(mesh.faces))
            feat=next(x for x in m['features'] if x['id']==r['id'])
            feat['pieces'][0].setdefault('surveyed_exterior_surfaces',[]).append(dict(node=name,source=FLIGHTS[0],thickness_assumed_m=.10))
        if not installed:continue
        raw.write(path);tile['sha256']=sha256(path.read_bytes()).hexdigest()
        updated=trimesh.load_scene(path,process=False)
        for r,pts in zip(installed,samples):
            if not len(pts):continue
            for label,scene in [('before',old),('after',updated)]:
                error=abs(top(scene,pts[:,:2],off)-pts[:,2])
                r[label]=dict(n=len(pts),hits=int((error<=.25).sum()),median=float(np.nanmedian(error)),mae=float(np.nanmean(error)))
    assembly.write(out/'campus.glb');campus=out/'campus.glb'
    m.update(assembly_sha256=sha256(campus.read_bytes()).hexdigest(),assembly_bytes=campus.stat().st_size)
    (out/'manifest.json').write_text(json.dumps(m,indent=2));(out/'quality.json').write_text(json.dumps(quality,indent=2))
    verify(out)
    return rows


if __name__=='__main__':
    import sys
    spectral='--spectral' in sys.argv
    screen='--screen' in sys.argv or spectral
    out=Path('build/campus-screened-projections' if screen else 'build/campus-surveyed-projections')
    if spectral:out=Path('build/campus-spectral-projections')
    print(json.dumps(run(Path('build/oxford-surveyed-ledge'),out,screen=screen,spectral=spectral),indent=2))
