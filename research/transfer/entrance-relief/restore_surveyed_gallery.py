"""Apply the measured gallery cut directly to the current textured building shell."""
import json
import shutil
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import trimesh

from magnes_eave import RoofAssembly
from worldblox.verify import verify

sys.path.append(str(Path(__file__).resolve().parents[1]/'mapped-colonnades'))
from colonnade import carve


def replace_mesh(raw,node,points,texcoords,faces):
    prim,=raw.tree['meshes'][raw.nodes[node]['mesh']]['primitives']
    assert set(prim['attributes'])=={'POSITION','TEXCOORD_0'}
    raw._append_vec3(prim,'POSITION',points)
    for key,values,destination,kind,component,target in [
        ('TEXCOORD_0',texcoords.astype('<f4'),prim['attributes'],'VEC2',5126,34962),
        ('indices',faces.astype('<u4').ravel(),prim,'SCALAR',5125,34963)]:
        view=dict(buffer=0,byteOffset=len(raw.binary),byteLength=values.nbytes,target=target)
        raw.binary.extend(values.tobytes());raw.tree['bufferViews'].append(view)
        destination[key]=len(raw.tree['accessors'])
        raw.tree['accessors'].append(dict(bufferView=len(raw.tree['bufferViews'])-1,componentType=component,count=len(values),type=kind))


def main():
    base=Path('build/campus-foothill-unified');out=Path('build/campus-rsf-gallery')
    historical=json.loads(Path('build/berkeley-gallery-floor/manifest.json').read_bytes())
    fid='w24025442'
    profile=next(f for f in historical['features'] if f['id']==fid)['pieces'][0]['mapped_colonnade']
    result = package_shell(base,out,fid,'mapped_colonnade',profile,lambda shell: carve(shell,profile))
    result['profile_source'] = 'build/berkeley-gallery-floor'
    return result


def package_shell(base,out,fid,method,profile,reconstruct):
    manifest=json.loads((base/'manifest.json').read_bytes())
    feature=next(f for f in manifest['features'] if f['id']==fid)
    tile=next(t for t in manifest['tiles'] if t['id']==feature['owner'])
    node=tile['id']+'_'+fid+'_0_0_0_building'
    scene=trimesh.load_scene(base/tile['glb'],process=False);transform,key=scene.graph[node]
    original=scene.geometry[key]
    off=np.array(manifest['assembled_origin_east_up_south_m'])+tile['translation_in_assembled_m']+transform[:3,3]
    # The original atlas maps roofs affinely in east/south, with a constant swatch for walls.
    uv=original.visual.uv.copy()
    roof=(original.face_normals[:,1]>1e-8) & (np.ptp(uv[original.faces],axis=1).max(axis=1)>1e-9)
    def design(v):return np.column_stack((v[:,[0,2]],np.ones(len(v))))
    roof_ids=np.unique(original.faces[roof])
    fit=np.linalg.lstsq(design(original.vertices[roof_ids]),uv[roof_ids],rcond=None)[0]
    residual=np.max(abs(design(original.vertices[roof_ids])@fit-uv[roof_ids]))
    if residual>1e-4:raise ValueError(f'Non-affine roof atlas: {residual}')
    wall_uv,count=np.unique(uv[original.faces[~roof].ravel()],axis=0,return_counts=True)
    swatch=wall_uv[np.argmax(count)]
    work=trimesh.Trimesh(original.vertices+off,original.faces,process=True)
    assert work.is_volume
    changed=reconstruct(work)
    # Preserve projected UVs on original roof surfaces. New gallery floors and ceilings use the wall swatch.
    centers=changed.triangles_center
    # Face indices of the unmerged source retain roof/floor atlas membership.
    _,dist,nearest=original.nearest.on_surface(centers-off)
    roof=(changed.face_normals[:,1]>1e-8)&(dist<.002)&roof[nearest]
    positions=changed.vertices[changed.faces].reshape(-1,3)-off
    texcoords=np.tile(swatch,(len(positions),1));mask=np.repeat(roof,3)
    texcoords[mask]=design(positions[mask])@fit
    texcoords[:,1]=1-texcoords[:,1]
    packed=np.column_stack([positions.astype('f4'),texcoords.astype('f4')])
    verts,inv=np.unique(packed,axis=0,return_inverse=True)
    faces=inv.reshape(-1,3)
    # Boolean intersections can collapse to a line at the exported precision.
    # Remove only exactly zero-area triangles, using the final float32 positions.
    triangles=verts[faces,:3].astype('f8')
    area_vector=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    nonzero=np.any(area_vector!=0,axis=1)
    collapsed=int((~nonzero).sum())
    faces=faces[nonzero]
    delta=len(faces)-len(original.faces)
    shutil.copytree(base,out,ignore=shutil.ignore_patterns('*.png','*.jpg','*.npz','verification.json'))
    for path in (out/tile['glb'],out/'campus.glb'):
        raw=RoofAssembly(path.read_bytes());replace_mesh(raw,node,verts[:,:3],verts[:,3:],faces);raw.write(path)
    tile.update(sha256=sha256((out/tile['glb']).read_bytes()).hexdigest(),triangles=tile['triangles']+delta)
    feature['pieces'][0][method]=profile
    campus=out/'campus.glb';manifest.update(assembly_sha256=sha256(campus.read_bytes()).hexdigest(),assembly_bytes=campus.stat().st_size)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    quality=json.loads((out/'quality.json').read_bytes());quality['triangles']+=delta
    quality['largest_mesh_triangles']=max(len(faces),quality['largest_mesh_triangles'])
    (out/'quality.json').write_text(json.dumps(quality,indent=2))
    verify(out)
    return dict(node=node,collapsed_triangles=collapsed,prior_faces=len(original.faces),gallery_faces=len(faces),max_retained_roof_uv_fit_error=residual,method=method)


if __name__=='__main__':print(json.dumps(main(),indent=2))
