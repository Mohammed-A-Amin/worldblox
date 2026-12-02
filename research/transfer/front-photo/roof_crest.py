"""Recover a repeated parapet ornament from projected survey echoes and sky-edge profiles."""
import argparse
from hashlib import sha1
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import trimesh

from package import RoofAssembly,append_mesh,digest,frame,linear_colors,mesh_heights,verify,write_json
from valley import runs


def silhouette(photo, registration):
    if sha1(photo.read_bytes()).hexdigest()!=registration["photo_sha1"]:
        raise ValueError("Image does not match the facade registration")
    scale=3
    rgb=np.asarray(Image.open(photo).convert("RGB").resize((882*scale,700*scale)),int)
    sky=(rgb[:,:,2]-rgb[:,:,0]>30)&(rgb[:,:,2]>160)
    profiles=[]
    centers=[]
    for span in runs(~sky[139*scale]):
        width=len(span)/scale
        if not 6<width<18:
            continue
        cx=round(span.mean())
        if cx<15*scale or cx>sky.shape[1]-15*scale:
            continue
        heights=[]
        for row in range(130*scale,148*scale):
            slices=runs(~sky[row,cx-15*scale:cx+15*scale+1])
            mid=[s for s in slices if s[0]<=15*scale<=s[-1]]
            if mid and len(mid[0])<22*scale:
                heights.append((row,len(mid[0])/scale))
        if len(heights)<16:
            continue
        rows,widths=np.array(heights).T
        fractions=np.linspace(0,1,9)
        sampled=np.interp(rows[0]+fractions*(rows[-1]-rows[0]),rows,widths)
        profiles.append([rows[0]/scale,rows[-1]/scale,*sampled])
        centers.append(cx/scale)
    if len(profiles)<4:
        raise ValueError("Insufficient unobstructed repeated silhouettes")
    return np.array(centers),np.median(profiles,axis=0)


def clusters(data, pitch, strip_id=None):
    s,z,n=[data[k] for k in ("st","z","side")]
    mask=(n>1.3)&(n<2.45)&(z>96.50)&(z<96.80)
    if strip_id is not None:
        mask &= data["src"]==strip_id
    ids=np.where(mask)[0]
    ids=ids[np.argsort(s[ids])]
    groups=np.split(ids,np.where(np.diff(s[ids])>.55)[0]+1)
    groups=[g for g in groups if len(g)>=3 and np.ptp(s[g])<.9]
    chains=[]
    for g in groups:
        if chains and abs(np.median(s[g])-np.median(s[chains[-1][-1]])-pitch)<.30:
            chains[-1].append(g)
        else:
            chains.append([g])
    return max(chains,key=len)


def body_at(x,n,z_top,z_ground,h,widths,depth):
    # Elliptical horizontal sections interpolate the observed frontal outline.
    # Airborne returns constrain base depth; the unseen back profile is approximate.
    z_base=z_top-h
    layers=[(min(z_ground-.035,z_base-.035),widths[-1]),*zip(np.linspace(z_base,z_top,len(widths)),widths[::-1])]
    theta=np.arange(16)*2*np.pi/16
    vertices=[]
    for z,w in layers:
        vertices.extend(np.c_[x+w/2*np.cos(theta),n+(depth/2)*(w/widths[-1])*np.sin(theta),np.full(16,z)])
    faces=[]
    for layer in range(len(layers)-1):
        for a in range(16):
            b=(a+1)%16
            i=layer*16
            faces.extend([[i+a,i+b,i+b+16],[i+a,i+b+16,i+a+16]])
    last=(len(layers)-1)*16
    for j in range(1,15):
        faces.extend([[0,j+1,j],[last,last+j,last+j+1]])
    mesh=trimesh.Trimesh(vertices,faces,process=False)
    if not mesh.is_volume:
        raise ValueError("Invalid parapet ornament")
    mesh.visual.vertex_colors=linear_colors([[171,164,145,255]])[0]
    return mesh


def upward(mesh):
    out=mesh.copy()
    out.apply_transform([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]])
    return out


def grade(shell,ornaments,data,centers):
    s,n,z=[data[k] for k in ("st","side","z")]
    span=(s>min(centers)-.6)&(s<max(centers)+.6)&(n>1.3)&(n<2.45)&(z>95.6)&(z<96.9)
    report={}
    for label,mask in (("high",span&(z>96.5)),("surround",span&(z<=96.5))):
        xy=np.c_[s[mask],-n[mask]]
        old=mesh_heights(upward(shell),xy)
        new=np.fmax(old,mesh_heights(upward(ornaments),xy))
        valid=np.isfinite(old)&np.isfinite(new)
        if valid.any():
            errors=[abs(a[valid]-z[mask][valid]) for a in (old,new)]
            report[label]=dict(samples=int(valid.sum()),mae_m=[e.mean() for e in errors],
                               improved=int(sum(errors[1]<errors[0]-.01)),worse=int(sum(errors[1]>errors[0]+.01)))
    return report


def run(base,photo,registration,prefix,out):
    survey=json.loads(registration.read_bytes())
    primary,older=[np.load(f"{prefix}-{i}-19.npz") for i in (0,1)]
    px,profile=silhouette(photo,survey)
    m,q,sources=[json.loads((base/(file+".json")).read_bytes()) for file in ("manifest","quality","sources")]
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    host,=[name for name in scene.graph.nodes_geometry if "_"+survey["feature"]+"_" in name and name.endswith("_building")]
    t,k=scene.graph[host]
    local=frame(primary)@trimesh.transformations.translation_matrix(m["assembled_origin_east_up_south_m"])@t
    shell=scene.geometry[k].copy()
    shell.apply_transform(local)
    roof=upward(shell)
    groups=clusters(primary,survey["measured_crest_pitch_m"])
    s,n,z=[primary[k] for k in ("st","side","z")]
    heights=(profile[1]-profile[0])*survey["y_m_per_pixel"]
    widths=profile[2:]*survey["x_m_per_pixel"]
    shells=[]
    centers=[]
    normals=[]
    for g in groups:
        x,depth=np.median(s[g]),np.median(n[g])
        near=(abs(s-x)<widths[-1]/2)&(abs(n-depth)<.55)&(z>96.20)&(z<96.8)
        thickness=np.ptp(np.quantile(n[near],[.05,.95]))
        support=mesh_heights(roof,np.array([[x+dx,-depth+dn] for dx in [-.25,0,.25] for dn in [-.15,0,.15]]))
        if not np.isfinite(support).all() or thickness<.1:
            continue
        shells.append(body_at(x,depth,np.quantile(z[g],.95),min(support),heights,widths,thickness))
        centers.append(x)
        normals.append(depth)
    combined=trimesh.util.concatenate(shells)
    probes=np.c_[centers,-np.array(normals)]
    expected=mesh_heights(upward(combined),probes)
    predicted=survey["canopy_center_station_m"]+(px-430)*survey["x_m_per_pixel"]
    report=dict(ornaments=len(shells),sky_profiles=len(px),median_profile=profile.tolist(),stations=centers,
                photo_station_median_abs_discrepancy_m=float(np.median(np.min(abs(predicted[:,None]-centers),axis=1))),
                primary=grade(shell,combined,primary,centers),older=grade(shell,combined,older,centers))
    combined.apply_transform(np.linalg.inv(local))
    tile,=[r for r in m["tiles"] if host.startswith(r["id"]+"_")]
    name=tile["id"]+"_parapet_ornaments"
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log"))
    for path in (out/tile["glb"],out/"campus.glb"):
        raw=RoofAssembly(path.read_bytes())
        append_mesh(raw,name,combined,host)
        raw.write(path)
        read=trimesh.load_scene(path,process=False)
        solid=read.geometry[read.graph[name][1]].copy()
        solid.apply_transform(local)
        np.testing.assert_allclose(mesh_heights(upward(solid),probes),expected,rtol=0,atol=.0002)
    faces=len(combined.faces)
    tile.update(sha256=digest(out/tile["glb"]),triangles=tile["triangles"]+faces,meshes=tile["meshes"]+1)
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    q["triangles"]+=faces
    q["mesh_count"]+=1
    q["largest_mesh_triangles"]=max(faces,q["largest_mesh_triangles"])
    sources["roof_crest"]=dict(photo=sources["registered_bays"]["photo"],author="Daniel L. Lu (dllu)",
        license="https://creativecommons.org/licenses/by-sa/4.0/",changes="Median sky outline converted to surveyed roof ornaments.",
        priors="Elliptical depth profile and color are approximate.",grade=report)
    for file,obj in (("manifest",m),("quality",q),("sources",sources),("roof-crest-grade",report)):
        write_json(out/(file+".json"),obj)
    verify(out)
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","photo","registration","prefix","out"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
