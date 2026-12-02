"""Fit a local surveyed terrace within existing terrain triangles at a mapped discrepancy."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay,cKDTree
from scipy.interpolate import LinearNDInterpolator
from flight import read_ground
import trimesh
import shapely
from shapely.geometry import Point

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.survey import prepare_survey


def refine(mesh,centers,survey,radius,strata,break_fit,raw,*,protected=None,subdivisions=None,lock_triangles=False):
    vertices=mesh.vertices.tolist()
    original=np.array(vertices)
    xz=original[:,[0,2]]
    d=np.min(np.linalg.norm(xz[:,None]-centers,axis=2),axis=1)
    selected=np.where((mesh.face_normals[:,1]>.01)&(d[mesh.faces].min(1)<radius))[0]
    selected_set=set(selected)
    allowed_edges={tuple(edge) for pair,edge in zip(mesh.face_adjacency,mesh.face_adjacency_edges)
                   if pair[0] in selected_set and pair[1] in selected_set}
    blocked=set(mesh.faces[np.setdiff1d(np.arange(len(mesh.faces)),selected)].ravel())

    faces=mesh.faces[[i not in selected_set for i in range(len(mesh.faces))]].tolist()
    lookup={tuple(p.round(7)):i for i,p in enumerate(original)}
    used=set()
    uv=list(mesh.visual.uv)
    for fi in selected:
        ids=mesh.faces[fi];tri=original[ids]
        # Within each original triangle preserve edge endpoints. Refine shared edges
        # only if both owners participate, to avoid inserting T-junctions.
        weights=[[1.,0,0],[0,1.,0],[0,0,1.]]
        divisions=subdivisions or (10 if break_fit or raw is not None else 5)
        for a in range(divisions+1):
            for b in range(divisions+1-a):
                c=divisions-a-b
                if max(a,b,c)==divisions:continue
                w=np.array([a,b,c])/divisions
                if min(w)==0 and tuple(sorted(ids[w>0])) not in allowed_edges:
                    continue
                weights.append(w)
        weights=np.array(weights)
        positions=weights@tri
        indexes=[]
        for w,p in zip(weights,positions):
            k=tuple(p.round(7))
            if k not in lookup:
                lookup[k]=len(vertices);vertices.append(p);uv.append(w@mesh.visual.uv[ids])
            indexes.append(lookup[k])
        used.update(indexes)
        for f in Delaunay(weights[:,1:]).simplices:
            faces.append([indexes[i] for i in f])
    vertices=np.array(vertices)
    if lock_triangles and protected is not None:
        # An unchanged sample at a path vertex cannot constrain the interior of a
        # sloping triangle. Preserve all three heights wherever its footprint meets a route.
        added=np.array(faces[len(mesh.faces)-len(selected):])
        footprints=shapely.polygons(vertices[added][:,:,[0,2]])
        blocked.update(added[shapely.intersects(footprints,protected)].ravel())
    idx=np.array(sorted(used-blocked))
    if not len(idx):
        return mesh.copy()
    xy=vertices[idx][:,[0,2]]
    dist=np.linalg.norm(xy[:,None]-centers,axis=2).min(1)
    strength=np.clip((radius-dist)/(radius*.45),0,1)
    strength=strength**2*(3-2*strength)
    if protected is not None:
        strength*=np.clip((shapely.distance(shapely.points(xy),protected)-.4)/1.2,0,1)
    obs,values=survey.ground_observations((xy[:,0].min()-3,xy[:,1].min()-3,xy[:,0].max()+3,xy[:,1].max()+3))
    ok=np.isfinite(values)
    tree=cKDTree(obs[ok]);near,neighbors=tree.query(xy,k=8)
    offsets=obs[ok][neighbors]-xy[:,None]
    heights=values[ok][neighbors]
    if raw is not None:
        raw_top=LinearNDInterpolator(raw[:,:2],raw[:,2])(xy)
        distance=cKDTree(raw[:,:2]).query(xy)[0]
    for i,owner in enumerate(idx):
        if raw is not None and np.isfinite(raw_top[i]) and distance[i]<.75:
            vertices[owner,1]+=strength[i]*(raw_top[i]-vertices[owner,1])
            continue
        if not strength[i] or near[i,0]>1.4:continue
        design=np.c_[offsets[i],np.ones(8)]
        weight=np.exp(-.5*(near[i]/1.05)**2)
        fit=np.linalg.lstsq(design*weight[:,None],heights[i]*weight,rcond=None)[0]
        residual=np.sqrt(np.average((design@fit-heights[i])**2,weights=weight))
        if strata and residual>.20 and near[i,0]<.85:
            # At a steep break, estimate the shelf from nearby returns consistent
            # with the closest observation. Require independent neighbouring cells.
            group=abs(heights[i]-heights[i,0])<.25
            if group.sum()>=3:
                fit[2]=np.average(heights[i,group],weights=weight[group])
                residual=np.std(heights[i,group])
        if break_fit and np.ptp(heights[i])>1.5 and near[i,0]<1.1:
            # A cell may average the top and toe of a retaining break. Infer the
            # two supported levels, then blend by distance to the stable cells.
            low=heights[i]<heights[i].min()+.35
            high=heights[i]>heights[i].max()-.35
            if low.sum()>=2 and high.sum()>=2:
                balance=(near[i,low].min()-near[i,high].min())/.23
                fraction=1/(1+np.exp(-balance))
                fit[2]=(1-fraction)*np.median(heights[i,low])+fraction*np.median(heights[i,high])
                residual=0
            elif residual>.20:
                weights=1/np.maximum(.15,near[i])**3
                fit[2]=np.average(heights[i],weights=weights)
                residual=0
        if residual<=.20:
            vertices[owner,1]+=strength[i]*(fit[2]-vertices[owner,1])
    output=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    output.visual=trimesh.visual.TextureVisuals(uv=np.array(uv),material=mesh.visual.material)
    return output


def trial(base,contacts,out,radius,strata,break_fit,raw_flight):
    m=json.loads((base/"manifest.json").read_bytes())
    g=Grid(m["bounds_wsen"]);survey=prepare_survey(g,Path(".cache/worldblox"))
    records=json.loads(contacts.read_bytes())
    report=json.loads((base/"bench-foot-grade.json").read_bytes())
    # Use the two seats with all-corner measured gaps over 45 cm on at least one leg.
    ids={r["ids"][0] for r in report["audited"] if min(r["gap_m"])>.45}
    centers=np.array([r["xy"] for r in records if r["ids"][0] in ids])
    tile,=[t for t in g.tiles() if np.all([t.polygon.contains(Point(p)) for p in centers])]
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    node=tile.key+"_ground";pose,key=scene.graph[node]
    offset=np.array(m["assembled_origin_east_up_south_m"])+pose[:3,3]
    ground=scene.geometry[key].copy();ground.apply_translation(offset)
    bounds=(*centers.min(0)-radius-4,*centers.max(0)+radius+4)
    raw=read_ground(g,bounds,"CA_AlamedaCo_3_2021") if raw_flight else None
    candidate=refine(ground,centers,survey,radius,strata,break_fit,raw)
    lo,hi=centers.min(0)-radius,centers.max(0)+radius
    x,z=np.meshgrid(np.arange(np.floor(lo[0])+.5,hi[0],1),np.arange(np.floor(lo[1])+.5,hi[1],1))
    xy=np.c_[x.ravel(),z.ravel()]
    inside=np.linalg.norm(xy[:,None]-centers,axis=2).min(1)<radius
    older=survey.reference_ground(*xy.T)
    truth=survey.observed_ground(*xy.T)
    y=np.array([mesh_heights(s,xy) for s in (ground,candidate)])
    results={}
    for name,ref in [('primary',truth),('older',older)]:
        mask=inside&np.isfinite(ref)&np.isfinite(y).all(0)
        error=abs(y[:,mask]-ref[mask])
        results[name]=dict(n=int(mask.sum()),mae=error.mean(1).tolist(),p90=np.quantile(error,.9,axis=1).tolist())
    results.update(ids=sorted(ids),faces=[len(ground.faces),len(candidate.faces)],
                   centers=[mesh_heights(s,centers).tolist() for s in (ground,candidate)],
                   older_centers=[float(h) if np.isfinite(h) else None for h in survey.reference_ground(*centers.T)],primary_centers=survey.observed_ground(*centers.T).tolist())
    out.mkdir(exist_ok=True,parents=True)
    candidate.apply_translation(-offset)
    candidate.export(out/"terrain.glb")
    (out/"grade.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("base","contacts","out"):p.add_argument(arg,type=Path)
    p.add_argument("--radius",type=float,default=7)
    p.add_argument("--strata",action="store_true")
    p.add_argument("--break-fit",action="store_true")
    p.add_argument("--raw-flight",action="store_true")
    trial(**vars(p.parse_args()))
