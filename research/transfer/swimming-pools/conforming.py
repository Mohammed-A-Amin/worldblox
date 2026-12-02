"""Refine shared roof edges at elevation jumps supported by native planes and survey returns."""
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from worldblox.experiment import mesh_heights


def conforming(baseline, guide, survey, poly, evidence):
    model = baseline.copy()
    model.merge_vertices(merge_tex=True, merge_norm=True)
    vertices = model.vertices.copy()
    top = model.face_normals[:,1] > 1e-7
    roof = model.faces[top]
    edges = np.unique(np.sort(np.stack([roof, np.roll(roof,-1,axis=1)],axis=-1).reshape(-1,2)),axis=0)
    xy, observed = survey.surface_observations(poly.bounds)
    a = mesh_heights(model,xy)
    b = mesh_heights(guide,xy)
    valid = np.isfinite(a+b+observed)
    tree = cKDTree(xy[valid])
    gain = np.abs(a[valid]-observed[valid])-np.abs(b[valid]-observed[valid])

    def heights(points, fallback):
        raw = mesh_heights(guide,points)
        if evidence:
            distances, idx = tree.query(points,k=8)
            weights = np.exp(-.5*(distances/1.5)**2)
            support = weights.sum(axis=1)
            improvement = (gain[idx]*weights).sum(axis=1)/np.maximum(support,1e-9)
            raw[(support < .6) | (improvement < -.10)] = np.nan
        return np.where(np.isfinite(raw),raw,fallback)

    roof_ids = np.unique(roof)
    vertices[roof_ids,1] = heights(vertices[roof_ids][:,[0,2]],vertices[roof_ids,1])
    fractions = np.linspace(0,1,17)
    endpoints = model.vertices[edges]
    lines = endpoints[:,0,None,:]*(1-fractions[:,None])+endpoints[:,1,None,:]*fractions[:,None]
    profiles = heights(lines[:,:,[0,2]].reshape(-1,2),lines[:,:,1].ravel()).reshape(lines.shape[:2])
    new_vertices = list(vertices)
    split = {}
    for edge,line,h in zip(edges,lines,profiles):
        jumps = np.flatnonzero(abs(np.diff(h)) > 1.)
        if not len(jumps):
            continue
        samples = np.unique(np.r_[jumps,jumps+1])
        samples = samples[(samples>0)&(samples<len(h)-1)]
        ids=[]
        for j in samples:
            pt=line[j].copy()
            pt[1]=h[j]
            ids.append(len(new_vertices))
            new_vertices.append(pt)
        split[tuple(edge)] = ids

    centers = model.triangles_center.copy()
    centers[top,1] = heights(centers[top][:,[0,2]],centers[top,1])
    faces=[]
    for i,face in enumerate(model.faces):
        ring=[]
        for start,end in zip(face,np.roll(face,-1)):
            ring.append(start)
            ids=split.get((min(start,end),max(start,end)),[])
            ring.extend(ids if start<end else reversed(ids))
        if len(ring)==3:
            faces.append(face)
            continue
        center=len(new_vertices)
        if not top[i]:
            centers[i]=np.mean(np.array([new_vertices[j] for j in ring]),axis=0)
        new_vertices.append(centers[i])
        faces.extend((start,end,center) for start,end in zip(ring,ring[1:]+ring[:1]))
    return trimesh.Trimesh(new_vertices,faces,process=False)
