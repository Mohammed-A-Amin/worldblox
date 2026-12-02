"""Identify the actual mesh surfaces seen above the pool in its fixed walking view."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh


def visible(folder):
    camera = json.loads((folder / "cameras.json").read_text())[0]
    eye = np.array(camera["eye"])
    scene = trimesh.load_scene(folder / "campus.glb", process=False)
    # Camera looks due east. Probe objects 1 to 18 degrees above horizontal.
    angles = [(yaw, pitch) for yaw in range(-30, 31, 3) for pitch in range(1, 19)]
    yaw, pitch = np.radians(angles).T
    rays = np.stack([np.cos(yaw)*np.cos(pitch), np.sin(pitch), np.sin(yaw)*np.cos(pitch)], axis=1)
    nearest = np.full(len(rays), 100.)
    owners = np.full(len(rays), "", dtype=object)
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        offset = transform[:3, 3]
        bounds = mesh.bounds + offset
        if bounds[1,0] < eye[0] or bounds[0,0] > eye[0]+100 or bounds[1,1] < eye[1]:
            continue
        if bounds[1,2] < eye[2]-51 or bounds[0,2] > eye[2]+51:
            continue
        # Vectorize the triangle intersections per ray within the small view volume.
        tri = mesh.triangles + offset
        tri = tri[(tri[:,:,0].max(axis=1) > eye[0]) & (tri[:,:,0].min(axis=1) < eye[0]+100) &
                  (tri[:,:,1].max(axis=1) > eye[1])]
        e1, e2 = tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]
        origin = eye-tri[:,0]
        q = np.cross(origin,e1)
        for i, ray in enumerate(rays):
            h = np.cross(ray,e2)
            det = np.einsum('ij,ij->i',e1,h)
            inv = np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1e-9)
            u = inv*np.einsum('ij,ij->i',origin,h)
            v = inv*(q@ray)
            t = inv*np.einsum('ij,ij->i',e2,q)
            hits = t[(u>=0)&(v>=0)&(u+v<=1)&(t>0)&(t<nearest[i])]
            if len(hits):
                nearest[i] = hits.min()
                owners[i] = node
    return dict(Counter(owners))


if __name__ == "__main__":
    print(json.dumps(visible(Path(sys.argv[1])), indent=2))
