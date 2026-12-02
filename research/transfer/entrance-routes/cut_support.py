"""Read the emitted terrain surface, including pockets cut by adjacent stairs."""
import json
import numpy as np
import trimesh
from worldblox.experiment import mesh_heights


class CutSupport:
    def __init__(self, folder):
        self.scene=trimesh.load(folder/'campus.glb',process=False)
        self.origin=json.loads((folder/'manifest.json').read_bytes())['assembled_origin_east_up_south_m']
        self.tiles=[]
        for node in self.scene.graph.nodes_geometry:
            if node.endswith('_ground'):
                tr,key=self.scene.graph[node]
                mesh=self.scene.geometry[key].copy()
                mesh.apply_transform(tr);mesh.apply_translation(self.origin)
                self.tiles.append(mesh)

    def minimum(self, xy):
        heights=[]
        for mesh in self.tiles:
            lo,hi=mesh.bounds[:,[0,2]]
            if ((xy.max(axis=0)<lo)|(xy.min(axis=0)>hi)).any():continue
            # Restrict to overlapping faces before vertical intersections.
            tri=mesh.triangles[:,:,[0,2]]
            near=((tri.max(axis=1)>=xy.min(axis=0))&(tri.min(axis=1)<=xy.max(axis=0))).all(axis=1)
            if near.any():
                local=trimesh.Trimesh(vertices=mesh.vertices,faces=mesh.faces[near],process=False)
                values=mesh_heights(local,xy)
                heights.extend(values[np.isfinite(values)])
        return min(heights) if heights else None
