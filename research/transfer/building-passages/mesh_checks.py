import numpy as np
import trimesh

def world_meshes(folder):
    scene = trimesh.load(folder/"campus.glb",process=False)
    result = {}
    for name in scene.graph.nodes_geometry:
        matrix,key = scene.graph[name]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(matrix)
        result[name] = mesh
    return result

def occupied(meshes, xyz):
    mask = np.zeros(len(xyz),bool)
    for name,mesh in meshes.items():
        if not name.endswith("_building"):
            continue
        ix = np.flatnonzero(np.all((xyz>=mesh.bounds[0]) & (xyz<=mesh.bounds[1]),axis=1))
        if len(ix):
            # Restore shared vertices split at source colors during glTF export.
            mesh.merge_vertices(merge_norm=True,merge_tex=True)
            mask[ix] |= mesh.contains(xyz[ix])
    return mask

