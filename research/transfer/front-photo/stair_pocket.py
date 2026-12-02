"""Cut space occupied by measured treads out of the intersecting landscape solids."""
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from worldblox.experiment import mesh_heights


def localized_difference(mesh, tool):
    """Keep disconnected scenery away from the stair in its original coordinates."""
    parts=[]
    changed=False
    low,high=tool.bounds
    for part in mesh.split(only_watertight=False):
        if np.any(part.bounds[1]<low) or np.any(part.bounds[0]>high):
            parts.append(part)
            continue
        overlap=trimesh.boolean.intersection([part,tool],engine="manifold")
        if overlap.volume < 1e-7:
            parts.append(part)
            continue
        changed=True
        cut=trimesh.boolean.difference([part,tool],engine="manifold")
        nearest=cKDTree(part.vertices)
        distance,idx=nearest.query(cut.vertices)
        keep=distance<.0001
        cut.vertices[keep]=part.vertices[idx[keep]]
        parts.append(cut)
    return trimesh.util.concatenate(parts) if changed else None


def replacements(scene, flight, origin, tile, localized=False):
    cutters=[]
    probes=[]
    for part in flight.split(only_watertight=False):
        low,top=part.bounds[:,1]
        cutter=part.copy()
        # Extend each connected solid upward; the lower face stays inside its tread.
        upper=cutter.vertices[:,1]>low+.05
        cutter.vertices[upper,1]=flight.bounds[1,1]+2
        cutter.vertices[~upper,1]=top-.085
        cutters.append(cutter)
        probes.append(part.centroid[[0,2]])
    tool=trimesh.boolean.union(cutters,engine="manifold")
    changes={}
    for node in scene.graph.nodes_geometry:
        if not node.startswith(tile) or not (node.endswith("_ground") or "_grass_" in node or "_asphalt_" in node):
            continue
        pose,key=scene.graph[node]
        mesh=scene.geometry[key].copy()
        frame=trimesh.transformations.translation_matrix(origin)@pose
        mesh.apply_transform(frame)
        bound=mesh.bounds[:,[0,2]]
        if not np.any(np.all((probes>=bound[0])&(probes<=bound[1]),axis=1)):
            continue
        if not np.any(np.isfinite(mesh_heights(mesh,np.asarray(probes)))):
            continue
        mesh.merge_vertices()
        if localized:
            after=localized_difference(mesh,tool)
            if after is None:
                continue
        else:
            after=trimesh.boolean.difference([mesh,tool],engine="manifold")
        if not after.is_volume:
            raise ValueError(f"Invalid stair pocket in {node}")
        if mesh.visual.kind=="texture":
            def design(vertices):
                return np.c_[vertices[:,[0,2]],np.ones(len(vertices))]
            mapping=np.linalg.lstsq(design(mesh.vertices),mesh.visual.uv,rcond=None)[0]
            np.testing.assert_allclose(design(mesh.vertices)@mapping,mesh.visual.uv,atol=1e-5)
            after.metadata["uv"]=design(after.vertices)@mapping
        else:
            after.visual.vertex_colors=mesh.visual.vertex_colors[cKDTree(mesh.vertices).query(after.vertices)[1]]
        after.apply_transform(np.linalg.inv(frame))
        changes[node]=after
    return changes
