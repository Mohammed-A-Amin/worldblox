"""Register painted sports-field and grass surfaces to their tile's aerial photograph."""

import numpy as np
from trimesh.visual.texture import TextureVisuals


def apply_groundcover(mesh, tile, terrain, material, survey):
    if (
        material != "grass"
        or "naip" not in survey.provenance
        or terrain.visual.kind != "texture"
    ):
        return mesh
    west, north, east, south = tile.bounds
    x, z = mesh.vertices[:, 0], mesh.vertices[:, 2]
    uv = np.column_stack(((x - west) / (east - west), (south - z) / (south - north)))
    mesh.visual = TextureVisuals(uv=uv, material=terrain.visual.material)
    return mesh
