"""Register painted sports-field and grass surfaces to their tile's aerial photograph."""

import numpy as np
import shapely
from trimesh.visual.texture import TextureVisuals


def ground_detail_domain(scenery, tile):
    """Find mapped lawns and fields, excluding mapped hard surfaces."""
    grass, hardscape = [], []
    pavement = {"asphalt", "concrete", "pavers", "brick", "stone", "gravel", "wood", "water"}
    halo = tile.polygon.buffer(.6)
    for i in scenery.index.query(halo, predicate="intersects"):
        feature = scenery.features[i]
        if feature.material == "grass":
            grass.append(feature.geometry.intersection(halo))
        elif feature.material in pavement and feature.kind in {"road", "area", "steps", "bridge", "waterway"}:
            hardscape.append(feature.geometry)
    return shapely.union_all(grass).difference(shapely.union_all(hardscape))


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
