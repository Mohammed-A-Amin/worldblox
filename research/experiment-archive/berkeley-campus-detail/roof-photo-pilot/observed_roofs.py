"""Project qualified USDA roof pixels onto the native roof surfaces in the central campus."""

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import shapely
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from worldblox.studio_preview import TEXTURE_LIMIT

CORE_ROOFS = frozenset({"w24024501", "w874446647", "w874446648", "w24024508", "r21101411"})
GROUND_SAMPLE_M = .60


def apply_photo(mesh, transform, origin, survey, material):
    world = trimesh.transform_points(mesh.vertices, transform) + origin
    xyz = world[:, [0, 2]]
    flat = xyz[mesh.faces]
    roof = shapely.union_all(shapely.polygons(flat).tolist())
    low, high = xyz.min(axis=0)-GROUND_SAMPLE_M, xyz.max(axis=0)+GROUND_SAMPLE_M
    span = high-low
    width, height = np.ceil(span/GROUND_SAMPLE_M).clip(2,TEXTURE_LIMIT).astype(int)
    x,z = np.meshgrid(low[0]+(np.arange(width)+.5)*span[0]/width,
                      low[1]+(np.arange(height)+.5)*span[1]/height)
    covered = shapely.contains_xy(roof,x,z)
    if not covered.any():
        return None, {"status":"no roof image cells"}
    rgb = survey.color(x,z)
    red = rgb[...,0].astype(float)
    nir = survey.nir(x,z).astype(float)
    vegetation = (nir-red) > .30*(nir+red)
    supported = covered & rgb.any(axis=-1) & ~vegetation
    populated = int(supported.sum())
    coverage = populated/int(covered.sum())
    record = {"covered_texels":int(covered.sum()),"source_texels":populated,"source_fraction":coverage,
              "vegetation_texels":int(np.count_nonzero(covered & vegetation)),
              "texture_size_px":[int(width), int(height)]}
    if coverage < .72:
        return None, {**record,"status":"insufficient visible roof pixels"}

    # Border padding and masked vegetation are filled from the nearest observed roof texel.
    nearest = distance_transform_edt(~supported, return_distances=False, return_indices=True)
    image = Image.fromarray(rgb[tuple(nearest)])
    uv = (xyz-low)/span
    uv[:,1] = 1-uv[:,1]
    result = mesh.copy()
    result.visual = TextureVisuals(uv=uv,material=PBRMaterial(name=material,baseColorTexture=image,
                                                            metallicFactor=0,roughnessFactor=.91))
    return result, {**record,"status":"projected from dated overhead imagery"}


def project_observed_roofs(scene, manifest, survey, feature_ids=CORE_ROOFS):
    """Change only roof material and its UVs while matching the measured native mesh."""
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    prefixes = {f'{row["owner"]}_{row["id"].replace(":", "_")}_': row["id"]
                for row in manifest["features"] if row["id"] in feature_ids}
    reports = []
    for name in sorted(scene.graph.nodes_geometry):
        if not name.endswith("_building-roof-finish"):
            continue
        fid = next((fid for prefix,fid in prefixes.items() if name.startswith(prefix)),None)
        if fid is None:
            continue
        matrix,key = scene.graph[name]
        candidate,record = apply_photo(scene.geometry[key],matrix,origin,survey,f"naip22_roof_{fid}")
        reports.append({"feature":fid,"node":name,**record})
        if candidate is not None:
            scene.graph.transforms.remove_node(name)
            scene.add_geometry(candidate,node_name=name,geom_name=name+"-naip22",transform=matrix)
            if not any(scene.graph[node][1] == key for node in scene.graph.nodes_geometry):
                scene.delete_geometry(key)
    return {"source":survey.provenance["naip"],"surfaces":reports,
            "scope":"Roof UVs use source pixels on visible non-vegetated roof cells and nearest roof padding. Geometry unchanged."}
