"""A repeatable metric brick finish for explicitly mapped exterior brick scenery."""
from functools import lru_cache

import numpy as np
import shapely
import trimesh
from PIL import Image
from .export import contract_edges

REPEAT_M = (1.6, .8)
DEFAULT_RGB = (159, 116, 97)


def paving_samples(grid, scenery, survey):
    """Give each eligible mapped feature one vote from its unshaded interior."""
    if "naip" not in survey.provenance:
        return {}
    samples = {}
    for f in scenery.features:
        if f.material != "brick" or f.kind not in {"area", "road"}:
            continue
        shape = f.geometry.intersection(grid.polygon).buffer(-.85)
        if shape.area < 8:
            continue
        a, b, c, d = shape.bounds
        # Bound work per feature when generating a much larger square.
        stride = max(1., np.ceil(np.sqrt((c-a)*(d-b)/10000)))
        x, z = np.meshgrid(np.arange(np.ceil(a), c, stride), np.arange(np.ceil(b), d, stride))
        inside = shapely.intersects_xy(shape, x, z)
        x, z = x[inside], z[inside]
        rgb = survey.color(x, z).astype(float)
        nir = survey.nir(x, z).astype(float)
        red = rgb[:, 0]
        valid = (nir-red < .2*(nir+red)) & (rgb.mean(1)>65) & (rgb.mean(1)<225)
        if valid.sum() >= 8:
            samples[f.id] = np.median(rgb[valid], axis=0).tolist()
    return samples


def palette(samples):
    if not samples:
        return DEFAULT_RGB
    return tuple(np.rint(np.median(list(samples.values()), axis=0)).astype(int))


@lru_cache(maxsize=8)
def material(rgb):
    # Eight courses, eight stretchers per course. All dimensions include the joint.
    size = 512
    z, x = np.indices((size//2, size), dtype=float)
    x = (x+.5)*REPEAT_M[0]/size
    z = (z+.5)*REPEAT_M[1]/(size//2)
    course = np.floor(z/.10).astype(int)
    shifted = x+.10*(course%2)
    unit = np.floor(shifted/.20).astype(int)%8
    across = np.minimum(shifted%.20, .20-shifted%.20)
    along = np.minimum(z%.10, .10-z%.10)
    edge = np.minimum(across, along)
    face = np.clip((edge-.002)/.003, 0, 1)
    rng = np.random.default_rng(180)
    tone = rng.normal(0, 6, (8,8))[course,unit] + rng.normal(0, 2, x.shape)
    values = tone*face + (1-face)*(-19)
    values -= values.mean()
    color = np.clip(np.asarray(rgb)+values[:,:,None], 0, 255).round().astype('uint8')
    relief = .0025*face
    def slope(axis):
        return (np.roll(relief,-1,axis)-np.roll(relief,1,axis))/(2*REPEAT_M[0]/size)
    normal = np.stack([-slope(1), slope(0), np.ones_like(face)],axis=-1)
    normal /= np.linalg.norm(normal,axis=-1,keepdims=True)
    normal = np.rint(127.5*(normal+1)).astype('uint8')
    return trimesh.visual.material.PBRMaterial(name="Mapped brick",baseColorTexture=Image.fromarray(color),
        normalTexture=Image.fromarray(normal),metallicFactor=0,roughnessFactor=.9)


def finish(mesh, rgb, offset=(0,0,0), *, tile_origin=None):
    """Project courses in metres, splitting only the UV seams between projection planes."""
    planes = np.argmax(abs(mesh.face_normals),axis=1)
    keys = np.c_[mesh.faces.ravel(), np.repeat(planes,3)]
    unique, inverse = np.unique(keys,axis=0,return_inverse=True)
    ids, plane = unique.T
    xyz = mesh.vertices[ids]+np.asarray(offset)
    u = np.where(plane==0, xyz[:,2], xyz[:,0])
    v = np.where(plane==1, -xyz[:,2], xyz[:,1])
    uv = np.c_[u/REPEAT_M[0],v/REPEAT_M[1]]
    result=trimesh.Trimesh(vertices=mesh.vertices[ids],faces=inverse.reshape(-1,3),process=False)
    welded=result.copy()
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    if not welded.is_watertight or not welded.is_winding_consistent:
        # Coincident edges can belong to independent paving solids. Keep their
        # original indices and project the wearing surface continuously in X/Z.
        result=mesh.copy()
        xyz=result.vertices+np.asarray(offset)
        uv=xyz[:,[0,2]]*np.array([1/REPEAT_M[0],-1/REPEAT_M[1]])
    elif tile_origin is not None and not result.is_watertight:
        # The UV seams must also weld at the precision of the stored tile.
        local = (mesh.vertices - tile_origin).astype(np.float32)
        edges = mesh.edges_unique
        collapsed = edges[(local[edges[:, 0]] == local[edges[:, 1]]).all(axis=1)]
        if len(collapsed):
            welded.vertices = (welded.vertices - tile_origin).astype(np.float32)
            welded.merge_vertices(merge_tex=True, merge_norm=True)
            if not welded.is_watertight or not welded.is_winding_consistent:
                vertices, faces = contract_edges(mesh.vertices, mesh.faces, collapsed)
                repaired = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
                return finish(repaired, rgb, offset)
    result.visual=trimesh.visual.TextureVisuals(uv=uv,material=material(rgb))
    return result
