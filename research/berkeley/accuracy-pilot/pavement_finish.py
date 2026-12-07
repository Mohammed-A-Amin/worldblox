"""Photograph-free pedestrian surface materials at a fixed metric scale."""

from functools import lru_cache
import re

import numpy as np
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

SURFACE_NODE = re.compile(r"r\d+_c\d+_(asphalt|concrete|gravel|grass|pavers)_\d+$")
SURFACES = {
    "asphalt": ((91, 92, 88), 1.30, .91, 3.4),
    "concrete": ((170, 164, 149), 1.60, .86, 2.1),
    "gravel": ((143, 134, 117), 1.20, .95, 4.6),
    "grass": ((115, 142, 86), 1.80, .96, 3.8),
    "pavers": ((160, 138, 120), 1.44, .87, 2.4),
}


@lru_cache(maxsize=2*len(SURFACES))
def surface_material(kind, streetscape=False):
    rgb, _, roughness, grain = SURFACES[kind]
    rng = np.random.default_rng(173 + list(SURFACES).index(kind))
    n = 256
    y, x = np.indices((n,n)) / n
    variation = (
        1.40*np.cos(2*np.pi*(3*x+2*y))
        + .85*np.sin(2*np.pi*(7*x-4*y))
        + 1.08*np.sin(2*np.pi*(13*x+9*y))
        + grain*rng.normal(size=(n,n))
    )
    if kind == "pavers":
        row = np.floor(y*8).astype(int)
        shifted = x*6+.5*(row%2)
        u, v = shifted%1, (y*8)%1
        brick = rng.normal(0,4.3,(8,6))
        variation += brick[row,np.floor(shifted).astype(int)%6]
        mortar = np.minimum(u,1-u)<.023
        mortar |= np.minimum(v,1-v)<.038
        variation -= 11*mortar
    elif kind == "gravel":
        variation += 2.3*np.cos(2*np.pi*(35*x-24*y))*np.sin(2*np.pi*(17*x+37*y))
    elif kind == "grass":
        variation += 3.2*np.sin(2*np.pi*(x-2*y))*np.cos(2*np.pi*(x+3*y))
    elif kind == "concrete" and streetscape:
        edge = np.minimum(np.minimum(x, 1-x), np.minimum(y, 1-y))
        variation -= 13*np.exp(-(edge/.0065)**2)
        variation += 4*np.exp(-((edge-.011)/.004)**2)
    elif kind == "asphalt" and streetscape:
        variation += 2.3*np.sin(2*np.pi*(x+3*y))*np.cos(2*np.pi*(4*x-y))
    colors = np.asarray(rgb)+variation[:,:,None]
    image = Image.fromarray(np.uint8(np.clip(np.rint(colors),0,255)))
    return PBRMaterial(name=f"worldblox-ground-{kind}", baseColorTexture=image,
                       roughnessFactor=roughness, metallicFactor=0)


def finish_paving(scene, origin, *, streetscape=False):
    """Texture existing surface nodes. Preserve their coordinates, normals, faces and collisions."""
    count = dict.fromkeys(SURFACES,0)
    for node in sorted(scene.graph.nodes_geometry):
        match = SURFACE_NODE.fullmatch(node)
        if match is None:
            continue
        _, key = scene.graph[node]
        mesh = scene.geometry[key]
        if mesh.visual.kind == "texture":
            continue
        matrix,_ = scene.graph[node]
        kind = match[1]
        absolute = mesh.vertices @ matrix[:3,:3].T + matrix[:3,3] + origin
        uv = absolute[:,[0,2]] / SURFACES[kind][1]
        # The same geographic phase is shared by neighbors across a tile seam.
        mesh.visual = TextureVisuals(uv=uv, material=surface_material(kind, streetscape))
        count[kind] += 1
    return count
