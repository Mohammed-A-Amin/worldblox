"""Build closed terrain tiles and texture them with the source aerial survey."""

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


def terrain_mesh(tile, survey):
    west, north, east, south = tile.bounds
    # Fixed spacing inside each full tile; both neighbors compute identical border posts.
    nx = int(np.ceil((east - west) / 4.48)) + 1
    nz = int(np.ceil((south - north) / 4.48)) + 1
    x, z = np.meshgrid(np.linspace(west, east, nx), np.linspace(north, south, nz))
    y = np.asarray(survey.ground(x.ravel(), z.ravel()), dtype=float).reshape(x.shape)
    if not np.isfinite(y).all():
        raise ValueError(f"Ground survey has unfilled terrain posts in {tile.key}")
    top = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    vertices = np.vstack((top, top - [0, 2, 0]))
    idx = np.arange(nx * nz).reshape(nz, nx)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    top_faces = np.vstack((np.column_stack((a, c, b)), np.column_stack((b, c, d))))
    boundary = np.concatenate(
        (idx[0, :], idx[1:, -1], idx[-1, -2::-1], idx[-2:0:-1, 0])
    )
    following = np.roll(boundary, -1)
    size = top.shape[0]
    sides = np.vstack(
        (
            np.column_stack((boundary, following, following + size)),
            np.column_stack((boundary, following + size, boundary + size)),
        )
    )
    faces = np.vstack((top_faces, top_faces[:, ::-1] + size, sides))
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    height_grid = y.astype("float32")
    # RGB pixels sample at pixel centers; geometry and texture share the tile limits.
    pw, ph = max(1, round((east - west) / 0.6)), max(1, round((south - north) / 0.6))
    px, pz = np.meshgrid(
        west + (np.arange(pw) + 0.5) * (east - west) / pw,
        north + (np.arange(ph) + 0.5) * (south - north) / ph,
    )
    rgb = survey.color(px.ravel(), pz.ravel())
    if rgb is None:
        mesh.visual.vertex_colors = [116, 132, 95, 255]
    else:
        pixels = np.asarray(rgb, dtype=np.uint8).reshape(ph, pw, 3)
        material = PBRMaterial(
            name="aerial_" + tile.key,
            baseColorTexture=Image.fromarray(pixels),
            metallicFactor=0,
            roughnessFactor=1,
        )
        uv = np.column_stack(
            ((x.ravel() - west) / (east - west), (south - z.ravel()) / (south - north))
        )
        mesh.visual = TextureVisuals(uv=np.vstack((uv, uv)), material=material)
    return mesh, height_grid
