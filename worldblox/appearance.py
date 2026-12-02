"""Project the source orthophoto onto measured roofs and preserve sharp wall edges."""

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


def _aerial_faces(mesh):
    if "aerial_roof" in mesh.face_attributes:
        return mesh.face_attributes["aerial_roof"]
    return mesh.face_normals[:, 1] > 1e-8


class RoofAtlas:
    def __init__(self, tile, pieces, survey):
        # Ownership can extend beyond the tile. Include complete roofs in one atlas.
        xmin = min(mesh.bounds[0, 0] for mesh in pieces)
        zmin = min(mesh.bounds[0, 2] for mesh in pieces)
        xmax = max(mesh.bounds[1, 0] for mesh in pieces)
        zmax = max(mesh.bounds[1, 2] for mesh in pieces)
        wall_colors = sorted(
            {
                tuple(color)
                for m in pieces
                for color in np.unique(
                    m.visual.face_colors[~_aerial_faces(m), :3], axis=0
                )
            }
        )
        width = max(8 * len(wall_colors), int(np.ceil((xmax - xmin) / 0.6)), 2)
        height = max(2, int(np.ceil((zmax - zmin) / 0.6)))
        self.origin = np.array([xmin, zmin])
        self.extent = np.array([xmax - xmin, zmax - zmin])
        self.photo_height = height
        self.height = height + 16
        self.wall_uv = {}
        x, z = np.meshgrid(
            xmin + (np.arange(width) + 0.5) * self.extent[0] / width,
            zmin + (np.arange(height) + 0.5) * self.extent[1] / height,
        )
        pixels = np.empty((self.height, width, 3), dtype=np.uint8)
        pixels[:height] = survey.color(x, z)
        pixels[height : height + 4] = pixels[height - 1]
        # Four padding rows separate a low-detail wall swatch from the orthophoto.
        pixels[height + 4 :] = wall_colors[-1]
        for i, color in enumerate(wall_colors):
            pixels[height + 4 :, i * 8 : (i + 1) * 8] = color
            self.wall_uv[color] = ((i * 8 + 4) / width, 6 / self.height)
        self.material = PBRMaterial(
            name="roofs_" + tile.key,
            baseColorTexture=Image.fromarray(pixels),
            metallicFactor=0,
            roughnessFactor=1,
        )

    def apply(self, mesh):
        upward = _aerial_faces(mesh)
        roof = mesh.submesh([np.nonzero(upward)[0]], append=True, repair=False)
        sides = mesh.submesh([np.nonzero(~upward)[0]], append=True, repair=False)
        # A corner can have several UVs and normals at one physical vertex in glTF.
        # Group only coplanar wall triangles so a brick corner stays sharp in Studio.
        face_normals = np.repeat(np.round(sides.face_normals, 5), 3, axis=0)
        colors = np.repeat(mesh.visual.face_colors[~upward, :3], 3, axis=0)
        keys = np.column_stack((sides.faces.ravel(), face_normals, colors))
        unique, inv = np.unique(keys, axis=0, return_inverse=True)
        vertices = np.vstack((roof.vertices, sides.vertices[unique[:, 0].astype(int)]))
        faces = np.vstack((roof.faces, inv.reshape(-1, 3) + len(roof.vertices)))
        local = (roof.vertices[:, [0, 2]] - self.origin) / self.extent
        roof_uv = np.column_stack(
            (local[:, 0], 1 - local[:, 1] * self.photo_height / self.height)
        )
        uv = np.vstack((roof_uv, [self.wall_uv[tuple(row[-3:])] for row in unique]))
        return trimesh.Trimesh(
            vertices,
            faces,
            process=False,
            visual=TextureVisuals(uv=uv, material=self.material),
        )
