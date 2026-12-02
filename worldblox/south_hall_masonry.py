"""Perforated brick walls with metric coursing and single-set, in-range Roblox UVs."""

import itertools
from functools import lru_cache

import numpy as np
import shapely
import trimesh
from PIL import Image
from shapely.geometry import Polygon, box
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

# Eight stretchers and 24 courses in the repeating panel. Units are approximate.
REPEAT = 1.80
DEPTH = 0.255


@lru_cache(maxsize=1)
def brick_material():
    size = 512
    rng = np.random.default_rng(1873)
    z, x = (np.indices((size, size)) + 0.5) / size * REPEAT
    height, length = REPEAT / 24, REPEAT / 8
    row = (z / height).astype(int)
    header = row % 6 == 5
    length = np.where(header, length / 2, length)
    along = x / length + (row % 2) * 0.5
    index = np.floor(along).astype(int) % np.where(header, 16, 8)
    dx = np.minimum(along % 1, 1 - along % 1) * length
    dz = np.minimum(z % height, height - z % height)
    grain = rng.normal(0, 1, row.shape)
    bevel = np.clip((np.minimum(dx, dz) + grain * 0.0007 - 0.0022) / 0.0055, 0, 1)
    wear = rng.normal(0, 7.0, (24, 16))[row, index]
    # Warm brick and grey-tan mortar from sunlit portions of the 2013 east masonry.
    # Variations and inferred joint depths are generated without photographed shadows.
    brick = np.array([132, 84, 78]) + (wear + grain * 3.3)[:, :, None]
    mortar = np.array([145, 129, 116]) + grain[:, :, None] * 5
    rgb = np.clip(brick * bevel[:, :, None] + mortar * (1 - bevel[:, :, None]), 0, 255)
    relief = bevel * 0.0034 + grain * 0.00030
    gradient = [
        (np.roll(relief, -1, axis=a) - np.roll(relief, 1, axis=a)) / (2 * REPEAT / size)
        for a in (1, 0)
    ]
    normal = np.dstack((-gradient[0], gradient[1], np.ones_like(relief)))
    normal /= np.linalg.norm(normal, axis=2)[:, :, None]
    normal = np.rint((normal * 0.5 + 0.5) * 255).astype("uint8")
    roughness = np.clip(224 + grain * 3 - bevel * 13, 0, 255).astype("uint8")
    orm = np.stack(
        (np.full_like(row, 255), roughness, np.zeros_like(row)), axis=2
    ).astype("uint8")
    return PBRMaterial(
        name="South_Hall_brick_and_lime_mortar",
        metallicFactor=0,
        roughnessFactor=1,
        baseColorTexture=Image.fromarray(rgb.astype("uint8")),
        normalTexture=Image.fromarray(normal),
        metallicRoughnessTexture=Image.fromarray(orm),
    )


def _wall_profile(start, axis, normal, length, low, high, apertures):
    panel = box(0, low, length, high)
    holes = []
    for aperture in apertures:
        xyz = np.asarray(aperture["outline_xyz_m"])
        relative = xyz[:, [0, 2]] - start
        if np.abs(relative @ normal).max() > 0.22:
            continue
        station = relative @ axis
        if station.max() <= 0 or station.min() >= length:
            continue
        hole = Polygon(np.column_stack((station, xyz[:, 1]))).buffer(0)
        if not hole.is_empty:
            holes.append(hole)
    return panel.difference(shapely.union_all(holes)) if holes else panel


def wall_mesh(start, end, normal, low, high, apertures):
    axis = end - start
    length = np.linalg.norm(axis)
    axis /= length
    profile = _wall_profile(start, axis, normal, length, low, high, apertures)
    # Tile the outer surface in metric space. Shared edges line up across UV repeats.
    cells = []
    for x in range(int(np.ceil(length / REPEAT))):
        for y in range(int(np.ceil((high - low) / REPEAT))):
            tile = box(
                x * REPEAT, low + y * REPEAT, (x + 1) * REPEAT, low + (y + 1) * REPEAT
            )
            cut = profile.intersection(tile)
            if cut.area > 1e-9:
                cells.extend(
                    shapely.get_parts(shapely.constrained_delaunay_triangles(cut))
                )
    faces2 = np.array([np.array(t.exterior.coords)[:3] for t in cells])
    face_points, indices = np.unique(
        faces2.reshape(-1, 2).round(7), axis=0, return_inverse=True
    )
    f = indices.reshape(-1, 3)
    tri = face_points[f]
    area = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - (
        tri[:, 1, 1] - tri[:, 0, 1]
    ) * (tri[:, 2, 0] - tri[:, 0, 0])
    f[area < 0] = f[area < 0, ::-1]
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, first, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    outer = edges[first[counts == 1]]
    if counts.max() > 2 or len(outer) == 0:
        raise ValueError("Invalid masonry wall surface triangulation")
    a, b = outer.T
    n = len(face_points)
    faces = np.vstack([f, f[:, ::-1] + n, np.c_[b, a, a + n], np.c_[b, a + n, b + n]])
    st = face_points[:, 0, None]
    xz = start + axis * st
    v = np.c_[xz[:, 0], face_points[:, 1], xz[:, 1]]
    v = np.concatenate([v, v - np.array([normal[0], 0, normal[1]]) * DEPTH])
    # A front/back triangle is within one texture tile; reveals use their edge and depth.
    uv = (face_points[f] - [0, low]) / REPEAT
    uv -= np.floor(uv.mean(axis=1))[:, None, :]
    span = np.linalg.norm(face_points[b] - face_points[a], axis=1) / REPEAT
    z = np.zeros(len(span))
    d = np.full(len(span), DEPTH / REPEAT)
    u0 = np.stack((np.c_[span, z], np.c_[z, z], np.c_[z, d]), axis=1)
    u1 = np.stack((np.c_[span, z], np.c_[z, d], np.c_[span, d]), axis=1)
    uv = np.clip(np.concatenate([uv, uv[:, ::-1], u0, u1]).reshape(-1, 2), 0, 1)
    # Keep UV seams separate and face normals flat. The reload check welds position seams.
    mesh = trimesh.Trimesh(
        v[faces].reshape(-1, 3), np.arange(faces.size).reshape(-1, 3), process=False
    )
    if mesh.volume < 0:
        mesh.invert()
    mesh.visual = TextureVisuals(uv=uv, material=brick_material())
    return mesh


def build_walls(footprint, low, high, apertures):
    ring = shapely.orient_polygons(footprint).exterior
    points = np.asarray(ring.coords)
    for i, (a, b) in enumerate(itertools.pairwise(points)):
        axis = (b - a) / np.linalg.norm(b - a)
        normal = np.array([axis[1], -axis[0]])
        yield (
            f"masonry_wall_{i:02d}",
            wall_mesh(a.copy(), b.copy(), normal, low, high, apertures),
        )
