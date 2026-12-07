"""Build closed terrain tiles and texture them with the source aerial survey."""

import numpy as np
import shapely
import trimesh
from PIL import Image
from scipy.ndimage import map_coordinates
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


def ground_grid(bounds, survey, *, fit_ground=False, route_scenery=None):
    west, north, east, south = bounds
    # Fixed spacing inside each full tile; both neighbors compute identical border posts.
    nx = int(np.ceil((east - west) / 4.48)) + 1
    nz = int(np.ceil((south - north) / 4.48)) + 1
    x, z = np.meshgrid(np.linspace(west, east, nx), np.linspace(north, south, nz))
    y = np.asarray(survey.ground(x.ravel(), z.ravel()), dtype=float).reshape(x.shape)
    if not np.isfinite(y).all():
        raise ValueError(f"Ground survey has unfilled terrain posts in {bounds}")
    if fit_ground or route_scenery is not None:
        from .terrain_fit import fit_posts

        xy, observed = survey.ground_observations(bounds)
        fitted = fit_posts(bounds, y, xy, observed)
        if route_scenery is not None:
            from .route_constraints import rigid_route_footprint, supporting_posts

            protected = supporting_posts(
                x, z, rigid_route_footprint(route_scenery, bounds)
            )
            fitted[protected] = y[protected]
        y = fitted
    return x, z, y


class TerrainFaces:
    """The exported terrain's piecewise-linear surface in regional coordinates."""

    def __init__(self, bounds, heights):
        self.origin = np.array(bounds[:2])
        self.heights = heights
        self.cells = np.array(heights.shape[::-1]) - 1
        self.spacing = (np.array(bounds[2:]) - self.origin) / self.cells
        x, z = np.meshgrid(
            np.linspace(bounds[0], bounds[2], self.cells[0] + 1),
            np.linspace(bounds[1], bounds[3], self.cells[1] + 1),
        )
        corners = np.stack((x, z), axis=-1)
        a, b = corners[:-1, :-1], corners[:-1, 1:]
        c, d = corners[1:, :-1], corners[1:, 1:]
        triangles = np.concatenate(
            (np.stack((a, c, b), axis=2), np.stack((b, c, d), axis=2))
        )
        self.polygons = shapely.STRtree(shapely.polygons(triangles.reshape(-1, 3, 2)))

    def height(self, xy):
        uv = np.clip((xy - self.origin) / self.spacing, 0, self.cells)
        ij = np.minimum(uv.astype(int), self.cells - 1)
        i, j = ij.T
        fx, fz = (uv - ij).T
        y = self.heights
        a, b, c, d = y[j, i], y[j, i + 1], y[j + 1, i], y[j + 1, i + 1]
        return np.where(
            fx + fz <= 1,
            a + fx * (b - a) + fz * (c - a),
            d + (1 - fx) * (c - d) + (1 - fz) * (b - d),
        )


def _texel_centers(bounds, width, height):
    west, north, east, south = bounds
    x = west + (np.arange(width) + 0.5) * (east - west) / width
    z = north + (np.arange(height) + 0.5) * (south - north) / height
    return x, z


def _value_noise(x, z, size):
    # Use a globally aligned lattice so adjacent textures agree at their borders.
    u, v = np.meshgrid(x / size, z / size)
    i, j = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    u, v = u - i, v - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)

    def cell(a, b):
        seed = ((a * 374761393) ^ (b * 668265263)) & 0xFFFFFFFF
        seed = ((seed ^ (seed >> 13)) * 1274126177) & 0xFFFFFFFF
        return ((seed ^ (seed >> 16)) % 65536) / 32767.5 - 1

    low = (1 - u) * cell(i, j) + u * cell(i + 1, j)
    high = (1 - u) * cell(i, j + 1) + u * cell(i + 1, j + 1)
    return (1 - v) * low + v * high


def detail_ground_texture(image, bounds, survey, grass_domain=None):
    """Add close-range grass variation where the aerial bands support vegetation."""
    if "naip" not in survey.provenance:
        return image
    width, height = image.width * 3, image.height * 3
    x, z = _texel_centers(bounds, width, height)
    step = 0.6
    i = np.arange(np.floor(x[0] / step - 0.5), np.floor(x[-1] / step - 0.5) + 2)
    j = np.arange(np.floor(z[0] / step - 0.5), np.floor(z[-1] / step - 0.5) + 2)
    sx, sz = np.meshgrid((i + 0.5) * step, (j + 0.5) * step)
    nir = survey.nir(sx, sz)
    if nir is None:
        return image
    red = survey.color(sx, sz)[..., 0].astype(float)
    nir = np.asarray(nir, dtype=float)
    ndvi = (nir - red) / np.maximum(nir + red, 1)
    vegetation = np.clip((ndvi - 0.26) / 0.16, 0, 1)
    if grass_domain is not None and not grass_domain.is_empty:
        # Older imagery can show mown or dry lawns below the spectral threshold.
        # Require some vegetation signal before adding detail to mapped grass.
        mapped = shapely.intersects_xy(grass_domain, sx, sz)
        vegetation = np.maximum(vegetation, mapped * np.clip((ndvi - 0.08) / 0.12, 0, 1))
    vegetation *= np.clip((red - 18) / 24, 0, 1)
    if not vegetation.any():
        return image
    cols, rows = np.meshgrid(x / step - 0.5 - i[0], z / step - 0.5 - j[0])
    strength = map_coordinates(vegetation, [rows, cols], order=1, mode="nearest")
    broad = _value_noise(x, z, 0.79)
    fine = _value_noise(x + 7.4, z - 4.1, 0.37)
    variation = strength * (9 * broad + 22 * fine)
    base = np.asarray(image.resize((width, height), Image.Resampling.BICUBIC), dtype=float)
    return Image.fromarray(np.rint(base + variation[..., None]).clip(0, 255).astype(np.uint8))


def terrain_mesh(tile, survey, *, fit_ground=False, post_grid=None, ground_detail=False, grass_domain=None):
    west, north, east, south = tile.bounds
    x, z, y = (
        post_grid
        if post_grid is not None
        else ground_grid(tile.bounds, survey, fit_ground=fit_ground)
    )
    nz, nx = y.shape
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
    px, pz = np.meshgrid(*_texel_centers(tile.bounds, pw, ph))
    landscape = getattr(survey, "terrain_color", None)
    rgb = (landscape if callable(landscape) else survey.color)(px.ravel(), pz.ravel())
    if rgb is None:
        mesh.visual.vertex_colors = [116, 132, 95, 255]
    else:
        texture = Image.fromarray(np.asarray(rgb, dtype=np.uint8).reshape(ph, pw, 3))
        if ground_detail:
            texture = detail_ground_texture(texture, tile.bounds, survey, grass_domain)
        material = PBRMaterial(
            name=("mapped_ground_" if callable(landscape) else "aerial_") + tile.key,
            baseColorTexture=texture,
            metallicFactor=0,
            roughnessFactor=1,
        )
        uv = np.column_stack(
            ((x.ravel() - west) / (east - west), (south - z.ravel()) / (south - north))
        )
        mesh.visual = TextureVisuals(uv=np.vstack((uv, uv)), material=material)
    return mesh, height_grid
