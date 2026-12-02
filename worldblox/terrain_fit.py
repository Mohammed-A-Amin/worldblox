"""Fit the heights of an existing terrain triangulation to direct ground observations."""

import numpy as np
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import spsolve


def raster_centers(bounds, spacing, origin):
    """Coordinates of native raster cell centers inside half-open metric tile bounds."""
    lo, hi = np.reshape(bounds, (2, 2))
    origin = np.asarray(origin)
    first = np.ceil((lo - origin) / spacing).astype(int)
    stop = np.ceil((hi - origin) / spacing).astype(int)
    axes = [origin[i] + spacing * np.arange(first[i], stop[i]) for i in range(2)]
    x, z = np.meshgrid(*axes)
    return np.column_stack((x.ravel(), z.ravel()))


def fit_posts(bounds, posts, xy, elevations, *, robust=True):
    """Keep tile borders fixed and solve for interior corrections in metres.

    Each observation belongs to one of the two rendered triangles of a grid cell.
    A unit-weight anchor at the initial height keeps unobserved vertices stationary
    and limits movement where only a few measurements support a correction.
    """
    posts = np.asarray(posts, dtype=float)
    xy = np.asarray(xy, dtype=float)
    elevations = np.asarray(elevations, dtype=float)
    if posts.ndim != 2 or min(posts.shape) < 2 or not np.isfinite(posts).all():
        raise ValueError("Terrain posts must form a finite rectangular grid")
    if xy.shape != (elevations.size, 2) or elevations.ndim != 1:
        raise ValueError("Expected one elevation per horizontal position")
    lo, hi = np.reshape(bounds, (2, 2))
    if np.any(hi <= lo):
        raise ValueError("Terrain bounds must have positive extent")
    keep = np.isfinite(elevations) & np.all((xy >= lo) & (xy <= hi), axis=1)
    if not keep.any() or min(posts.shape) < 3:
        return posts.copy()
    nz, nx = posts.shape
    cells = np.array([nx - 1, nz - 1])
    uv = (xy[keep] - lo) * cells / (hi - lo)
    ij = np.minimum(uv.astype(int), cells - 1)
    fx, fz = (uv - ij).T
    first = fx + fz <= 1
    a = ij[:, 1] * nx + ij[:, 0]
    # First triangle is (a, east, south), second is (southeast, east, south).
    vertices = np.column_stack((np.where(first, a, a + nx + 1), a + 1, a + nx))
    weights = np.column_stack(
        (abs(1 - fx - fz), np.where(first, fx, 1 - fz), np.where(first, fz, 1 - fx))
    )
    interior = np.arange(posts.size).reshape(posts.shape)[1:-1, 1:-1].ravel()
    rows = np.repeat(np.arange(len(uv)), 3)
    matrix = csr_matrix(
        (weights.ravel(), (rows, vertices.ravel())), shape=(len(uv), posts.size)
    )
    target = elevations[keep] - matrix @ posts.ravel()
    basis = matrix[:, interior]
    anchor = eye(len(interior), format="csr")
    delta = np.zeros(len(interior))
    for _ in range(4 if robust else 1):
        residual = np.abs(basis @ delta - target)
        influence = (
            np.minimum(1.0, 0.10 / np.maximum(residual, 1e-12))
            if robust
            else np.ones(len(uv))
        )
        weighted = basis.T.multiply(influence).tocsr()
        delta = spsolve(weighted @ basis + anchor, weighted @ target)
    result = posts.copy()
    result[1:-1, 1:-1] += delta.reshape(nz - 2, nx - 2)
    return result
