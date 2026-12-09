"""Build exterior solids in local X-east, Y-elevation, Z-south meters."""

from dataclasses import dataclass
import math
import re

import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Polygon


@dataclass(frozen=True)
class RoofPolicy:
    name: str = "handwritten"
    neighbors: int = 4
    distance_power: float = 1.5
    plane_blend: float = 0.0
    canopy_threshold: float = 0.72
    outlier_m: float = 5.0

    def __post_init__(self):
        for key, lo, hi in (
            ("neighbors", 2, 24),
            ("distance_power", 0.3, 4.0),
            ("plane_blend", 0, 1),
            ("canopy_threshold", 0.1, 1.0),
            ("outlier_m", 0.5, 15.0),
        ):
            if not lo <= getattr(self, key) <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}")
        if int(self.neighbors) != self.neighbors:
            raise ValueError("neighbors must be an integer")


DEFAULT_POLICY = RoofPolicy()
LOCAL_PLANE_POLICY = RoofPolicy("local-surfaces", 10, 1.6, 0.75, 0.38, 2.2)


@dataclass
class RoofSamples:
    xy: np.ndarray
    ground: np.ndarray
    surface: np.ndarray
    ndvi: np.ndarray


@dataclass
class Building:
    xy: np.ndarray
    faces: np.ndarray
    boundary: np.ndarray
    bottom: float
    wall_ground: float
    tag_height: float | None
    fallback_top: np.ndarray
    samples: RoofSamples
    wall_rgb: tuple
    roof_rgb: tuple
    roof_color_source: str
    fallback_profile: str | None = None


def _meters(value):
    if value is None:
        return None
    match = re.fullmatch(
        r"""\s*([+-]?\d+(?:\.\d+)?)\s*(m|meters?|metres?|ft|feet|')?\s*""",
        str(value),
        re.IGNORECASE,
    )
    if not match:
        return None
    number = float(match[1])
    return (
        number * 0.3048 if (match[2] or "").lower() in ("ft", "feet", "'") else number
    )


def _rgb(value):
    if not value:
        return None
    names = {
        "white": (222, 218, 207),
        "brown": (125, 87, 64),
        "grey": (145, 145, 145),
        "gray": (145, 145, 145),
        "black": (62, 63, 65),
        "red": (167, 79, 61),
        "beige": (208, 190, 155),
        "yellow": (209, 184, 115),
        "green": (92, 112, 87),
    }
    value = value.strip().lower()
    if re.fullmatch("#[0-9a-f]{6}", value):
        return tuple(int(value[i : i + 2], 16) for i in (1, 3, 5))
    return names.get(value)


def _lattice(poly, spacing):
    lo_x, lo_z, hi_x, hi_z = poly.bounds
    x = (np.arange(np.floor(lo_x / spacing), np.ceil(hi_x / spacing)) + 0.5) * spacing
    z = (np.arange(np.floor(lo_z / spacing), np.ceil(hi_z / spacing)) + 0.5) * spacing
    xx, zz = np.meshgrid(x, z)
    inside = shapely.contains_xy(poly, xx, zz)
    return np.column_stack((xx[inside], zz[inside]))


def _triangulate(poly):
    """Conformingly split shared edges of a constrained triangulation, including holes."""
    spacing = max(3.5, math.sqrt(poly.area / 800))
    pieces = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    if not len(pieces):
        raise ValueError("Footprint has no positive-area triangles")
    coords = np.array([np.asarray(p.exterior.coords)[:3] for p in pieces])
    a, b = coords[:, 1] - coords[:, 0], coords[:, 2] - coords[:, 0]
    signed = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    coords[signed > 0] = coords[signed > 0, ::-1]
    xy, index = np.unique(coords.reshape(-1, 2), axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    for _ in range(14):
        directed = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1)
        edges, face_edges, counts = np.unique(
            np.sort(directed.reshape(-1, 2), axis=1),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        lengths = np.linalg.norm(xy[edges[:, 1]] - xy[edges[:, 0]], axis=1)
        selected = np.flatnonzero(lengths > spacing)
        if len(faces) + counts[selected].sum() > 4000:
            selected = selected[np.argsort(-lengths[selected], kind="stable")]
            selected = selected[np.cumsum(counts[selected]) <= 4000 - len(faces)]
        if not len(selected):
            break
        lookup = np.full(len(edges), -1, dtype=int)
        lookup[selected] = np.arange(len(selected)) + len(xy)
        xy = np.vstack((xy, xy[edges[selected]].mean(axis=1)))
        mids = lookup[face_edges].reshape(-1, 3)
        new_faces = []
        for face, mid in zip(faces, mids):
            mask = mid >= 0
            marked = int(mask.sum())
            if marked == 0:
                new_faces.append(face)
            elif marked == 3:
                a, b, c = face
                m, n, o = mid
                new_faces.extend(((a, m, o), (m, b, n), (o, n, c), (m, n, o)))
            elif marked == 1:
                i = int(np.argmax(mask))
                a, b, c = (face[i], face[(i + 1) % 3], face[(i + 2) % 3])
                m = mid[i]
                new_faces.extend(((a, m, c), (m, b, c)))
            else:
                i = (int(np.argmin(mask)) + 1) % 3
                a, b, c = (face[i], face[(i + 1) % 3], face[(i + 2) % 3])
                m, n = mid[i], mid[(i + 1) % 3]
                new_faces.extend(((b, n, m), (a, m, c), (m, n, c)))
        faces = np.array(new_faces)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, first, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    return xy, faces, edges[first[counts == 1]]


def _dome_surface(poly):
    """Trace a half-ellipsoid from the mapped eave to one shared apex."""
    rim = np.asarray(shapely.orient_polygons(poly, exterior_cw=True).exterior.coords)[
        :-1
    ]
    center = np.asarray(poly.centroid.coords[0])
    angles = np.arange(6) * np.pi / 12
    xy = np.vstack(
        [center + (rim - center) * np.cos(a) for a in angles] + [center[None]]
    )
    count = len(rim)
    edge = np.column_stack((np.arange(count), np.roll(np.arange(count), -1)))
    triangles = []
    for level in range(len(angles) - 1):
        a, b = (edge + level * count).T
        triangles.extend(
            (
                np.column_stack((a, b, a + count)),
                np.column_stack((b, b + count, a + count)),
            )
        )
    a, b = (edge + (len(angles) - 1) * count).T
    triangles.append(np.column_stack((a, b, np.full(count, len(xy) - 1))))
    profile = np.r_[np.repeat(np.sin(angles), count), 1.0]
    return xy, np.vstack(triangles), edge, profile


def _colors_at(survey, xy):
    if not len(xy) or not hasattr(survey, "color"):
        return None, np.zeros(len(xy))
    rgb = survey.color(xy[:, 0], xy[:, 1])
    if rgb is None:
        return None, np.zeros(len(xy))
    rgb = np.asarray(rgb, dtype=float)
    if rgb.shape != (len(xy), 3):
        return None, np.zeros(len(xy))
    ndvi = np.zeros(len(xy))
    if hasattr(survey, "nir"):
        nir = survey.nir(xy[:, 0], xy[:, 1])
        if nir is not None:
            nir = np.asarray(nir, dtype=float)
            ndvi = (nir - rgb[:, 0]) / np.maximum(nir + rgb[:, 0], 1)
    return rgb, np.nan_to_num(ndvi)


def _roof_rise(tags):
    measured = _meters(tags.get("roof:height"))
    if measured is not None and measured >= 0:
        return measured
    levels = str(tags.get("roof:levels", "")).strip()
    if re.fullmatch(r"[1-9][0-9]?", levels):
        return 3.2 * int(levels)
    return None


def _fallback_top(poly, xy, tags, ground, bottom, tag_height):
    height = tag_height
    use = tags.get("building:part", tags.get("building", ""))
    if not height:
        height = (
            3.5
            if use in ("garage", "garages", "shed", "roof", "carport", "kiosk")
            else 8.0
        )
    top = max(bottom + 0.5, ground + height)
    shape = tags.get("roof:shape", "").lower()
    if shape not in {"gabled", "hipped", "pyramidal", "skillion"}:
        return np.full(len(xy), top)
    rectangle = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    axes = np.diff(rectangle[:3], axis=0)
    lengths = np.linalg.norm(axes, axis=1)
    if np.min(lengths) < 1e-5:
        return np.full(len(xy), top)
    uv = ((xy - rectangle[0]) @ (axes / lengths[:, None]).T) / lengths
    slope_axis = int(np.argmin(lengths))
    if shape == "gabled" and tags.get("roof:orientation") == "across":
        slope_axis = int(np.argmax(lengths))
    across = np.clip(uv[:, slope_axis], 0, 1)
    profile = 1 - np.abs(across * 2 - 1)
    if shape in {"pyramidal", "hipped"}:
        profile = np.minimum(
            profile,
            (1 - np.abs(np.clip(uv[:, 1 - slope_axis], 0, 1) * 2 - 1))
            * (1 if shape == "pyramidal" else max(lengths) / min(lengths)),
        )
    if shape == "skillion":
        profile = across
    relief = _roof_rise(tags)
    if relief is None:
        relief = min(height * 0.26, min(lengths) * 0.32)
    return top - min(relief, (top - bottom) * 0.7) * (1 - profile)


def _separate_touching_courtyards(poly):
    if not poly.interiors:
        return poly
    rings = [poly.exterior, *poly.interiors]
    tree = shapely.STRtree(rings)
    left, right = tree.query(rings, predicate="intersects")
    pairs = left < right
    if not pairs.any():
        return poly
    # A courtyard touching another ring at one point is legal on a map, but
    # extruding it puts four walls on one vertical edge. Close just the tip
    # inside the exterior footprint so the walls have distinct corners.
    contacts = shapely.intersection(tree.geometries[left[pairs]], tree.geometries[right[pairs]])
    patch = shapely.union_all(contacts).buffer(.003, quad_segs=1)
    return poly.union(patch.intersection(Polygon(poly.exterior)))


def prepare_building(poly, tags, survey, *, complete_footprint=True):
    if (
        not isinstance(poly, Polygon)
        or poly.is_empty
        or not poly.is_valid
        or poly.area < 0.01
    ):
        raise ValueError(
            "Expected a valid nonempty footprint polygon of at least 0.01 m²"
        )
    poly = _separate_touching_courtyards(poly)
    dome = None
    if (
        complete_footprint
        and tags.get("roof:shape") == "dome"
        and not poly.interiors
        and 8 <= len(poly.exterior.coords) - 1 <= 160
        and poly.equals(poly.convex_hull)
    ):
        xy, faces, boundary, dome = _dome_surface(poly)
    else:
        xy, faces, boundary = _triangulate(poly)
    border = xy[np.unique(boundary)]
    ground = np.asarray(survey.ground(border[:, 0], border[:, 1]), dtype=float)
    ground = ground[np.isfinite(ground)]
    if not len(ground):
        raise ValueError("No ground elevation for footprint")
    ground_base = float(np.quantile(ground, 0.12))
    min_h = _meters(tags.get("min_height"))
    if min_h is None:
        min_h = (_meters(tags.get("building:min_level")) or 0) * 3.2
    # Exteriors continue below the lowest observed grade on sloping streets.
    bottom = ground_base + min_h if min_h > 0 else float(np.min(ground)) - 0.15
    tag_height = _meters(tags.get("height"))
    if tag_height is None:
        levels = _meters(tags.get("building:levels"))
        if levels is not None:
            # OSM floor counts include any levels skipped below an elevated part.
            tag_height = levels * 3.2 + (_roof_rise(tags) or 0)
    sample_xy = _lattice(poly, max(1.25, math.sqrt(poly.area / 6500)))
    if not len(sample_xy):
        sample_xy = np.asarray(poly.representative_point().coords)
    rgbs, ndvi = _colors_at(survey, sample_xy)
    sampled_ground = np.asarray(survey.ground(*sample_xy.T), dtype=float)
    sampled_top = np.asarray(survey.surface(*sample_xy.T), dtype=float)
    observed = (
        np.isfinite(sampled_top)
        & np.isfinite(sampled_ground)
        & (sampled_top > sampled_ground + 1.4)
    )
    support = getattr(survey, "roof_support", None)
    if callable(support) and (supported := support(*sample_xy.T)) is not None:
        observed &= supported
    usable_color = observed & (ndvi < 0.28)
    roof_color = _rgb(tags.get("roof:colour"))
    color_source = "OSM roof colour tag" if roof_color is not None else "material prior"
    if roof_color is None and rgbs is not None and usable_color.sum() >= 4:
        values = rgbs[usable_color]
        values = values[
            np.all(np.isfinite(values), axis=1) & (np.max(values, axis=1) > 15)
        ]
        if len(values):
            roof_color = tuple(np.median(values, axis=0).astype(int))
            color_source = "median aerial RGB over supported roof samples"
    samples = RoofSamples(
        sample_xy[observed],
        sampled_ground[observed],
        sampled_top[observed],
        ndvi[observed],
    )
    material = {
        "brick": (155, 96, 75),
        "stone": (180, 170, 149),
        "limestone": (180, 170, 149),
        "concrete": (183, 181, 171),
        "glass": (110, 143, 149),
        "wood": (165, 139, 108),
        "metal": (151, 156, 155),
    }
    wall_color = _rgb(tags.get("building:colour")) or material.get(
        tags.get("building:material"), (195, 184, 163)
    )
    fallback = _fallback_top(poly, xy, tags, ground_base, bottom, tag_height)
    if dome is not None:
        rise = _roof_rise(tags)
        if rise is None:
            rise = (
                0.5
                * np.linalg.norm(
                    np.diff(
                        np.asarray(poly.minimum_rotated_rectangle.exterior.coords),
                        axis=0,
                    ),
                    axis=1,
                ).min()
            )
            if (
                _meters(tags.get("height")) is None
                and _meters(tags.get("building:levels")) is not None
            ):
                fallback += rise
        rise = min(rise, max(0, fallback.max() - bottom - 0.1))
        fallback = fallback - rise * (1 - dome)
    return Building(
        xy,
        faces,
        boundary,
        bottom,
        ground_base,
        tag_height,
        fallback,
        samples,
        wall_color,
        roof_color or (112, 112, 104),
        color_source,
        "mapped dome, estimated half-ellipsoid" if dome is not None else None,
    )


def roof_heights(building, policy, mask=None):
    if hasattr(policy, "resolve"):
        policy = policy.resolve(building, mask)
    source = building.samples
    eligible = (
        np.ones(len(source.xy), dtype=bool)
        if mask is None
        else np.array(mask, copy=True)
    )
    eligible &= source.ndvi < policy.canopy_threshold
    if eligible.sum() < 4:
        return building.fallback_top.copy(), "tag or height prior", int(eligible.sum())
    xy, h = source.xy[eligible], source.surface[eligible]
    # Reject isolated non-planar spikes. A supported tower or roof step survives because
    # the check uses neighbors on that structure instead of a building-wide height cutoff.
    tree = cKDTree(xy)
    _, neighborhood = tree.query(xy, k=min(9, len(xy)))
    local = np.median(h[neighborhood], axis=1)
    keep = np.abs(h - local) <= policy.outlier_m
    if keep.sum() >= 4:
        xy, h = xy[keep], h[keep]
        tree = cKDTree(xy)
    distances, idx = tree.query(building.xy, k=min(int(policy.neighbors), len(h)))
    weights = np.maximum(distances, 0.15) ** (-policy.distance_power)
    weights /= weights.sum(axis=1, keepdims=True)
    top = (h[idx] * weights).sum(axis=1)
    if policy.plane_blend > 0:
        delta = xy[idx] - building.xy[:, None, :]
        design = np.concatenate((delta, np.ones((*delta.shape[:2], 1))), axis=2)
        XtW = design.transpose(0, 2, 1) * weights[:, None, :]
        coeff = np.linalg.solve(
            XtW @ design + np.diag([0.1, 0.1, 1e-7]), (XtW @ h[idx][..., None])
        ).squeeze(-1)
        fit_error = np.sum(
            weights * np.abs(np.sum(design * coeff[:, None, :], axis=2) - h[idx]),
            axis=1,
        )
        reliable = (np.linalg.norm(coeff[:, :2], axis=1) < 2.0) & (
            fit_error < policy.outlier_m * 0.5
        )
        offset = np.clip(coeff[:, 2] - top, -1.8, 1.8)
        top += reliable * policy.plane_blend * offset
    return (
        np.maximum(top, building.bottom + 0.4),
        "airborne surface reconstruction",
        len(h),
    )


def shell(building, top):
    xy, roof, edge = building.xy, building.faces, building.boundary
    n = len(xy)
    top = np.maximum(building.bottom + 0.1, top)
    vertices = np.column_stack((xy[:, 0], top, xy[:, 1]))
    low = vertices.copy()
    low[:, 1] = building.bottom
    a, b = edge.T
    side1 = np.column_stack((b, a, a + n))
    side2 = np.column_stack((b, a + n, b + n))
    faces = np.vstack((roof, roof[:, ::-1] + n, side1, side2))
    mesh = trimesh.Trimesh(np.vstack((vertices, low)), faces, process=False)
    colors = np.tile((*building.wall_rgb, 255), (len(faces), 1)).astype(np.uint8)
    colors[: len(roof)] = (*building.roof_rgb, 255)
    mesh.visual.face_colors = colors
    return mesh


def build_building(
    poly, tags, survey, policy=DEFAULT_POLICY, *, complete_footprint=True
):
    building = prepare_building(
        poly, tags, survey, complete_footprint=complete_footprint
    )
    survey_end = getattr(survey, "provenance", {}).get("surface_survey_end_year")
    date = re.match(r"^(\d{4})(?:$|-)", tags.get("start_date", ""))
    predates = survey_end is not None and date is not None and int(date[1]) > survey_end
    if predates:
        top, source, count = building.fallback_top.copy(), "dated building height prior", 0
    else:
        top, source, count = roof_heights(building, policy)
    mesh = shell(building, top)
    return [("building", mesh)], {
        "roof_method": source,
        **(
            {"roof_profile": building.fallback_profile}
            if building.fallback_profile and source == "tag or height prior"
            else {}
        ),
        "roof_samples": int(count),
        **({"surface_predates_building": True} if predates else {}),
        "policy": policy.name,
        "roof_color": building.roof_color_source,
        "wall_color": "OSM tag or material prior",
        "facade": "exterior shell; unregistered openings unverified",
        "min_roof_elevation_m": float(top.min()),
        "max_roof_elevation_m": float(top.max()),
    }

def open_pillar_shelter(poly, tags, survey, mesh):
    """Construct an estimated post layout only for simple mapped open shelters."""
    if tags.get("amenity") != "shelter" or tags.get("building") != "roof":
        return None
    if any(k in tags for k in ("min_height", "building:min_level", "building:part", "wall", "walls", "support", "location")):
        return None
    if tags.get("layer", "0") not in {"0", "1"} or tags.get("level", "0") != "0":
        return None
    ring = poly.buffer(-0.30, join_style="mitre")
    if (poly.interiors or len(poly.exterior.coords) != 5 or ring.geom_type != "Polygon"
            or ring.is_empty or len(ring.exterior.coords) != 5
            or poly.area < 6 or poly.area / poly.minimum_rotated_rectangle.area < 0.97):
        return None
    corners = np.array(ring.exterior.coords[:-1])
    spans = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    if min(spans) < 1.5 or max(spans) > 10:
        return None
    count = len(mesh.vertices) // 2
    heights = mesh.vertices[:count, 1]
    if np.ptp(heights) > 0.001:
        return None
    underside = heights[0] - 0.25
    grade = survey.ground(*corners.T)
    if not np.isfinite(grade).all() or min(underside - grade) < 2.1:
        return None
    roof = mesh.copy()
    roof.vertices[count:, 1] = underside
    posts = []
    for (x, z), y in zip(corners, grade):
        bottom = y - 0.15
        post = trimesh.creation.cylinder(radius=0.09, height=underside-bottom, sections=12)
        post.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, (1,0,0)))
        post.apply_translation((x, (underside+bottom)/2, z))
        post.visual.face_colors = (113, 118, 115, 255)
        posts.append(post)
    return roof, trimesh.util.concatenate(posts)
