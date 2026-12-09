"""Fit two Sather Gate lanterns using ground-photo observations and a surveyed host."""

import json
from pathlib import Path

import numpy as np
import trimesh

from surveyed_crossings import checksum
from worldblox.export import linear_colors

PHOTO_URL = (
    "https://commons.wikimedia.org/wiki/File:"
    "Sather_Gate_-_University_of_California,_Berkeley_-_DSC04925.JPG"
)
PHOTO_SHA256 = "5a67989a94c6a802cb5fa8eec875f5f92d16c966443f111a350a56b8c07e2e88"
SURVEY_HASHES = {
    "frame.json": "e078bc8eb02426c0dbd7f4977dfe6ddcd29d5a8e0d2c589ae23ca0170b80affb",
    "primary-ground.npy": "7f78b349296418ddcbf6df2e541a694dedd3abd6e47771310312297c7409da83",
    "primary-surface.npy": "6d0b97dc2c118ce1631a0d2f2bcf2d907e20154e09e009576b6e0453b25915fd",
    "older-surface.npy": "65fa2dbf829f8060a80930ec3d83e072c176883e4dc3ef626c342ed5275ba465",
}
GATE_NODE = "r03_c04_mapped_gate_288992419"
CAPITAL_HEIGHT = 5.16
SUMMIT_HEIGHT = 7.0152
STONE = (194, 183, 160)
BRONZE = (79, 118, 104)
TRIM = (126, 159, 140)

# Original pixel observations of the 960 × 640 derivative of the CC0 Daderot
# photograph (15 Nov 2013). Values are capital, finial, globe top, globe bottom.
PHOTO_CONTROLS = {
    "east": (244, 154, 176, 224),
    "west": (286, 210, 228, 266),
}


def _color(mesh, rgb):
    mesh.visual.vertex_colors = linear_colors(np.array([[*rgb, 255]], dtype=np.uint8))[0]
    return mesh


def _frustum(start_size, end_size, start_y, end_y):
    corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
    start, end = corners * start_size / 2, corners * end_size / 2
    vertices = np.vstack([
        np.c_[start[:, 0], np.full(4, start_y), start[:, 1]],
        np.c_[end[:, 0], np.full(4, end_y), end[:, 1]],
    ])
    return trimesh.Trimesh(vertices=vertices, faces=(), process=False).convex_hull


def _lantern_meshes(size, cut_height, summit, center_y, radius):
    capital = CAPITAL_HEIGHT
    pedestal = [
        _color(_frustum(size * 0.90, size * 1.15, cut_height - 0.005, 5.025), STONE),
        _color(_frustum(size * 1.15, size * 1.15, 5.025, 5.105), STONE),
        _color(_frustum(size * 1.15, size, 5.105, capital), STONE),
    ]
    low, high = center_y - radius * 0.98, center_y + radius * 0.98
    core = _color(trimesh.creation.cylinder(0.18, low - capital + 0.07), BRONZE)
    core.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    core.apply_translation([0, (capital + low) / 2, 0])
    pedestal.append(core)

    for angle in np.linspace(0, 2 * np.pi, 4, endpoint=False):
        direction = np.array([np.cos(angle), 0, np.sin(angle)])
        control = [
            direction * 0.38 + [0, capital, 0],
            direction * 0.23 + [0, capital + 0.09, 0],
            direction * 0.13 + [0, capital + 0.22, 0],
            direction * 0.13 + [0, low - 0.025, 0],
        ]
        for start, end in zip(control, control[1:]):
            brace = trimesh.creation.cylinder(radius=0.038, segment=[start, end], sections=10)
            pedestal.append(_color(brace, BRONZE))

    # The preview uses shaded opaque glass with no image pixels.
    glass = trimesh.creation.icosphere(subdivisions=3, radius=radius)
    glass.vertices[:, 1] *= 0.98
    light = np.clip((glass.vertices @ np.array([-0.25, 0.9, 0.28])) / radius, 0, 1)
    tint = np.rint([72, 90, 96] + light[:, None] * [23, 29, 31]).astype(np.uint8)
    glass.visual.vertex_colors = linear_colors(np.c_[tint, np.full(len(light), 255, dtype=np.uint8)])
    ribs = []
    for axis in ([1, 0, 0], [0, 1, 0], None):
        band = trimesh.creation.torus(
            radius, 0.029 if axis is None else 0.039, major_sections=48, minor_sections=8
        )
        if axis is not None:
            band.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, axis))
        band.vertices[:, 1] *= 0.98
        ribs.append(_color(band, TRIM))
    for piece in (glass, *ribs):
        piece.apply_translation([0, center_y, 0])

    collar = trimesh.creation.cylinder(
        radius=0.17, segment=[[0, high - 0.02, 0], [0, high + 0.06, 0]], sections=16
    )
    pin = trimesh.creation.cylinder(
        radius=0.085, segment=[[0, high + 0.035, 0], [0, summit - 0.09, 0]], sections=12
    )
    finial = _color(trimesh.creation.icosphere(subdivisions=2, radius=0.06), TRIM)
    finial.vertices[:, 1] *= 1.50
    finial.apply_translation([0, summit - 0.085, 0])
    metal = trimesh.util.concatenate([*pedestal, *ribs, _color(collar, BRONZE), _color(pin, TRIM), finial])
    return metal, glass


def _survey_error(meshes, points):
    _, distance, _ = trimesh.util.concatenate(meshes).nearest.on_surface(points)
    return {
        "median_m": float(np.median(distance)),
        "p90_m": float(np.quantile(distance, 0.90)),
        "within_25cm": int(np.count_nonzero(distance < 0.25)),
    }


def _portal_hits(meshes, center, axis, cross, left, right):
    stations = np.linspace(left + 1.25, right - 1.25, 21)
    along_gate = np.array([axis[0], 0, axis[1]])
    cross_gate = np.array([cross[0], 0, cross[1]])
    eyes = center + stations[:, None] * cross_gate - along_gate * 2 + [0, 1.65, 0]
    hits, which, _ = trimesh.util.concatenate(meshes).ray.intersects_location(
        eyes, np.tile(along_gate, (len(eyes), 1)), multiple_hits=False
    )
    return int(np.count_nonzero(np.linalg.norm(hits.reshape(-1, 3) - eyes[which], axis=1) < 4))


def apply_ground_photo_gate(scene, gate_receipt, survey_dir, origin):
    """Apply the two central lanterns in the surveyed native assembly frame."""
    node = gate_receipt.get("node")
    if gate_receipt.get("status") != "fitted" or node != GATE_NODE or node not in scene.graph.nodes_geometry:
        raise ValueError("The ground-photo fit requires the surveyed Berkeley Sather Gate host")

    survey_dir = Path(survey_dir)
    for filename, expected in SURVEY_HASHES.items():
        path = survey_dir / filename
        if not path.is_file() or checksum(path) != expected:
            raise ValueError(f"The Sather Gate source changed: {filename}")
    source_frame = json.loads((survey_dir / "frame.json").read_text())
    host_survey = {name: digest for name, digest in SURVEY_HASHES.items() if name != "older-surface.npy"}
    if gate_receipt["frame"] != source_frame or gate_receipt["source_sha256"] != host_survey:
        raise ValueError("The Sather Gate receipt does not match the ground-photo survey frame")

    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("The Sather Gate assembly origin must be a finite east/up/south vector")
    center, axis, cross = (np.asarray(source_frame[key]) for key in ("center", "axis", "cross"))
    ground = float(gate_receipt["ground_m"])
    piers = gate_receipt["piers"]
    stations = tuple(pier["station_m"] for pier in piers)
    if (
        len(piers) != 2
        or not np.allclose(stations, [-6.47544257, 3.39508320], rtol=0, atol=1e-6)
        or not np.isclose(ground, 82.58, rtol=0, atol=1e-6)
        or any(not np.isclose(pier["summit_m"], SUMMIT_HEIGHT, rtol=0, atol=1e-6) for pier in piers)
    ):
        raise ValueError("The Sather Gate pier stations or survey elevations changed")

    base = np.array([center[0], ground, center[1]]) - origin
    transform = np.eye(4)
    transform[[0, 2], 0] = cross
    transform[[0, 2], 2] = axis
    transform[:3, 3] = base
    matrix, geometry_name = scene.graph[node]
    host = scene.geometry[geometry_name].copy()
    host.apply_transform(matrix)
    triangles = host.triangles
    colors = host.visual.vertex_colors[host.faces]
    local = (triangles - base) @ transform[:3, :3]
    stone = (colors == [169, 159, 141, 255]).all(axis=(1, 2))
    cut_height = SUMMIT_HEIGHT * 12 / 17
    bottom = local[:, :, 1].min(axis=1)
    top = local[:, :, 1].max(axis=1)
    cut = stone & (bottom > cut_height - 1e-5) & (top > cut_height + 1e-5)
    if len(triangles) != 3008 or cut.sum() != 268 or bottom[cut].min() < 4.9:
        raise ValueError("The Sather Gate upper stone triangles do not match the verified host")
    retained = host.copy()
    retained.update_faces(~cut)
    retained.remove_unreferenced_vertices()

    primary = np.load(survey_dir / "primary-surface.npy")
    heldout = np.load(survey_dir / "older-surface.npy")
    stone_vertices = local[stone].reshape(-1, 3)
    fixtures, controls, heldout_points = {}, [], []
    for pier, station in zip(PHOTO_CONTROLS, stations, strict=True):
        cap_px, finial_px, globe_top_px, globe_bottom_px = PHOTO_CONTROLS[pier]
        finials = _pier_returns(primary, station, ground, lower=6.8)
        independent = _pier_returns(heldout, station, ground, lower=CAPITAL_HEIGHT)
        section = stone_vertices[
            (abs(stone_vertices[:, 0] - station) < 0.87)
            & (abs(stone_vertices[:, 1] - cut_height) < 1e-5)
        ]
        if len(finials) < 6 or not len(independent) or len(section) < 4:
            raise ValueError(f"The Sather Gate {pier} fixture has insufficient survey support")

        cross_gate, along_gate = np.median(finials[:, :2], axis=0)
        size = np.clip(np.ptp(section[:, [0, 2]], axis=0), 0.83, 1.35)
        scale = (SUMMIT_HEIGHT - CAPITAL_HEIGHT) / (cap_px - finial_px)
        globe_center = CAPITAL_HEIGHT + (cap_px - (globe_top_px + globe_bottom_px) / 2) * scale
        radius = (globe_bottom_px - globe_top_px) * scale / 2
        lantern = _lantern_meshes(size, cut_height, SUMMIT_HEIGHT, globe_center, radius)
        for label, mesh in zip(("metal", "glass"), lantern, strict=True):
            mesh.apply_translation([cross_gate, 0, along_gate])
            mesh.apply_transform(transform)
            fixtures[f"{node}_globe_{pier}_{label}"] = mesh
        heldout_points.append(np.c_[independent[:, 0], independent[:, 2] - ground, independent[:, 1]])
        controls.append({
            "pier": pier,
            "pixel_y_cap_finial_globe_top_bottom": PHOTO_CONTROLS[pier],
            "primary_finial_return_count": len(finials),
            "center_cross_along_m": [float(cross_gate), float(along_gate)],
            "globe_diameter_estimate_m": 2 * radius,
            "globe_center_height_estimate_m": globe_center,
        })

    adjusted = [retained, *fixtures.values()]
    points = trimesh.transform_points(np.vstack(heldout_points), transform)
    before = _survey_error([host], points)
    after = _survey_error(adjusted, points)
    original_clearance = _portal_hits([host], base, axis, cross, *stations)
    adjusted_clearance = _portal_hits(adjusted, base, axis, cross, *stations)
    if original_clearance or adjusted_clearance or after["within_25cm"] != len(points):
        raise ValueError("The Sather Gate photo fit failed clearance or independent survey checks")
    if any(name in scene.graph.nodes or name in scene.geometry for name in fixtures):
        raise ValueError("The Sather Gate lantern node names already exist")
    if sum(scene.graph[name][1] == geometry_name for name in scene.graph.nodes_geometry) != 1:
        raise ValueError("The surveyed Sather Gate host geometry is unexpectedly shared")

    scene.delete_geometry(geometry_name)
    scene.add_geometry(retained, node_name=node, geom_name=geometry_name)
    for name, mesh in fixtures.items():
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    return {
        "status": "fitted central lanterns",
        "photo": {"url": PHOTO_URL, "credit": "Daderot, 15 November 2013, CC0", "sha256": PHOTO_SHA256},
        "survey_sha256": SURVEY_HASHES.copy(),
        "root_node": node,
        "fixture_nodes": list(fixtures),
        "lower_stone_and_arch_triangles_retained": len(retained.faces),
        "upper_stone_triangles_replaced": int(cut.sum()),
        "portal_rays": {"samples": 21, "blocked_before": original_clearance, "blocked_after": adjusted_clearance},
        "independent_survey": {"point_count": len(points), "before": before, "after": after},
        "photo_controls": controls,
        "coverage": "Two central lanterns; opaque glass proxy and approximate scrollwork derived from one ground image",
    }


def _pier_returns(cloud, station, ground, *, lower):
    return cloud[
        (abs(cloud[:, 0] - station) < 0.78)
        & (abs(cloud[:, 1] + 0.25) < 0.64)
        & (cloud[:, 2] > ground + lower)
        & (cloud[:, 2] < ground + 7.2)
    ]
