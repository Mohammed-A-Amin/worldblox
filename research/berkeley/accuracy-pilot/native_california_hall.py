"""Apply three registered ground-photo openings to California Hall's west shell."""

import numpy as np
import shapely
from shapely import STRtree, box
from shapely.affinity import scale
import trimesh

from facade_detail import DETAIL_PREFIX, cut_openings
from realism_study import read
from surveyed_crossings import checksum
from worldblox.architectural_facade import WallFrame, panel, returns
from worldblox.architectural_materials import metric_uv

FEATURE = "w24024512"
WEST_WALL = FEATURE + "-0-2"
EDGE = FEATURE + "-e0002"
SOURCE_HASHES = {
    "edges.json": "2a5fa47d0a3da6b0789f4d15fa1464695f11c7e9a67199db8d236c5d2dbb770b",
    "primary_lidar.npz": "0a896d6cc37d3fec4b6e282f25fca93f105984cabd98acae1a6fb8da15f196b9",
    "evaluation_only_lidar.npz": "461d78d9b7624d90abcfc11c4e6193742676f2836c1ffd8273a1358a75d30ee7",
}
PHOTOS = (
    {
        "file": "commons-0.jpg",
        "url": "https://commons.wikimedia.org/wiki/File:California_Hall_(Berkeley,_CA).JPG",
        "date": "2009-04-26, EXIF",
        "credit": "Sanfranman59, CC BY-SA 3.0",
        "sha256": "c04b0e751777141c7bac7f025c7d9db2a94ff513b74c64012f288996a945876e",
    },
    {
        "file": "commons-1.jpg",
        "url": "https://commons.wikimedia.org/wiki/File:California_Hall.JPG",
        "date": "2006-04-21, EXIF",
        "credit": "Public domain per Commons file record",
        "sha256": "0b3dc6f4f6f4d2a54f495c0cd3880daff413b4262b0f5a87bd38c1974d5c436d",
    },
)

# The 2009 camera was fitted to surveyed hoods and terrain. Level aperture
# heads and sills are medians of photographed corners in the mapped wall frame.
SURVEY_OPENINGS = (
    (29.4309, 90.7507, 30.3618, 92.7613),
    (31.1529, 90.7507, 32.0490, 92.7613),
    (32.8493, 90.7507, 33.7727, 92.7613),
)
REVEAL_DEPTH = -0.22


def _verified_source(path, expected):
    if not path.is_file() or checksum(path) != expected:
        raise ValueError(f"California Hall photo/survey source changed: {path}")
    return path


def _window_parts(frame, openings):
    reveal, glaze, sash = [], [], []
    for opening in openings:
        back = scale(opening, xfact=0.88, yfact=0.93, origin="center")
        reveal.append(returns(
            frame, opening.exterior.coords, 0, REVEAL_DEPTH, "granite",
            rear_ring=back.exterior.coords,
        ))
        glaze.append(panel(frame, back, REVEAL_DEPTH, "glass"))
        x0, y0, x1, y1 = back.bounds
        for fraction in (0.35, 0.65):
            y = y0 + (y1 - y0) * fraction
            sash.append(panel(frame, box(x0, y - 0.022, x1, y + 0.022), REVEAL_DEPTH + 0.012, "metal"))
    return {
        role: metric_uv(trimesh.util.concatenate(group), role)
        for role, group in (("granite", reveal), ("glass", glaze), ("metal", sash))
    }


def _covered_module(module, frame, templates, mask):
    if module["wall"] != WEST_WALL:
        return False
    template = templates[module["kit"]]
    recess = templates.get(DETAIL_PREFIX + module["kit"], template)
    lower = np.minimum(template.bounds[0, :2], recess.bounds[0, :2])
    upper = np.maximum(template.bounds[1, :2], recess.bounds[1, :2])
    dims = [module.get("widthScale", 1), module.get("heightScale", 1)]
    station, elevation = frame.project([module["xyz"]])[0, :2]
    bounds = np.stack((lower, upper)) * dims + [station, elevation]
    return mask.intersection(box(*bounds.ravel())).area > 1e-6


def prepare_california_hall(scene, manifest, walls, placed, templates, observations, photo_dir):
    """Apply the three apertures after layout and before the common facade cutter."""
    for filename, digest in SOURCE_HASHES.items():
        _verified_source(observations / filename, digest)
    for photo in PHOTOS:
        _verified_source(photo_dir / photo["file"], photo["sha256"])
    edge = read(observations / "edges.json")["features"][EDGE]
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    start = np.asarray(edge["start"]) - origin[[0, 2]]
    along = np.asarray(edge["axis"])
    end = start + along * edge["length_m"]
    wall, = (row for row in walls if row["feature"] == FEATURE and row["id"] == WEST_WALL)
    frame = WallFrame.from_edge(*wall["assembly_edge_m"])
    endpoints = np.asarray(wall["assembly_edge_m"])
    edge_error = np.linalg.norm(endpoints - [start, end], axis=1).max()
    if frame.along @ along < 0.99998 or edge_error > 0.12:
        raise ValueError("California Hall native west wall differs from the photographed survey edge")
    shift = (start - frame.start) @ frame.along
    scale_along = along @ frame.along
    openings = [
        box(shift + x0 * scale_along, y0 - origin[1], shift + x1 * scale_along, y1 - origin[1])
        for x0, y0, x1, y1 in SURVEY_OPENINGS
    ]
    mask = shapely.union_all(openings)
    if len(shapely.get_parts(mask)) != 3:
        raise ValueError("California Hall photo apertures overlap")
    prefix = f"{wall['tile']}_{FEATURE}_0_"
    host, = (node for node in scene.graph.nodes_geometry if node.startswith(prefix) and node.endswith("_building"))
    pose, key = scene.graph[host]

    # One polygonal entry lets the stock merger add all three cutouts to the
    # existing native wall plane in a single pass.
    cutters = [(frame, [mask], STRtree([mask]))]
    _, cut_area = cut_openings(scene.geometry[key], pose, cutters)
    if abs(cut_area - mask.area) > 0.002 * mask.area:
        raise ValueError("California Hall photo apertures exceed their native wall support")
    remove = {item["id"] for item in placed if _covered_module(item, frame, templates, mask)}
    meshes = _window_parts(frame, openings)
    for role, mesh in meshes.items():
        name = f"{prefix}ground_photo_{role}"
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    placed[:] = [item for item in placed if item["id"] not in remove]
    return prefix, cutters, {
        "feature": FEATURE,
        "wall": WEST_WALL,
        "edge": EDGE,
        "photos": list(PHOTOS),
        "survey_sha256": SOURCE_HASHES.copy(),
        "windows": 3,
        "opening_bounds_survey_station_navd88_m": SURVEY_OPENINGS,
        "second_photo_corner_agreement_m": {"count": 12, "median": 0.0772, "p90": 0.1047, "max": 0.1247},
        "replaced_wall_m2": mask.area,
        "removed_module_ids": sorted(remove),
        "prior_modules_removed": len(remove),
        "mesh_triangles": {role: len(mesh.faces) for role, mesh in meshes.items()},
        "surveyed_wall_offset_from_host_m": -0.649,
        "modeled_reveal_depth_m": abs(REVEAL_DEPTH),
    }
