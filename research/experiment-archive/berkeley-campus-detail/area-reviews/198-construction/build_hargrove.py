"""Add the documented Hargrove northeast corner sunshade to frozen V20."""
from hashlib import file_digest
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from shapely import Polygon, constrained_delaunay_triangles
from trimesh import Trimesh

from benchmark_native import geometry_columns
from merge_checked_native import (
    additions, apply_layout, field, folder_body, group_bytes, index_layout, layout,
    open_mapping, scoped_ids, serialized, write_with_edits,
)
from native_doe_north_portico import _native_blob, _verify_mesh
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners
from worldblox.terrain import TerrainFaces


OUT = Path(__file__).resolve().parent
CAMPUS = OUT.parents[1]
RELEASE = CAMPUS / "ground-photo-campus-v20-verified"
SOURCE = RELEASE / "Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx"
PATCH = OUT / SOURCE.name
GEOMETRY = RELEASE / "Rebuilt/geometry"
FROZEN = "45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94"
HOST = "r03_c06_w24025047_0_0_0_building"
NODE = HOST + "-northeast-wrap-sunshade"
KEY = "198-hargrove-northeast-wrap-sunshade"
NORTH_SASH = "facade-w24025047-0-1-5-2"
SCALE = .28
EAST_RUN = 4.03
NORTH_RUN = 1.80
PROJECTION = .34
THICKNESS = .075
PITCH = .29
BLADE_COUNT = 8


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def packed(mapping, row):
    return _native_blob(ET.fromstring(group_bytes(mapping, "Geometry", row["key"])))


def vertices(mapping, row):
    return (geometry_columns(row, packed(mapping, row))[0] + row["center"]) * SCALE


def controls(mapping, rows):
    wall = vertices(mapping, rows[HOST + "-wall-finish"])
    roof = vertices(mapping, rows[HOST + "-roof-finish"])
    glazing = vertices(mapping, rows[HOST + "-east-glazing"])
    # Identify the V20 roofline corner and the next vertex along each connected wall.
    corner_guess = np.array([182.551, 50.285, 125.802])
    unique = np.unique(wall.reshape(-1, 3), axis=0)
    nearest = unique[np.argmin(np.linalg.norm(unique - corner_guess, axis=1))]
    assert np.linalg.norm(nearest - corner_guess) < .10, nearest
    corner = nearest[[0, 2]]
    # The east anchor is farther down the same face and the north anchor is its first mapped break.
    east_guess = np.array([185.09, 50.2724, 136.01])
    north_guess = np.array([181.532, 50.356, 125.975])
    nearest_two = np.array([unique[np.argmin(np.linalg.norm(unique - p, axis=1))]
                            for p in (east_guess, north_guess)])
    assert np.max(np.linalg.norm(nearest_two - [east_guess, north_guess], axis=1)) < .10, nearest_two
    directions = nearest_two[:, [0, 2]] - corner
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    top = glazing[..., 1].max()
    assert abs(top - 47) < .001
    near_roof = np.linalg.norm(roof[..., [0, 2]] - corner, axis=-1) < EAST_RUN + .5
    return corner, directions, top, float(roof[..., 1][near_roof].min())


def blade_footprint(corner, directions):
    east, north = directions
    normals = np.array([[east[1], -east[0]], [-north[1], north[0]]])
    assert normals[0, 0] > .9 and normals[1, 1] < -.9
    runs = np.array([EAST_RUN, NORTH_RUN])[:, None] * directions
    back, front = -.025, PROJECTION

    def miter(offset):
        return corner + np.linalg.solve(normals, [offset, offset])

    points = np.array([
        corner + runs[0] + back * normals[0], miter(back),
        corner + runs[1] + back * normals[1], corner + runs[1] + front * normals[1],
        miter(front), corner + runs[0] + front * normals[0],
    ])
    poly = Polygon(points)
    assert poly.is_valid and poly.area > 2
    return poly if poly.exterior.is_ccw else Polygon(points[::-1])


def make_blades(footprint, bottom):
    outline = np.array(footprint.exterior.coords[:-1])
    caps = [np.asarray(face.exterior.coords[:3])
            for face in constrained_delaunay_triangles(footprint).geoms]
    faces = []
    for index in range(BLADE_COUNT):
        low = bottom + index * PITCH
        high = low + THICKNESS

        def xyz(points, elevation):
            return np.column_stack((points[:, 0], np.full(len(points), elevation), points[:, 1]))

        for cap in caps:
            if not Polygon(cap).exterior.is_ccw:
                cap = cap[::-1]
            faces.extend((xyz(cap, low), xyz(cap[::-1], high)))
        for a, b in zip(outline, np.roll(outline, -1, axis=0), strict=True):
            quad = np.array([[a[0], low, a[1]], [a[0], high, a[1]],
                             [b[0], high, b[1]], [b[0], low, b[1]]])
            faces.extend((quad[[0, 1, 2]], quad[[0, 2, 3]]))
    return np.asarray(faces)


def placement_bounds(mapping, rows, record):
    kit = vertices(mapping, rows["Kit-" + record["kit"]])
    along = np.array(record["along"])
    outward = np.array([along[1], -along[0]])
    flat = (np.array(record["xyz"])[[0, 2]]
            + kit[..., :1] * record["widthScale"] * along
            + kit[..., 2:] * record.get("depthScale", 1) * outward)
    heights = kit[..., 1] * record.get("heightScale", 1) + record["xyz"][1]
    return Polygon(flat.reshape(-1, 2)).convex_hull, heights.min(), heights.max()


def main():
    assert digest(SOURCE) == FROZEN
    manifest = json.loads((GEOMETRY / "manifest.json").read_text())
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    with open_mapping(SOURCE) as baseline:
        start, end, old = field(baseline, "manifest")
        assert old["metersPerStud"] == manifest["meters_per_stud"] == SCALE
        rows = {row["node"]: row for row in old["meshes"] if row["node"].startswith((HOST, "Kit-"))}
        corner, directions, glazing_head, roof_low = controls(baseline, rows)
        footprint = blade_footprint(corner, directions)
        bottom = glazing_head + .07
        faces = make_blades(footprint, bottom)
        top = float(faces[..., 1].max())
        assert top < roof_low - .5
        tile = next(row for row in manifest["tiles"] if row["id"] == "r03_c06")
        bounds = np.array(tile["bounds_east_south_m"])
        ground = TerrainFaces(bounds, np.load(GEOMETRY / "terrain/r03_c06.npy"))
        sample_points = corner + origin[[0, 2]] - directions * np.array([[.75], [1.25]])
        assert np.all(sample_points > bounds[:2]) and np.all(sample_points < bounds[2:])
        elevations = ground.height(sample_points)
        assert np.isfinite(elevations).all() and bottom + origin[1] - elevations.max() > 4

        placements = index_layout(layout(baseline))
        retired = {}
        overlap = {}
        local_placements = {key: record for key, (_, record) in placements.items()
                            if record.get("feature") == "w24025047"}
        assert len(local_placements) == 126
        for placement, record in local_placements.items():
            kit_plan, lo, hi = placement_bounds(baseline, rows, record)
            plan_area = footprint.intersection(kit_plan).area
            if plan_area > .001 and lo < top and hi > bottom:
                overlap[placement] = plan_area
                retired[placement] = placements[placement], None
        assert set(retired) == {NORTH_SASH}, overlap

        studs = faces / SCALE
        center = (studs.min(axis=(0, 1)) + studs.max(axis=(0, 1))) / 2
        normals = np.cross(studs[:, 1] - studs[:, 0], studs[:, 2] - studs[:, 0])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        blob, counts = pack_corners([
            (studs - center, "<f4"), (np.repeat(normals[:, None], 3, axis=1), "<f4"),
            (np.zeros((*studs.shape[:2], 2)), "<f4"),
            (np.broadcast_to([65, 45, 38, 255], (*studs.shape[:2], 4)), "u1"),
        ])
        row = dict(node=NODE, key=KEY, center=center.tolist(), counts=counts, maps={},
                   tile=None, chunk=1, faces=len(faces), doubleSided=False, walkable=False)
        _verify_mesh(row, blob, old)
        meta = {**old, "meshes": [*old["meshes"], row], "triangles": old["triangles"] + len(faces)}
        folder = ET.Element("Geometry")
        put_bytes(folder, KEY, blob)
        pos = folder_body(baseline, "Geometry")
        edits = [(start, end, serialized(meta)), (pos, pos, ET.tostring(folder[0])),
                 *apply_layout(baseline, retired)]
        write_with_edits(baseline, PATCH, edits)
        spec = dict(key=KEY, baseline=str(SOURCE), patch=str(PATCH), patch_sha256=digest(PATCH),
                    nodes="^" + re.escape(NODE) + "$")
        if retired:
            spec["placements"] = "^" + re.escape(NORTH_SASH) + "$"
        with open_mapping(PATCH) as result:
            actual = field(result, "manifest")[2]
            assert actual == meta
            assert packed(result, row) == blob
            decoded = vertices(result, row)
            error = float(np.abs(decoded - faces).max())
            assert error < .000001
            closed = Trimesh(vertices=decoded.reshape(-1, 3),
                             faces=np.arange(decoded.size // 3).reshape(-1, 3))
            assert closed.is_watertight and closed.is_winding_consistent
            assert closed.body_count == BLADE_COUNT and closed.volume > 0
            assert scoped_ids(placements, result, spec.get("placements")) == retired
            _, _, _, transfer = additions(old, old, actual, baseline, baseline, result, spec)
            assert [item["node"] for item in transfer] == [NODE]
            before = after = 0
            for a, b, replacement in sorted(edits):
                length = a - before
                assert baseline[before:a] == result[after:after + length]
                after += length
                assert result[after:after + len(replacement)] == replacement
                after += len(replacement)
                before = b
            assert baseline[before:] == result[after:]

    assert digest(SOURCE) == FROZEN
    (OUT / "conversion.json").write_text(json.dumps({"place": PATCH.name, **meta}) + "\n")
    receipts = {
        "status": "native_mesh_verified", "feature_id": "w24025047", "base_sha256": FROZEN,
        "merge_spec": spec, "merge_transfer": transfer,
        "before": "Upper corner had the installed east glazing and no continuous horizontal sunshade.",
        "sources": {
            "university_accessibility": "https://odac.berkeley.edu/wayfinding/campus-buildings/hargrove-music-library",
            "primary_ground_photo": str(CAMPUS / "accessibility-photos/4ca5e3daea3c3d0224.jpg"),
            "opposite_corner_comparison": str(CAMPUS / "accessibility-photos/313112a38a648994dd.jpg"),
            "building_outline": "https://www.openstreetmap.org/way/24025047",
            "prior_entrance_controls": str(OUT.parent / "94-construction/receipt.json"),
            "world_frame": str(GEOMETRY / "manifest.json"),
        },
        "geometry_readback": {
            "triangles": len(decoded), "blades": BLADE_COUNT,
            "corner_assembled_east_south_m": corner.tolist(),
            "wall_run_directions_east_south": directions.tolist(),
            "footprint_assembled_east_south_m": list(footprint.exterior.coords),
            "wall_run_east_north_m": [EAST_RUN, NORTH_RUN],
            "pitch_m": PITCH, "thickness_m": THICKNESS, "outward_projection_m": PROJECTION,
            "assembled_elevation_by_blade_m": [[float(part[..., 1].min()), float(part[..., 1].max())]
                                                     for part in np.split(decoded, BLADE_COUNT)],
            "packed_aabb_assembled_m": [decoded.min(axis=(0, 1)).tolist(), decoded.max(axis=(0, 1)).tolist()],
            "glazing_head_m": glazing_head, "lowest_nearby_roof_vertex_m": roof_low,
            "terrain_sample_positions_projected_m": sample_points.tolist(),
            "terrain_sample_elevations_m": elevations.tolist(), "stock_overlap_square_m": overlap,
            "hargrove_stock_placements_checked": len(local_placements),
            "glazing_clearance_m": bottom - glazing_head, "roof_clearance_m": roof_low - top,
            "removed_stock_placements": list(retired), "max_pack_error_m": error,
        },
        "observed_checks": ["Frozen base hash before and after", "Native array decode and metre readback with eight closed, consistently wound bodies",
                            "Roof clearance and sampled terrain separation", "Scoped merge transfer",
                            "Byte comparison of all ranges outside declared edits"],
        "limits": ["The ground photo supports a stepped stack of dark slats returning onto the north face above the corner glazing. The blade count and dimensions are an interpretation of the uncalibrated image; the top is partly cropped.",
                   "The stock opening on the north side is only retired if it overlaps the shade. North glazing construction is outside this patch.",
                   "Offline native checks only. Studio rendering and player traversal were untested."],
    }
    (OUT / "receipt.json").write_text(json.dumps(receipts, indent=2) + "\n")
    print(json.dumps(receipts["geometry_readback"], indent=2))


if __name__ == "__main__":
    main()
