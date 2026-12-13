"""Fit Moffitt's surveyed rooftop enclosure and inject one native render mesh."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from shapely.geometry import Polygon

from benchmark_native import geometry_columns, once, read
from measure import BASE, FEATURE, LAZ, SITE, survey_points, wall_frames
from merge_checked_native import (additions, field, folder_body, index_layout, layout, open_mapping, scoped_ids,
                                  serialized, write_with_edits)
from probe import station_triangles, unpack, vertical_hits
from worldblox.studio import put_bytes
from worldblox.studio_preview import EXTENT_LIMIT, TRIANGLE_LIMIT, pack_corners

OUT = Path(__file__).resolve().parent
KEY = f"{FEATURE}-rooftop-enclosure"
NODE = f"r02_c03_{FEATURE}_rooftop-enclosure"
SOUTH_EDGE = FEATURE + "-e0002"
ROOF_NODE = f"r02_c03_{FEATURE}_0_0_0_building-roof-finish"
THICKNESS = 0.34
SIDE_NAMES = ("east", "north", "west", "south")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measure():
    points, classifications = survey_points()
    edge = wall_frames()[SOUTH_EDGE]
    station, height, depth = station_triangles(points, edge).T
    tops = (classifications != 2) & (height >= 98.65) & (height < 99.10)
    middle_station = (station > 15) & (station < 24)
    middle_depth = (depth > -29) & (depth < -19.2)
    sides = [
        (depth, station, middle_depth & (station > 13.5) & (station < 14.55), True),
        (station, depth, middle_station & (depth > -30.5) & (depth < -29.5), False),
        (depth, station, middle_depth & (station > 24.6) & (station < 25.6), True),
        (station, depth, middle_station & (depth > -18.55) & (depth < -17.65), False),
    ]
    equations, observations, fit_heights, check_heights = [], [], [], []
    for name, (along, across, region, station_side) in zip(SIDE_NAMES, sides, strict=True):
        withheld = np.floor(along).astype(int) % 3 == 0
        train = tops & region & ~withheld
        check = tops & region & withheld
        slope, intercept = np.polyfit(along[train], across[train], 1)
        normal = [1, -slope] if station_side else [-slope, 1]
        equations.append((normal, intercept))
        residual = abs(across[check] - (slope * along[check] + intercept))
        p90 = float(np.quantile(residual, .9))
        assert check.sum() >= 25 and p90 < .24
        observations.append(dict(side=name, fit_points=int(train.sum()), withheld_points=int(check.sum()),
                                 withheld_cross_track_p90_m=p90))
        fit_heights.extend(height[train])
        check_heights.extend(height[check])
    centerline = []
    for (norm1, offset1), (norm2, offset2) in zip(equations, equations[1:] + equations[:1]):
        centerline.append(np.linalg.solve([norm1, norm2], [offset1, offset2]))
    top = float(np.median(fit_heights))
    height_p90 = float(np.quantile(abs(np.array(check_heights) - top), .9))
    assert height_p90 < .14
    return edge, Polygon(centerline), top, observations, height_p90


def ring_triangles(ring, edge, bottom, top):
    # Offset the fitted centerlines equally on both sides and miter the corners.
    outer = np.asarray(ring.buffer(THICKNESS / 2, join_style="mitre").exterior.coords)[:-1]
    inner = np.asarray(ring.buffer(-THICKNESS / 2, join_style="mitre").exterior.coords)[:-1]
    assert len(inner) == len(outer) == 4
    indices = np.argmin(np.linalg.norm(np.asarray(ring.exterior.coords)[:4, None] - outer[None, :], axis=2), axis=1)
    outer = outer[indices]
    indices = np.argmin(np.linalg.norm(outer[:, None] - inner[None, :], axis=2), axis=1)
    assert len(set(indices)) == len(inner)
    inner = inner[indices]
    assert len(np.unique(outer, axis=0)) == 4
    bands = [outer, inner, outer, inner]
    vertices = []
    for loop, elevation in zip(bands, [bottom, bottom, top, top], strict=True):
        horizontal = np.asarray(edge["start"]) + loop @ np.asarray([edge["axis"], edge["outward"]])
        vertices.extend(np.column_stack((horizontal[:, 0], np.full(4, elevation), horizontal[:, 1])))
    quads = []
    for i in range(4):
        j = (i + 1) % 4
        quads.extend([(i,j,j+8,i+8), (j+4,i+4,i+12,j+12),
                      (i+8,j+8,j+12,i+12), (j,i,i+4,j+4)])
    faces = [(a,b,c) for a,b,c,_ in quads] + [(a,c,d) for a,_,c,d in quads]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.fix_normals()
    assert mesh.is_watertight and mesh.is_volume and mesh.euler_number == 0
    assert np.isclose(mesh.volume, (top-bottom) * THICKNESS * ring.length)
    return mesh.triangles, outer, inner


def mesh_row(triangles, scale, origin):
    pos = (triangles - origin) / scale
    bounds = pos.reshape(-1, 3)
    center = (bounds.min(0) + bounds.max(0)) / 2
    normals = trimesh.unitize(np.cross(pos[:, 1]-pos[:, 0], pos[:, 2]-pos[:, 0]))
    color = np.broadcast_to([118, 115, 108, 255], (*pos.shape[:2], 4))
    attrs = zip([pos-center, np.repeat(normals[:, None], 3, axis=1), triangles[..., [0,2]], color],
                ["<f4", "<f4", "<f4", "u1"], strict=True)
    payload, counts = pack_corners(attrs)
    assert pos.shape[0] <= TRIANGLE_LIMIT and np.ptp(bounds, axis=0).max() <= EXTENT_LIMIT
    row = dict(node=NODE, key=KEY, tile=None, chunk=1, center=center.tolist(),
               counts=counts, faces=len(pos), maps={}, doubleSided=False, walkable=False)
    return row, payload


def roof_contact(mapping, manifest, edge, rings, origin):
    row, = [row for row in manifest["meshes"] if row["node"] == ROOF_NODE]
    roof = (geometry_columns(row, unpack(mapping, row))[0] + row["center"])*manifest["metersPerStud"] + origin
    triangles = station_triangles(roof, edge)
    elevations = []
    for ring in rings:
        for start, end in zip(ring, np.roll(ring, -1, axis=0), strict=True):
            for fraction in np.linspace(0, 1, 9):
                elevations.extend([max(vertical_hits(triangles, *(start + fraction*(end-start))))])
    assert len(elevations) == 72 and np.ptp(elevations) < .01
    return elevations


def verify_untouched(source, candidate, edits):
    """Compare all unchanged spans and compute both file digests in one pass."""
    baseline_hash, candidate_hash = hashlib.sha256(), hashlib.sha256()
    left = right = 0
    unchanged = 0
    for lo, hi, replacement in [*sorted(edits), (len(source), len(source), b"")]:
        for offset in range(left, lo, 4 << 20):
            ref = source[offset:min(offset + (4 << 20), lo)]
            actual = candidate[right:right+len(ref)]
            assert actual == ref
            baseline_hash.update(ref)
            candidate_hash.update(actual)
            right += len(ref)
            unchanged += len(ref)
        assert candidate[right:right+len(replacement)] == replacement
        candidate_hash.update(replacement)
        baseline_hash.update(source[lo:hi])
        left, right = hi, right + len(replacement)
    assert right == len(candidate)
    return baseline_hash.hexdigest(), candidate_hash.hexdigest(), unchanged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--base-sha256", help="Independently measured digest of the v14 place")
    args = parser.parse_args()
    edge, ring, top, observations, height_error = measure()
    base = once(BASE).resolve()
    destination = OUT / "Moffitt Rooftop Enclosure Candidate.rbxlx"
    origin = np.asarray(read(BASE / "Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"])
    with open_mapping(base) as source:
        start, end, manifest = field(source, "manifest")
        assert read(base.with_name("conversion.json")) == {"place": base.name, **manifest}
        scale = manifest["metersPerStud"]
        bottom = 94.94
        triangles, outer, inner = ring_triangles(ring, edge, bottom, top)
        roof = roof_contact(source, manifest, edge, [outer, inner], origin)
        assert all(.015 <= height-bottom <= .06 for height in roof)
        assert top > max(roof) + 3.7
        row, payload = mesh_row(triangles, scale, origin)
        if args.check_only:
            print(json.dumps(dict(ring=list(ring.exterior.coords), top=top, roof_m=roof[0],
                                  holdout=observations, height_p90=height_error, recipe=row), indent=2))
            return

        assert args.base_sha256, "Pass the independently measured v14 SHA-256"
        assert not destination.exists()
        original = {**manifest, "meshes": manifest["meshes"][:]}
        manifest["meshes"].append(row)
        manifest["triangles"] += row["faces"]
        wrapper = ET.Element("geometry")
        put_bytes(wrapper, KEY, payload)
        insertion = folder_body(source, "Geometry")
        edits = [(start, end, serialized(manifest)), (insertion, insertion, ET.tostring(wrapper[0]))]
        staged = destination.with_suffix(".partial")
        try:
            write_with_edits(source, staged, edits)
            with open_mapping(staged) as patched:
                base_hash, patch_hash, matching_bytes = verify_untouched(source, patched, edits)
                assert base_hash == args.base_sha256
                _, _, decoded = field(patched, "manifest")
                assert decoded == manifest
                assert unpack(patched, row) == payload
                xyz, normals, uv, color = geometry_columns(row, unpack(patched, row))
                error = float(np.abs((xyz+row["center"])*scale+origin-triangles).max())
                assert error < 1e-5 and np.allclose(np.linalg.norm(normals, axis=-1), 1)
                assert np.isfinite(uv).all() and (color[..., 3] == 255).all()
                assert scoped_ids(index_layout(layout(source)), patched, None) == {}
                dry_main = {**original, "meshes": original["meshes"][:]}
                dry_edits, new_arrays, images, made = additions(
                    dry_main, original, decoded, source, source, patched,
                    {"nodes": FEATURE, "key": "campus-128"},
                )
                assert not dry_edits and not images and len(new_arrays) == len(made) == 1
                assert made[0]["node"] == NODE
            staged.rename(destination)
        finally:
            staged.unlink(missing_ok=True)

    area = SITE / "area-reviews/33"
    reopen = area / "moffitt-reopening.jpg"
    historic = area / "moffitt-odac.jpg"
    naip = Path(".cache/worldblox/survey/raw/naip-2022/24e46ae809798600/rgba-nir.tif")
    receipt = dict(
        status="verified_offline_native_readback", feature_id=FEATURE,
        base_path=str(base), base_sha256=base_hash,
        candidate_path=str(destination), candidate_sha256=patch_hash,
        merge_spec=dict(baseline=str(base), patch=str(destination), patch_sha256=patch_hash,
                        key="campus-128", nodes=FEATURE, source_receipt=str(OUT / "receipt.json")),
        affected_node_names=[NODE], recipe_keys=[KEY], affected_meshes=[row],
        changed_facade_placement_keys=[], merge_readback=made,
        sources=[
            dict(path=str(LAZ), sha256=digest(LAZ), survey="USGS CA_AlamedaCo_3_2021, cached UTM 10N crop"),
            dict(path=str(naip), role="2022 NAIP corroborates open four-sided rooftop enclosure",
                 local_preview="naip-24e46ae809798600.png"),
            dict(path=str(reopen), sha256=digest(reopen), capture_date="2026-08-24",
                 url="https://www.lib.berkeley.edu/about/news/moffitt-reopening",
                 role="South entry has three door groups beneath retained concrete canopy and fascia"),
            dict(path=str(historic), sha256=digest(historic),
                 url="https://odac.berkeley.edu/wayfinding/campus-buildings/moffitt-library",
                 role="Historical wide view identifies the same entry surround"),
            dict(path=str(SITE / "area-reviews/69/floor3.pdf"), document_date="2026-08",
                 url="https://live-lib-d9.pantheon.berkeley.edu/sites/default/files/moff-floorplan-3.pdf",
                 role="Floor 3 schematic supports entry order and orientation"),
        ],
        geometry=dict(frame_edge=SOUTH_EDGE, coordinates="station, outward depth in build-local meters",
                      enclosure_centerline_corners_m=list(ring.exterior.coords)[:-1],
                      wall_thickness_estimate_m=THICKNESS, top_navd88_m=top,
                      withheld_side_checks=observations, withheld_top_height_p90_m=height_error,
                      observation="Four narrow, near-level elevated return stripes enclose a lower roof. The NAIP crop shows the open center."),
        physical_contact=dict(host=ROOF_NODE, host_checks=len(roof), host_elevation_range_m=[min(roof),max(roof)],
                              mesh_bottom_navd88_m=bottom, penetration_range_m=[min(roof)-bottom,max(roof)-bottom],
                              new_collision=False, existing_collision_unchanged=True),
        verification=dict(command=f"replay.py --base-sha256 {base_hash} (see PLAN.md for environment)",
                          base_audit_note="The inherited campus-audit.json names v4. The v14 digest was measured independently with shasum -a 256, and packed manifest matched v14 conversion.json.",
                          readback_max_vertex_error_m=error,
                          out_of_scope_bytes_identical=matching_bytes,
                          preserved_payloads=["terrain", "paths", "collision", "existing meshes and images",
                                              "adjacent buildings", "runtime", "facade placements"]),
        held_details=["South entry station, recess, threshold, and jamb geometry lack as-built registration.",
                      "Interior rooftop equipment, material finish, and exact wall thickness are unresolved.",
                      "The rooftop geometry dates to archived survey evidence. The August 2026 photo does not show the roof.",
                      "Roblox Studio was not run."],
    )
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Verified {destination}\n{patch_hash}")


if __name__ == "__main__":
    main()
