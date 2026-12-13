"""Open the measured Li Ka Shing canopy while preserving native collision."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.parsers import expat

import numpy as np
from shapely.geometry import MultiPoint
import trimesh

from benchmark_native import geometry_columns, virtual_blobs
from merge_checked_native import (
    additions, field, folder_body, group_bytes, index_layout, layout, once, open_mapping, packed_group,
    scoped_ids, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_corners, pack_node, put_bytes

CAMPUS = Path("build/berkeley-campus-detail")
BASE = CAMPUS / "ground-photo-campus-v14-verified"
OUT = CAMPUS / "area-reviews/112-construction"
CANDIDATE = OUT / "Li Ka Shing - Open Canopy.rbxlx"
HOST = "r01_c01_w431328514_0_0_0_building"
WING = "r02_c01_w669491486_0_0_0_building"
NODE = WING + "-open-canopy"
ARCHIVE = Path("research/transfer/entrance-relief/li-ka-open-roof.json")
DECK = 80.69999694824219
SCALE = .28
FINS = (2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21)
STOCK = {
    f"facade-w669491486-0-{wall}-{bay}-{story}"
    for wall, bay in ((1, 0), (8, 1)) for story in (1, 2, 3)
}


def columns(mapping, row):
    arrays = ET.Element("Geometry")
    arrays.append(ET.fromstring(group_bytes(mapping, "Geometry", row["key"])))
    return geometry_columns(row, virtual_blobs(arrays)[row["key"]])


def group(arrays):
    item, = arrays
    return ET.tostring(item, encoding="utf-8")


def replace_surface(mapping, row, original, new):
    metadata = deepcopy(row)
    values = [(column, "<f4") for column in new]
    assert len(new) == 3
    blob, metadata["counts"] = pack_corners(values)
    metadata["faces"] = len(new[0])
    arrays = ET.Element("Geometry")
    put_bytes(arrays, row["key"], blob)
    # Require the retained triangles to survive the re-indexing exactly.
    for before, after in zip(original, geometry_columns(metadata, blob)):
        assert np.array_equal(before, after[:len(before)])
    return metadata, (*packed_group(mapping, "Geometry", row["key"]), group(arrays))


def clip_wall(values, deck_local):
    """Clip only the tall triangles, interpolating their native UVs at the cut."""
    heights = values[0][:, :, 1].astype(float) - deck_local
    lower = np.max(heights, axis=1) < 1e-4
    cut = []
    for index in np.flatnonzero(~lower):
        corners = [np.concatenate([table[index, j] for table in values]) for j in range(3)]
        output = []
        for j in range(3):
            a, b = corners[j - 1], corners[j]
            ha, hb = heights[index, j - 1], heights[index, j]
            if (ha < -1e-4 and hb > 1e-4) or (ha > 1e-4 and hb < -1e-4):
                corner = a + (b - a) * (-ha / (hb - ha))
                corner[1] = deck_local
                corner[3:6] /= np.linalg.norm(corner[3:6])
                output.append(corner)
            if hb <= 1e-4:
                output.append(b)
        for j in range(1, len(output) - 1):
            tri = np.array([output[0], output[j], output[j + 1]])
            if np.linalg.norm(np.cross(tri[1,:3] - tri[0,:3], tri[2,:3] - tri[0,:3])) > 1e-7:
                cut.append(tri)
    assert cut
    kept = [table[lower] for table in values]
    rebuilt = [np.concatenate((table, np.stack(cut)[:, :, span]))
               for table, span in zip(kept, (slice(0, 3), slice(3, 6), slice(6, 8)))]
    return kept, rebuilt


def box(center, axis, length, width, top, thickness):
    transform = np.eye(4)
    transform[[0, 2], 0] = axis
    transform[[0, 2], 2] = [-axis[1], axis[0]]
    transform[:3, 3] = [center[0], top - thickness / 2, center[1]]
    return trimesh.creation.box([length, thickness, width], transform=transform)


def canopy(points, root, host, origin):
    along = root[1] - root[0]
    along /= np.linalg.norm(along)
    normal = np.array([-along[1], along[0]])
    members = []
    checks = []
    for index in FINS:
        row = points[index]
        axis = np.array(row["axis"])
        center = np.array(row["center"])
        start = -(center - root[0]) @ normal / (axis @ normal)
        stop = row["length_m"] / 2
        anchor = center + axis * start
        assert 0 < (anchor - root[0]) @ along < np.linalg.norm(root[1] - root[0])
        assert -.25 < start + stop < 1.7
        top, thickness = row["top_m"], row["thickness_m"]
        test = np.array([[anchor[0], top - thickness / 2, anchor[1]]])
        _, distance, _ = trimesh.proximity.closest_point_naive(host, test)
        assert distance[0] < .005, (index, distance)
        near = start - .12  # Embed the beam rear end behind the actual wall plane.
        members.append(box(center + axis * ((stop + near) / 2), axis, stop - near,
                           row["width_m"], top, thickness))
        checks.append({"fit_row": index, "host_wall_distance_m": float(distance[0]),
                       "root_shift_from_lidar_m": float(start + stop),
                       "wall_embed_along_member_m": .12,
                       "visible_projection_m": float(stop - start)})
    row = points[24]
    rail_axis = np.array(row["axis"])
    rail_center = np.array(row["center"])
    rail_top = 95.17  # Raise the fit by 7 cm to intersect the physically joined slats.
    rail = box(rail_center, rail_axis, row["length_m"], row["width_m"], rail_top, .24)
    def plan(solid):
        return MultiPoint(solid.vertices[:, [0, 2]]).convex_hull
    rail_plan = plan(rail)
    contacts = sum(rail_plan.intersection(plan(member)).area > 1e-6
                   and rail_top > member.bounds[0, 1]
                   and rail.bounds[0, 1] < member.bounds[1, 1] for member in members)
    assert contacts >= 12, contacts
    mesh = trimesh.util.concatenate([*members, rail])
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    mesh.apply_translation(-origin)
    mesh.visual.vertex_colors = [82, 78, 72, 255]
    return mesh, checks, int(contacts)


def verify_unchanged(base, candidate, edits):
    """Compare unedited byte ranges and hash both files in the same pass."""
    base_hash, output_hash = sha256(), sha256()
    parser = expat.ParserCreate()
    old_pos = new_pos = 0
    preserved = 0
    for a, b, replacement in [*sorted(edits, key=lambda edit: edit[:2]), (len(base), len(base), b"")]:
        for offset in range(old_pos, a, 1 << 20):
            original = base[offset:min(a, offset + (1 << 20))]
            written = candidate[new_pos:new_pos+len(original)]
            assert original == written
            base_hash.update(original)
            output_hash.update(written)
            parser.Parse(written, False)
            new_pos += len(original)
            preserved += len(original)
        base_hash.update(base[a:b])
        written = candidate[new_pos:new_pos+len(replacement)]
        assert written == replacement
        output_hash.update(written)
        parser.Parse(written, False)
        old_pos, new_pos = b, new_pos + len(replacement)
    assert new_pos == len(candidate)
    parser.Parse(b"", True)
    return base_hash.hexdigest(), output_hash.hexdigest(), preserved


def main():
    base = once(BASE).resolve()
    conversion = json.loads(base.with_name("conversion.json").read_text())
    origin = np.array(json.loads((BASE / "Rebuilt/geometry/manifest.json").read_text())
                      ["assembled_origin_east_up_south_m"])
    with open_mapping(base) as mapping:
        a, b, metadata = field(mapping, "manifest")
        assert conversion == {"place": base.name, **metadata}
        assert metadata["metersPerStud"] == SCALE
        rows = {row["node"]: row for row in metadata["meshes"] if WING in row["node"] or HOST in row["node"]}
        roof, wall, head = (rows[name] for name in
                            (WING+"-roof-finish", WING+"-wall-finish", HOST+"-wall-finish"))
        old_collision = {name: sha256(group_bytes(mapping, "Geometry", row["key"])).hexdigest()
                         for name, row in rows.items() if name.startswith("Collision-")}
        roof_data = columns(mapping, roof)
        original = (roof_data[0] + roof["center"]) * SCALE + origin
        upper = original[:, :, 1].mean(axis=1) > 90
        assert np.count_nonzero(upper) == 2
        corners = np.unique(original[upper][:,:,[0,2]].reshape(-1,2), axis=0)
        left, right = sorted(corners.tolist())[:2], sorted(corners.tolist())[2:]
        root = np.array([min(left, key=lambda p:p[1]), min(right, key=lambda p:p[1])])
        stock = [col[~upper] for col in roof_data]
        new_faces = roof_data[0][upper].copy()
        new_faces[:, :, 1] = (DECK-origin[1])/SCALE-roof["center"][1]
        # The lowered patch and retained deck must share the full forward seam.
        retained_xy = stock[0][:,:,[0,2]].reshape(-1,2)
        matches = np.min(np.linalg.norm(new_faces[:,:,[0,2]].reshape(-1,2)[:,None]
                                        - retained_xy[None],axis=2),axis=1) < 1e-4
        assert len(np.unique(new_faces.reshape(-1,3)[matches],axis=0)) == 2
        deck = [np.concatenate((old, new)) for old, new in
                zip(stock, (new_faces, roof_data[1][upper], roof_data[2][upper]))]
        roof_new, roof_edit = replace_surface(mapping, roof, stock, deck)

        raw_wall = columns(mapping, wall)
        wall_keep, wall_cut = clip_wall(raw_wall, (DECK-origin[1])/SCALE-wall["center"][1])
        wall_new, wall_edit = replace_surface(mapping, wall, wall_keep, wall_cut)
        assert np.max((wall_cut[0] + wall["center"])[...,1]*SCALE+origin[1]) < DECK + .001
        host_pts = (columns(mapping, head)[0] + head["center"]) * SCALE + origin
        host_mesh = trimesh.Trimesh(vertices=host_pts.reshape(-1,3),
                                    faces=np.arange(host_pts.size//3).reshape(-1,3), process=False)
        archived = json.loads(ARCHIVE.read_text())
        mesh, contacts, rail_contacts = canopy(archived["members"], root, host_mesh, origin)
        arrays, images = ET.Element("Geometry"), ET.Element("Images")
        row_count = len(metadata["meshes"])
        bounds = pack_node(np.eye(4), mesh, {"vertex_colors": mesh.visual.vertex_colors},
                           np.zeros(3), SCALE, arrays, images, metadata, NODE, None)
        assert len(bounds) == 1 and len(images) == 0
        addition = metadata["meshes"][row_count]
        addition["walkable"] = False
        assert addition["key"] not in {row["key"] for row in metadata["meshes"][:row_count]}
        assert np.all(np.asarray(bounds[0][0]) >= metadata["bounds"][0])
        assert np.all(np.asarray(bounds[0][1]) <= metadata["bounds"][1])
        for before, after in ((roof, roof_new), (wall, wall_new)):
            metadata["meshes"][metadata["meshes"].index(before)] = after
        metadata["triangles"] = sum(row["faces"] for row in metadata["meshes"])
        pos = folder_body(mapping, "Geometry")
        edits = [(a, b, serialized(metadata)), roof_edit, wall_edit, (pos, pos, group(arrays))]
        removed = set()
        base_layout = layout(mapping)
        for name, (begin, end, recipe) in base_layout:
            local = name == "LocalFacadePlacements"
            entries = recipe["modules"] if local else recipe
            retired = {row["id"] for row in entries if row["id"] in STOCK}
            if retired:
                kept = [row for row in entries if row["id"] not in retired]
                edits.append((begin, end, serialized({**recipe,"modules":kept} if local else kept)))
                removed.update(retired)
        assert removed == STOCK
        if not CANDIDATE.exists():
            write_with_edits(mapping, CANDIDATE, edits)
        with open_mapping(CANDIDATE) as result:
            base_sha, candidate_sha, preserved = verify_unchanged(mapping, result, edits)
            assert field(result, "manifest")[2] == metadata
            for row, geometry in ((roof_new, deck), (wall_new, wall_cut)):
                for packed, expected in zip(columns(result, row), geometry):
                    assert np.array_equal(packed, expected.astype(packed.dtype))
            readback = (columns(result, addition)[0] + addition["center"]) * SCALE
            error = float(np.max(abs(readback - mesh.triangles)))
            assert error < .00002
            for name, digest in old_collision.items():
                assert sha256(group_bytes(result,"Geometry",rows[name]["key"])).hexdigest() == digest

            spec = {
                "key": "112", "baseline": str(base), "patch": str(CANDIDATE.resolve()),
                "patch_sha256": candidate_sha,
                "nodes": "^" + WING + "-(?:roof-finish|wall-finish|open-canopy)$",
                "placements": "^facade-w669491486-0-(?:1-0|8-1)-[123]$",
            }
            old_metadata = {k:v for k,v in conversion.items() if k != "place"}
            _, new_arrays, new_images, transfer = additions(
                deepcopy(old_metadata), old_metadata, metadata, mapping, mapping, result, spec,
            )
            assert len(new_arrays) == 1 and not new_images
            assert {row["node"] for row in transfer} == {roof_new["node"], wall_new["node"], NODE}
            assert set(scoped_ids(index_layout(base_layout), result, spec["placements"])) == STOCK

    receipt = {
        "status": "native_payload_verified",
        "feature_ids": ["w431328514", "w669491486"],
        "changed_feature_id": "w669491486",
        "base_path": str(base),
        "base_sha256": base_sha,
        "candidate_path": str(CANDIDATE.resolve()),
        "candidate_sha256": candidate_sha,
        "merge_spec": spec,
        "affected_nodes": [{"node": row["node"], "recipe_key": row["key"], "chunk": row["chunk"],
                            "faces": row["faces"]} for row in (roof_new, wall_new, addition)],
        "removed_placement_recipe_keys": sorted(removed),
        "collision_recipe_sha256": old_collision,
        "sources": {
            "official_photo": "https://www.berkeley.edu/wp-content/uploads/2024/04/likashing.jpg",
            "archived_photo": "build/berkeley-campus-detail/photo-reference/a25e1cf5e68b7909.jpg",
            "current_host": "v14 native wall-finish for w431328514 and roof/wall-finish of w669491486",
            "member_fits": str(ARCHIVE),
            "aerial_overlay": "build/li-ka-roof-returns/high-points.jpg",
            "lidar_fit": "build/li-ka-roof-returns/w669491486-CA_AlamedaCo_3_2021.npz",
            "lidar_holdout": "build/li-ka-roof-returns/w669491486-USGS_LPC_CA_NoCAL_Wildfires_B5b_2018.npz",
            "mapped_parts": ["https://www.openstreetmap.org/way/431328514", "https://www.openstreetmap.org/way/669491486"],
        },
        "geometry": {
            "observations": ["Photo and aerial show separated slats over an open zone in front of the main volume.",
                             "Published fit resolves regular returns near 95.15–95.25 m and a transverse member near 95.10 m.",
                             "The native wing originally bridged the gap with a continuous 95.31 m roof and tall side closures."],
            "slats": len(contacts), "transverse_members": 1, "deck_m": DECK,
            "root_wall_east_south_m": root.tolist(), "rail_top_m": 95.17,
            "physical_contact": {"host_node": head["node"], "slats": contacts,
                                 "rail_to_slat_overlaps": rail_contacts,
                                 "deck_joint": "Two shared corner positions form the full forward seam at the original podium roof elevation."},
        },
        "verification": {
            "command": "OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:research/berkeley/accuracy-pilot:build/berkeley-campus-detail:/private/tmp/worldblox-native-deps-IwptJI /private/tmp/worldblox-rohit-test-env-ublrKx/bin/python build/berkeley-campus-detail/area-reviews/112-construction/replay.py",
            "passed": ["Full streamed XML parse", "Byte equality outside scoped edits",
                       "Merge helper dry run selected exactly three geometry nodes and six placements",
                       "Manifest readback", "Retained triangle and material-coordinate equality",
                       "Scoped geometry float readback", "Both target collision blob SHA-256 checks",
                       "Every slat contacts existing host wall", "Canopy solids watertight and outward-oriented"],
            "unaffected_xml_bytes": preserved, "canopy_max_readback_error_m": error,
            "studio": "Unrun, per task scope",
        },
        "limitations": ["Door location, glazing, lower/split lidar members and unrelated podium details were held.",
                        "The infill is flush with the frozen 80.70 m deck. Under-canopy lower returns are near 79.5–79.6 m, so this is an integration level rather than a localized deck survey fit.",
                        "Member color, thickness and rear embed are approximations. The archived holdout is for the earlier 26-member fit and is not a score for this candidate.",
                        "Existing collision geometry still covers the preexisting upper volume and was preserved by scope. The new visual members are noncolliding."],
    }
    (OUT/"receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"sha256": candidate_sha, "contacts": len(contacts), "rail_contacts":rail_contacts,
                      "preserved_bytes":preserved,"error_m":error}))


if __name__ == "__main__":
    main()
