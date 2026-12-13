"""Replay the measured west entrance detail on the v11 Roblox package."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from shapely import box

from benchmark_native import children_by_name, geometry_columns, load_place, once, read, virtual_blobs
from worldblox.architectural_facade import WallFrame, panel
from worldblox.studio import put_bytes
from worldblox.studio_preview import EXTENT_LIMIT, TRIANGLE_LIMIT, pack_corners

FEATURE = "w24025026"
EDGE = FEATURE + "-e0001"
HOST = "r03_c04_w24025026_0_0_0_building-wall-finish"
APRON = "r03_c04_concrete_3"
OLD = "facade-w24025026-0-1-3-0"
PREFIX = "durant-west-"
PHOTO_NAMES = ("0c1199773e146d5081.jpg", "76f8f35a46b380875e.jpg")
SITE = Path("build/berkeley-campus-detail")
EDGE_INVENTORY = Path("build/wall-observability/edges.json")


def slot(item):
    return item.find('Properties/string[@name="Value"]')


def sample_height(triangles, station, depth):
    st, _, dp = triangles.transpose(2, 0, 1)
    near = ((st.min(1) <= station) & (st.max(1) >= station)
            & (dp.min(1) <= depth) & (dp.max(1) >= depth))
    hits = []
    for tri in triangles[near]:
        matrix = np.array([np.ones(3), tri[:, 0], tri[:, 2]])
        if abs(np.linalg.det(matrix)) < 1e-10:
            continue
        weights = np.linalg.solve(matrix, [1, station, depth])
        if weights.min() >= -1e-6:
            hits.append(float(weights @ tri[:, 1]))
    return max(hits) if hits else None


def local_meshes(mouth, apron):
    left, sill, right, head = mouth
    width, height = right - left, head - sill
    # Fit an asymmetric steel liner and narrow vertical glass joint inside the
    # existing opening. Depth and hardware section are photo-based estimates.
    leaf = -0.18
    strip = 0.052
    joint = left + width * 0.64
    steel = [
        ((left, sill, leaf), (left + strip, head, 0.012)),
        ((right - 0.20, sill, leaf), (right, head, 0.012)),
        ((left + strip, head - 0.075, leaf), (right - 0.20, head, 0.012)),
        ((joint, sill + 0.035, leaf - 0.002), (joint + 0.016, head - 0.075, leaf + 0.014)),
    ]
    surround = []
    for low, high in steel:
        surround.append(trimesh.creation.box(np.subtract(high, low),
                                             transform=trimesh.transformations.translation_matrix(np.add(low, high) / 2)))

    # The stainless pull bends below the vertical portion and runs horizontally.
    pull_start = left + 0.36 * width
    route = np.array([(pull_start, sill + 0.60 * height, leaf),
                      (pull_start, sill + 0.60 * height, leaf + 0.075),
                      (pull_start, sill + 0.39 * height, leaf + 0.075),
                      (pull_start + 0.06, sill + 0.36 * height, leaf + 0.075),
                      (pull_start + 0.54, sill + 0.36 * height, leaf + 0.075),
                      (pull_start + 0.54, sill + 0.36 * height, leaf)])
    pull = [trimesh.creation.cylinder(radius=0.012, segment=[a, b], sections=10)
            for a, b in zip(route[:-1], route[1:])]
    for point in route[1:-1]:
        joint_mesh = trimesh.creation.icosphere(subdivisions=1, radius=0.012)
        joint_mesh.apply_translation(point)
        pull.append(joint_mesh)

    toe = 0.42
    center = (left + right) / 2
    for half_width in (0.9, 0.75, 0.60, 0.45, 0.30):
        toe_left, toe_right = center - half_width, center + half_width
        ground = [sample_height(apron, x, toe) for x in (toe_left, center, toe_right)]
        if all(y is not None and 0.04 < sill - y < 0.16 for y in ground):
            break
    else:
        raise ValueError("Existing concrete does not support the west threshold")
    ground = [ground[0], ground[2]]
    toe_measurements = [[toe_left, ground[0], toe], [toe_right, ground[1], toe]]
    # Match the apron at both outer corners and bury the bottom edge in it.
    top = np.array([(left, sill, leaf), (right, sill, leaf),
                    (toe_right, ground[1] - 0.002, toe), (toe_left, ground[0] - 0.002, toe)])
    threshold = trimesh.Trimesh(np.vstack((top, top - [0, 0.035, 0])),
                                [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                                 [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                                 [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]], process=False)
    threshold.fix_normals()
    glass = panel(WallFrame.from_edge([0, 0], [1, 0]),
                  box(left + strip, sill + 0.035, right - 0.20, head - 0.075), -leaf, "glass")
    return {
        "steel-liner": (trimesh.util.concatenate(surround), [39, 42, 43, 255]),
        "glazed-leaf": (glass, [55, 67, 67, 255]),
        "pull": (trimesh.util.concatenate(pull), [151, 150, 141, 255]),
        "threshold": (threshold, [117, 116, 109, 255]),
    }, toe_measurements


def replay(source, destination, origin, edge):
    """Replace the single west Inset-Entry placement with packed native mesh rows."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Provide a separate destination for the replay")
    tree = ET.parse(source)
    root = children_by_name(tree.getroot())
    package = children_by_name(children_by_name(root["ReplicatedStorage"])["WorldbloxPreview"])
    manifest = json.loads(slot(package["manifest"]).text)
    geometry = package["Geometry"]
    folders = children_by_name(geometry)
    scale = manifest["metersPerStud"]
    origin = np.asarray(origin)
    start = np.asarray(edge["start"]) - origin[[0, 2]]
    frame = WallFrame.from_edge(start, start + np.asarray(edge["axis"]) * edge["length_m"])
    assert np.allclose(frame.outward, edge["outward"], atol=1e-7)

    def survey_triangles(node):
        row, = [row for row in manifest["meshes"] if row["node"] == node]
        blob = next(iter(virtual_blobs(geometry_slice(folders[row["key"]])).values()))
        corners = (geometry_columns(row, blob)[0] + row["center"]) * scale
        local = frame.project(corners.reshape(-1, 3)).reshape(corners.shape)
        local[:, :, 1] += origin[1]
        return local

    host = survey_triangles(HOST)
    apron = survey_triangles(APRON)
    mouth = (11.988, 80.775, 13.876, 82.850)
    left, sill, right, head = mouth
    points = host.reshape(-1, 3)
    for station in (left, right):
        for height in (sill, head):
            assert np.min(np.linalg.norm(points - [station, height, 0], axis=1)) < 0.005

    removed = []
    for batch in children_by_name(package["FacadeBatches"]).values():
        rows = json.loads(slot(batch).text)
        matches = [row for row in rows if row["id"] == OLD]
        if matches:
            removed.extend(matches)
            slot(batch).text = json.dumps([row for row in rows if row["id"] != OLD], separators=(",", ":"))
    prior, = removed
    assert prior["kit"] == "Inset-Entry" and prior["feature"] == FEATURE
    station = frame.project([prior["xyz"]])[0, 0]
    assert abs(station - (left + right) / 2) < 0.02

    meshes, ground = local_meshes(mouth, apron)
    expected = {}
    for detail, (mesh, color) in meshes.items():
        triangles = mesh.triangles
        if detail != "glazed-leaf":
            # The survey frame maps local outward depth through a reflection.
            triangles = triangles[:, ::-1]
        points = triangles.reshape(-1, 3).copy()
        points[:, 1] -= origin[1]
        pos = (frame.position(points[:, :2], points[:, 2]) / scale).reshape(triangles.shape)
        corners = pos.reshape(-1, 3)
        center = (corners.min(0) + corners.max(0)) / 2
        normals = trimesh.unitize(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]))
        assert np.allclose(np.linalg.norm(normals, axis=1), 1)
        attributes = (pos - center, np.repeat(normals[:, None, :], 3, axis=1),
                      triangles[:, :, :2] * 0.5, np.broadcast_to(color, (*pos.shape[:2], 4)))
        assert len(pos) <= TRIANGLE_LIMIT and np.ptp(corners, axis=0).max() <= EXTENT_LIMIT
        payload, counts = pack_corners(list(zip(attributes, ("<f4", "<f4", "<f4", "u1"), strict=True)))
        key = PREFIX + detail
        assert key not in folders
        put_bytes(geometry, key, payload)
        row = dict(node="r03_c04_" + FEATURE + "_" + key, tile=None, key=key,
                   chunk=1, center=center.tolist(), counts=counts, faces=len(pos), maps={},
                   doubleSided=True, walkable=(detail == "threshold"))
        manifest["meshes"].append(row)
        expected[key] = (row, payload)
    manifest["triangles"] = sum(row["faces"] for row in manifest["meshes"])
    slot(package["manifest"]).text = json.dumps(manifest, separators=(",", ":"))
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    return expected, mouth, ground


def geometry_slice(folder):
    wrapper = ET.Element("Geometry")
    wrapper.append(folder)
    return wrapper


def verify(source, destination, expected):
    m1, r1, b1, images1, runtime1 = load_place(source)
    m2, r2, b2, images2, runtime2 = load_place(destination)
    assert m2["meshes"] == m1["meshes"] + [row for row, _ in expected.values()]
    assert m2["metersPerStud"] == m1["metersPerStud"] and m2["bounds"] == m1["bounds"]
    assert b1 == {key: data for key, data in b2.items() if key not in expected}
    assert images1 == images2 and runtime1 == runtime2
    assert r2 == dict(r1, modules=[row for row in r1["modules"] if row["id"] != OLD])
    for key, (row, payload) in expected.items():
        assert b2[key] == payload
        pos, normals, uv, colors = geometry_columns(row, b2[key])
        assert np.isfinite(pos).all() and np.isfinite(uv).all()
        assert np.allclose(np.linalg.norm(normals, axis=-1), 1)
        assert (colors[:, :, 3] == 255).all()
    return len(b1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=SITE / "ground-photo-campus-v11-verified")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    source = once(args.base)
    destination = args.out / "Durant West Candidate.rbxlx"
    origin = read(args.base / "Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"]
    edge = read(EDGE_INVENTORY)["features"][EDGE]
    expected, mouth, ground = replay(source, destination, origin, edge)
    untouched = verify(source, destination, expected)
    photos = [{"file": f"accessibility-photos/{name}",
               "sha256": hashlib.sha256((SITE / "accessibility-photos" / name).read_bytes()).hexdigest(),
               "source": "https://odac.berkeley.edu/wayfinding/campus-buildings/durant-hall"}
              for name in PHOTO_NAMES]
    receipt = dict(status="verified_offline_native_readback", feature=FEATURE, edge=EDGE,
                   wall_node=HOST, apron_node=APRON, approach_way="w1365833180", removed_placement=OLD,
                   opening_station_navd88_m=list(mouth), width_m=mouth[2] - mouth[0],
                   height_m=mouth[3] - mouth[1], leaf_depth_from_wall_m=-0.18,
                   threshold_toe_station_navd88_depth_m=ground, photos=photos,
                   meshes={key: row["faces"] for key, (row, _) in expected.items()},
                   original_geometry_blobs_byte_equal=untouched, runtime_and_images_byte_equal=True,
                   limitations="West accessible entrance only. Station and sill/head inherit v11; liner and hardware depth are estimated from photographs. East entrance and historic column placement remain unverified. Studio was not run.")
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
