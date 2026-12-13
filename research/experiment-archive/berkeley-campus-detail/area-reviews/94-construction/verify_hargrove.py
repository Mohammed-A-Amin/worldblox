"""Read back packed triangles and compare the staged Hargrove patch to its base."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from shapely import Point, Polygon

from hargrove_native import (
    CHECKSUMS, COLLISION, DEPTH, DOOR, FLOOR, GLASS_DEPTH, HOST, LOW, SCALE,
    SUPPRESS, UPPER, WALL, blob, children_by_name, frame, geometry_columns, value,
)


def read_place(path):
    root = children_by_name(ET.parse(path).getroot())
    storage = children_by_name(root["ReplicatedStorage"])
    payload = children_by_name(storage["WorldbloxPreview"])
    return root, payload, json.loads(value(payload["manifest"]).text)


def placement_rows(payload):
    recipe = json.loads(value(payload["LocalFacadePlacements"]).text)
    return recipe["modules"] + [
        row for _, batch in sorted(children_by_name(payload["FacadeBatches"]).items())
        for row in json.loads(value(batch).text)
    ]


def hits(info, item, u, y):
    xyz = geometry_columns(info, blob(item))[0]
    tris = frame((xyz + info["center"]) * SCALE)
    result = []
    for tri in tris:
        polygon = Polygon(tri[:, :2])
        if polygon.area < 1e-8 or not polygon.covers(Point(u, y)):
            continue
        weights = np.linalg.solve(np.vstack((tri[:, :2].T, np.ones(3))), (u, y, 1))
        result.append(float(weights @ tri[:, 2]))
    return result


def verify(source, candidate):
    old_root, old, before = read_place(source)
    new_root, new, after = read_place(candidate)
    assert json.loads(candidate.with_name("conversion.json").read_text()) == {"place": candidate.name, **after}
    assert {k:v for k,v in before.items() if k not in {"meshes", "triangles"}} == {
        k:v for k,v in after.items() if k not in {"meshes", "triangles"}}
    assert after["triangles"] == sum(row["faces"] for row in after["meshes"])
    old_rows = {row["node"]: row for row in before["meshes"] if row["node"] in CHECKSUMS}
    old_arrays, new_arrays = (children_by_name(p["Geometry"]) for p in (old, new))
    new_rows = {row["node"]: row for row in after["meshes"] if row["node"] in {*CHECKSUMS, HOST+"-east-glazing"}}
    changed_keys = {r["key"] for r in old_rows.values()}
    assert all(ET.tostring(item) == ET.tostring(new_arrays[key]) for key, item in old_arrays.items() if key not in changed_keys)
    assert [r for r in before["meshes"] if r["key"] not in changed_keys] == [
        r for r in after["meshes"] if r["key"] in old_arrays and r["key"] not in changed_keys]
    assert all(ET.tostring(item) == ET.tostring(new[key]) for key, item in old.items()
               if key not in {"Geometry", "manifest", "LocalFacadePlacements", "FacadeBatches"})
    assert ET.tostring(old_root["Workspace"]) == ET.tostring(new_root["Workspace"])
    assert [r for r in placement_rows(old) if r["id"] not in SUPPRESS] == placement_rows(new)
    assert len(new_arrays) == len(old_arrays)+4
    for row in after["meshes"]:
        if row["key"] not in changed_keys and row["key"] in old_arrays:
            continue
        columns = geometry_columns(row, blob(new_arrays[row["key"]]))
        assert all(np.isfinite(column).all() for column in columns)
        xyz = columns[0]
        assert (np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0]), axis=1) > 1e-9).all()

    def depths(group, u, y):
        row = new_rows[group]
        return hits(row, new_arrays[row["key"]], u, y)

    for rect in (DOOR, LOW, UPPER):
        a, low, b, high = rect
        ys = np.linspace(low+.12, high-.12, 3)
        for u in np.linspace(a+.25, b-.25, 9):
            for y in ys:
                assert not any(abs(d)<.03 for d in depths(WALL, u, y)), (rect, u, y)
    for u in (20.60, 21.66, 22.71):
        for y in (FLOOR+.1, 41.8, 43.44):
            near = [d for d in depths(COLLISION, u, y) if -DEPTH-.01 < d < .03]
            assert near and np.allclose(near, [-DEPTH], atol=2e-5), (u, y, near)
    for u in (20.35, 22.95):
        assert any(abs(d)<.012 for d in depths(COLLISION, u, 41.8))
    glazing = HOST+"-east-glazing"
    for u, y, expected in [(21.3, 41.8, -DEPTH), (23.3, 42.0, -GLASS_DEPTH), (29, 46, -GLASS_DEPTH)]:
        pane = depths(glazing, u, y)
        assert pane and np.allclose(pane, [expected], atol=2e-5), (u, y, pane)
    print(json.dumps(dict(unrelated_geometry_buffers_equal=len(old_arrays)-len(changed_keys),
                          new_meshes=4, aperture_samples=81, entrance_collision_samples=11,
                          pane_depth_samples=3, sidecar_match=True, remaining_placements_match=True)))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
