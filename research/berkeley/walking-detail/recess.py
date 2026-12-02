"""Cut supported facade openings into the actual host triangles and set glazing behind them."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from generate import read_glb, sha, wire_glb, write_json
from shapely.geometry import box


def accessor(tree, raw, index):
    a = tree["accessors"][index]
    view = tree["bufferViews"][a["bufferView"]]
    dtype = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    assert (
        view.get("byteStride", n * np.dtype(dtype).itemsize)
        == n * np.dtype(dtype).itemsize
    )
    return np.frombuffer(
        raw,
        dtype=dtype,
        count=n * a["count"],
        offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
    ).reshape(-1, n)


def put(tree, blob, data, kind):
    data = np.asarray(data, dtype="<u4" if kind == "SCALAR" else "<f4")
    blob.extend(b"\0" * (-len(blob) % 4))
    tree["bufferViews"].append(
        {
            "buffer": 0,
            "byteOffset": len(blob),
            "byteLength": data.nbytes,
            "target": 34963 if kind == "SCALAR" else 34962,
        }
    )
    blob.extend(data.tobytes())
    tree["accessors"].append(
        {
            "bufferView": len(tree["bufferViews"]) - 1,
            "count": len(data),
            "componentType": 5125 if kind == "SCALAR" else 5126,
            "type": kind,
            "min": np.atleast_1d(data.min(axis=0)).tolist(),
            "max": np.atleast_1d(data.max(axis=0)).tolist(),
        }
    )
    return len(tree["accessors"]) - 1


def primitive(tree, node):
    base = tree["meshes"][node["mesh"]]["primitives"]
    assert len(base) == 1
    return base[0]


def cut(tree, raw, blob, host, bay_nodes):
    prim = primitive(tree, host)
    attrs = prim["attributes"]
    if set(attrs) != {"POSITION", "TEXCOORD_0"}:
        return 0, 0
    local = accessor(tree, raw, attrs["POSITION"]).astype(float)
    uv = accessor(tree, raw, attrs["TEXCOORD_0"])
    shift = np.array(host["matrix"]).reshape(4, 4).T[:3, 3]
    xyz = local + shift
    faces = accessor(tree, raw, prim["indices"]).ravel().reshape(-1, 3)
    tri = xyz[faces]
    planes = []
    geometries = []
    for node in bay_nodes:
        bp = primitive(tree, node)
        pos = accessor(tree, raw, bp["attributes"]["POSITION"]).astype(float)
        geometries.append((bp, pos))
        assert len(pos) % 48 == 0 and "matrix" not in node
        for start in range(0, len(pos), 48):
            glass = pos[start : start + 8]
            n = glass[1] - glass[0]
            n /= np.linalg.norm(n)
            ref = glass.mean(axis=0) - n * 0.035
            plane = next(
                (
                    p
                    for p in planes
                    if p[0] @ n > 0.999999 and abs((ref - p[1]) @ p[0]) < 0.002
                ),
                None,
            )
            if plane is None:
                plane = (n, ref, [])
                planes.append(plane)
            plane[2].append((pos, start))
    keep = np.ones(len(faces), bool)
    verts = []
    coords = []
    newfaces = []
    accepted = total = 0
    for n, ref, bays in planes:
        u = np.array([n[2], 0, -n[0]])
        v = np.array([0, 1, 0])
        basis = np.stack([u, v])
        idx = np.flatnonzero(keep & (np.max(abs((tri - ref) @ n), axis=1) < 0.002))
        total += len(bays)
        if not len(idx):
            continue
        projected = (tri[idx] - ref) @ basis.T
        polys = shapely.polygons(projected)
        covered = shapely.union_all(polys)
        holes = []
        for pos, start in bays:
            glass = pos[start : start + 8]
            flat = (glass - ref) @ basis.T
            lo = flat.min(axis=0)
            hi = flat.max(axis=0)
            hole = box(*lo, *hi)
            if not covered.buffer(0.0001).covers(hole):
                continue
            holes.append(hole)
            # Panel's leading surface started 6.5 cm proud. Set it 16 cm behind wall.
            glass -= n * 0.225
            pos[start + 40 : start + 48] -= n * 0.225
            accepted += 1
            rim = np.asarray(hole.exterior.coords)[:4]
            front = rim @ basis + ref
            rear = front - n * 0.16
            # Map reveals to the flat wall swatch adjacent to the bay.
            which = int(shapely.STRtree(polys).nearest(hole.centroid))
            swatch = uv[faces[idx[which], 0]]
            for i in range(4):
                j = (i + 1) % 4
                k = len(local) + len(verts)
                quad = np.array([front[i], front[j], rear[j], rear[i]])
                inside = front.mean(axis=0) - quad.mean(axis=0)
                if np.cross(quad[1] - quad[0], quad[2] - quad[0]) @ inside < 0:
                    quad = quad[::-1]
                verts.extend(quad - shift)
                coords.extend([swatch] * 4)
                newfaces.extend([[k, k + 1, k + 2], [k, k + 2, k + 3]])
        if not holes:
            continue
        lookup = shapely.STRtree(holes)
        for j, p in enumerate(polys):
            hits = lookup.query(p, predicate="intersects")
            if not len(hits):
                continue
            old = idx[j]
            # Wall UVs are constant within one atlas face. An arbitrary image needs UV interpolation.
            if np.ptp(uv[faces[old]], axis=0).max() > 1e-6:
                raise ValueError("Nonconstant wall swatch")
            geom = p.difference(shapely.union_all(lookup.geometries.take(hits)))
            keep[old] = False
            chunks = shapely.get_parts(shapely.constrained_delaunay_triangles(geom))
            for chunk in chunks:
                pts = np.asarray(chunk.exterior.coords)[:3]
                world = pts @ basis + ref
                old_normal = np.cross(
                    tri[old, 1] - tri[old, 0], tri[old, 2] - tri[old, 0]
                )
                if np.cross(world[1] - world[0], world[2] - world[0]) @ old_normal < 0:
                    world = world[::-1]
                if chunk.area < 1e-8:
                    continue
                k = len(local) + len(verts)
                verts.extend(world - shift)
                coords.extend([uv[faces[old, 0]]] * 3)
                newfaces.append([k, k + 1, k + 2])
    if accepted:
        idx = np.vstack((faces[keep], newfaces))
        if len(idx) > 20000:
            raise ValueError("Cut shell exceeds mesh budget")
        attrs["POSITION"] = put(tree, blob, np.vstack((local, verts)), "VEC3")
        attrs["TEXCOORD_0"] = put(tree, blob, np.vstack((uv, coords)), "VEC2")
        prim["indices"] = put(tree, blob, idx.ravel(), "SCALAR")
        for bp, pos in geometries:
            bp["attributes"]["POSITION"] = put(tree, blob, pos, "VEC3")
    return accepted, total


def main(source, target):
    if target.exists():
        raise ValueError("Choose a fresh output")
    tree, raw = read_glb(source / "campus.glb")
    blob = bytearray(raw)
    hosts = {}
    bays = defaultdict(list)
    for n in tree["nodes"]:
        name = n["name"]
        if name.startswith("bays_"):
            bays[name[5:].rsplit("_", 1)[0]].append(n)
        elif name.endswith("_0_0_0_building"):
            hosts[name[8 : -len("_0_0_0_building")]] = n
    rows = {}
    for fid, parts in bays.items():
        if fid in hosts:
            rows[fid] = cut(tree, raw, blob, hosts[fid], parts)
    tree["buffers"][0]["byteLength"] = len(blob)
    target.mkdir(parents=True)
    result = target / "campus.glb"
    result.write_bytes(wire_glb(tree, blob))
    write_json(
        target / "recess.json",
        {
            "source": sha((source / "campus.glb").read_bytes()),
            "output": sha(result.read_bytes()),
            "accepted_and_eligible": rows,
            "estimated_inset_m": 0.16,
        },
    )
    print("accepted, eligible:", np.sum(list(rows.values()), axis=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    main(a.source, a.target)
