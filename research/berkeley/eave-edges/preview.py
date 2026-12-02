"""Build physical, roof-only strips from the construction flight before opening validation."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import shapely
import trimesh
from grade import station
from points import HERE, digest

from worldblox.export import write_json

INNER = -2.75
METHODS = ("zero", "apron_045m", "source_with_zero_fallback")


def balanced(points, resolution):
    """Median station, normal and height within occupied plan cells."""
    if not len(points):
        return np.empty((0, 3))
    cells = np.floor(points[:, :2] / resolution).astype("int32")
    codes = (cells[:, 0] - cells[:, 0].min()) * (1 + np.ptp(cells[:, 1])) + (
        cells[:, 1] - cells[:, 1].min()
    )
    order = np.argsort(codes)
    groups = np.split(order, 1 + np.flatnonzero(np.diff(codes[order])))
    return np.array([np.median(points[g, :3], axis=0) for g in groups])


def windows(raw, length, shift=0):
    raw = raw[np.argsort(raw[:, 0])]
    along = raw[:, 0]
    for s in np.arange(2 + shift, length - 5 + 1e-8, 3):
        yield float(s), raw[along.searchsorted(s) : along.searchsorted(s + 3)]


def plane(raw, mid, estimate):
    measured = station(raw)
    if measured["status"] != "roof_supported":
        return None, measured["status"]
    boundary = measured["roof_edge_m"]
    if abs(estimate - boundary) > 0.50:
        return None, "station_and_frozen_edge_disagree"
    _, across, y, _, first, order = raw.T
    top = np.median(y[(across <= -1.5) & (first == 1)])
    keep = (
        (first == 1)
        & (order == 1)
        & (across <= boundary + 0.15)
        & (abs(y - top) <= 1.75)
    )
    cells = balanced(raw[keep], 0.35)
    for iteration in range(3):
        if len(cells) < 8 or np.ptp(cells[:, 0]) < 1.3 or np.ptp(cells[:, 1]) < 0.8:
            return None, "few_roof_cells_or_short_span"
        if cells[:, 1].max() < estimate - 0.75:
            return None, "unsupported_outer_line"
        xy = np.column_stack([cells[:, 0] - mid, cells[:, 1], np.ones(len(cells))])
        fit, _, rank, _ = np.linalg.lstsq(xy, cells[:, 2], rcond=None)
        if rank != 3:
            return None, "rank_deficient"
        error = cells[:, 2] - xy @ fit
        cutoff = max(0.12, 3 * 1.4826 * np.median(abs(error - np.median(error))))
        inliers = abs(error - np.median(error)) <= cutoff
        if inliers.all():
            break
        if iteration != 2:
            cells = cells[inliers]
    if np.quantile(abs(error), 0.9) > 0.30:
        return None, "rough_roof"
    # Store plane in the shared edge coordinate system for exact seam comparison.
    fit[2] -= mid * fit[0]
    return fit, "supported"


def xy(edge, along, across):
    return (
        np.array(edge["start"])
        + np.asarray(along)[..., None] * edge["axis"]
        + np.asarray(across)[..., None] * edge["outward"]
    )


def height(fit, along, across):
    return fit[0] * along + fit[1] * across + fit[2]


def footprint(edge, start, end, outer):
    return shapely.Polygon(
        xy(edge, [start, start, end, end], [INNER, outer, outer, INNER])
    )


def prune(plan, edges, predictions):
    groups = defaultdict(list)
    for key, stations in plan.items():
        for s in stations:
            outer = max(predictions[key].values())
            groups[edges[key]["parent"]].append(
                (key, s, footprint(edges[key], s, s + 3, outer))
            )
    reject = set()
    for group in groups.values():
        tree = shapely.STRtree([a[2] for a in group])
        for i, j in tree.query([a[2] for a in group], predicate="intersects").T:
            if (
                i < j
                and group[i][0] != group[j][0]
                and group[i][2].intersection(group[j][2]).area > 0.001
            ):
                reject.update((group[k][0], group[k][1]) for k in (i, j))
    for key, s in reject:
        del plan[key][s]
    return len(reject)


def build_edge(edge, stations, predictions):
    """Share both indices at a supported seam; leave a physical gap across a jump."""
    methods = {k: ([], [], {}) for k in METHODS}
    seams = {}
    for s, fit in stations.items():
        if s - 3 in stations:
            delta = [
                abs(height(fit - stations[s - 3], s, x))
                for x in [INNER, *predictions.values()]
            ]
            seams[s] = bool(max(delta) <= 0.30)
    cells = {}
    for s, fit in sorted(stations.items()):
        left = s + 0.10 if seams.get(s) is False else s
        right = s + 2.90 if seams.get(s + 3) is False else s + 3
        cells[s] = {}
        for method, (verts, faces, pool) in methods.items():
            ids = []
            for a, x in [
                (left, INNER),
                (left, predictions[method]),
                (right, predictions[method]),
                (right, INNER),
            ]:
                f = fit
                if a == s and seams.get(a):
                    f = (fit + stations[s - 3]) * 0.5
                if a == s + 3 and seams.get(a):
                    f = (fit + stations[s + 3]) * 0.5
                u, v = xy(edge, a, x)
                geom = (u, height(f, a, x), v)
                index = (a, x)
                if index not in pool:
                    pool[index] = len(verts)
                    verts.append(geom)
                ids.append(pool[index])
            cells[s][method] = ids
            faces.extend(([ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]))
    meshes = {}
    if stations:
        for method, (verts, faces, _) in methods.items():
            verts, faces = np.array(verts), np.array(faces)
            ups = np.cross(
                verts[faces[:, 1]] - verts[faces[:, 0]],
                verts[faces[:, 2]] - verts[faces[:, 0]],
            )[:, 1]
            if np.all(ups < 0):
                faces = faces[:, ::-1]
            elif not np.all(ups > 0):
                raise ValueError("Degenerate roof surface")
            meshes[method] = trimesh.Trimesh(verts, faces, process=False)
    return meshes, seams, cells


def corners(edges):
    for key, other in combinations(edges, 2):
        a, b = edges[key], edges[other]
        if a["parent"] != b["parent"]:
            continue
        for x in [0, a["length_m"]]:
            for y in [0, b["length_m"]]:
                if np.linalg.norm(xy(a, x, 0) - xy(b, y, 0)) < 0.001:
                    yield key, x, other, y


def audit(scene, edges, topology, method):
    joined = split = corner_outputs = 0
    steps = []
    corner_gaps = []
    corner_z = []
    right_corner = {}
    footprints = defaultdict(list)
    for key, mesh in scene.geometry.items():
        faces = mesh.faces
        v = mesh.vertices
        up = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])[
            :, 1
        ]
        assert np.all(up > 0) and np.isfinite(v).all()
        cells, seams = topology[key]
        assert len(faces) == 2 * len(cells)
        actual_edges = Counter(tuple(sorted(pair)) for pair in mesh.edges.tolist())
        for s, join in seams.items():
            left = np.array(cells[s - 3][method])[[3, 2]]
            right = np.array(cells[s][method])[[0, 1]]
            if join:
                assert (
                    np.array_equal(left, right)
                    and actual_edges[tuple(sorted(left))] == 2
                )
                joined += 1
            else:
                assert len(set(left) & set(right)) == 0
                gap = np.linalg.norm(v[left][:, [0, 2]] - v[right][:, [0, 2]], axis=1)
                assert min(gap) > 0.19
                steps.append(float(np.median(gap)))
                split += 1
        a, b = min(cells), max(cells)
        right_corner[key, 0] = v[cells[a][method][1]]
        right_corner[key, 1] = v[cells[b][method][2]]
        polys = shapely.polygons(v[faces][:, :, [0, 2]])
        footprints[edges[key]["parent"]].append(shapely.union_all(polys))
    overlap = sum(
        p.intersection(q).area
        for group in footprints.values()
        for p, q in combinations(group, 2)
    )
    assert overlap < 0.01
    corner_pairs = 0
    for k, along, k2, along2 in corners(edges):
        corner_pairs += 1
        u, v = (
            right_corner.get((k, int(along > 0))),
            right_corner.get((k2, int(along2 > 0))),
        )
        if u is not None and v is not None:
            corner_outputs += 1
            corner_gaps.append(float(np.linalg.norm((u - v)[[0, 2]])))
            corner_z.append(float(abs(u[1] - v[1])))
    return {
        "roof_edges": len(scene.geometry),
        "triangles": sum(len(m.faces) for m in scene.geometry.values()),
        "shared_3d_seams": joined,
        "discontinuities_separated": split,
        "min_deliberate_gap_m": min(steps, default=None),
        "same_parent_different_edge_overlap_m2": float(overlap),
        "selected_adjacent_corner_pairs": corner_pairs,
        "both_stubs_emitted": corner_outputs,
        "corner_distance_xy_m_min_median_max": np.quantile(
            corner_gaps, [0, 0.5, 1]
        ).tolist()
        if corner_gaps
        else [],
        "corner_stub_height_delta_median_m": float(np.median(corner_z))
        if corner_z
        else None,
        "corners_synthesized": 0,
    }


def construct(folder, output):
    source = json.loads((folder / "edges.json").read_bytes())
    rows = json.loads((folder / "frozen-predictions.json").read_bytes())
    edges = source["features"]
    assert set(edges) == {r["id"] for r in rows}
    predictions = {r["id"]: r["predictions_m"] for r in rows}
    reasons = Counter()
    plan = defaultdict(dict)
    rawfile = folder / "primary_lidar.npz"
    assert digest(rawfile) == source["flights"]["primary_lidar"]["cropped_sha256"]
    with np.load(rawfile) as raw:
        for key, edge in edges.items():
            for s, obs in windows(raw[key], edge["length_m"]):
                fit, reason = plane(obs, s + 1.5, predictions[key][METHODS[-1]])
                reasons[reason] += 1
                if fit is not None:
                    plan[key][s] = fit
    discarded = prune(plan, edges, predictions)
    scenes = {k: trimesh.Scene() for k in METHODS}
    topology = {}
    for key, stations in plan.items():
        meshes, seams, cells = build_edge(edges[key], stations, predictions[key])
        topology[key] = (cells, seams)
        for k, mesh in meshes.items():
            scenes[k].add_geometry(mesh, geom_name=key, node_name=key)
    output.mkdir(exist_ok=True, parents=True)
    outputs = {}
    for method, scene in scenes.items():
        path = output / (method + ".glb")
        path.write_bytes(scene.export(file_type="glb"))
        reopened = trimesh.load(path, force="scene", process=False)
        outputs[method] = {
            "sha256": digest(path),
            **audit(reopened, edges, topology, method),
        }
    record = {
        "region": source["region"],
        "map": source["map"],
        "construction": source["flights"]["primary_lidar"],
        "frozen_prediction_sha256": digest(folder / "frozen-predictions.json"),
        "protocol_sha256": digest(HERE / "preview-protocol.md"),
        "construction_station_outcomes": dict(reasons),
        "candidate_stations_with_cross_edge_overlap_discarded": discarded,
        "outputs": outputs,
    }
    write_json(output / "run.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    construct(args.folder, args.output)
