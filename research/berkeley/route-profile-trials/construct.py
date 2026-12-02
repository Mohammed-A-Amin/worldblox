"""Restore ground-supported stair contact on an exported Worldblox campus."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import shapely
import trimesh
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.ops import substring

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import _measure, _stairs
from worldblox.street_review import pinned_scenery
from worldblox.survey import prepare_survey

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "circulation-refinement"))
from assemble import GLB_TOOLS, append_accessor, file_hash
from build_transfer import survey_from_pair
from evaluate import interpolate_triangles

FORMATS = ("unrestricted", "supported", "observed_surface")


class Terrain:
    def __init__(self, mesh, pos):
        xyz = trimesh.transform_points(mesh.vertices, pos)
        tri = xyz[mesh.faces]
        keep = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1] > 1e-8
        self.tri = tri[keep]
        self.xy = self.tri[:, :, [0, 2]]
        self.index = shapely.STRtree(shapely.polygons(self.xy))

    def range(self, shape):
        ids = self.index.query(shape, predicate="intersects")
        if not len(ids):
            return None
        parts = shapely.intersection(self.index.geometries.take(ids), shape)
        coords, indices = shapely.get_coordinates(parts, return_index=True)
        if not len(coords):
            return None
        faces = ids[indices]
        y = interpolate_triangles(self.xy[faces], self.tri[faces, :, 1], coords)
        return float(y.min()), float(y.max())


def components(scene, tile, materials, origin):
    lookup = defaultdict(list)
    for node in scene.graph.nodes_geometry:
        if not node.startswith(tile.key + "_"):
            continue
        mat, _, ordinal = node[len(tile.key) + 1 :].rpartition("_")
        if mat not in materials or not ordinal.isdecimal():
            continue
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        xyz = trimesh.transform_points(mesh.vertices, transform) + origin
        _, labels = connected_components(mesh.edges_sparse, directed=False)
        order = np.argsort(labels, kind="stable")
        splits = np.split(order, np.cumsum(np.bincount(labels))[:-1])
        for inds in splits:
            v = xyz[inds]
            if abs(np.ptp(v[:, 1]) - 0.18) > 2e-5:
                continue
            # The source stair generator produces exactly two heights per tread.
            if not np.all(
                np.minimum(abs(v[:, 1] - v[:, 1].min()), abs(v[:, 1] - v[:, 1].max()))
                < 2e-5
            ):
                continue
            lookup[mat].append((v.mean(axis=0), node, inds, v))
    return {k: (cKDTree([x[0] for x in v]), v) for k, v in lookup.items()}


def match(parts, coords):
    if parts is None:
        return None
    found = parts[0].query_ball_point(coords.mean(axis=0), r=0.0002)
    good = []
    for i in found:
        _, node, ids, v = parts[1][i]
        if (
            len(ids) == len(coords)
            and cKDTree(v).query(coords)[0].max() < 0.0002
            and cKDTree(coords).query(v)[0].max() < 0.0002
        ):
            good.append((node, ids))
    return good[0] if len(good) == 1 else None


def shift_limits(source, mesh, ground, line, nr, k, width):
    top = mesh.vertices[:, 1].max()
    tri = mesh.vertices[mesh.faces]
    tops = tri[(tri[:, :, 1] > top - 1e-7).all(axis=1)][:, :, [0, 2]]
    footprint = shapely.union_all(shapely.polygons(tops))
    bounds = ground.range(footprint)
    if bounds is None:
        return 0.0, 0.0, 0.0
    lowest, highest = bounds
    if highest < top + 0.02:
        return 0.0, 0.0, 0.0
    maximum = float(np.clip(highest - top + 0.01, 0, 0.18))
    dist = (k + 0.5) / nr * line.length
    pts = np.array(
        [line.interpolate(t).coords[0] for t in [dist - 0.02, dist, dist + 0.02]]
    )
    delta = pts[2] - pts[0]
    normal = np.array([-delta[1], delta[0]]) / max(np.linalg.norm(delta), 0.001)
    cross = pts[1] + normal * np.linspace(-0.40, 0.40, 7)[:, None] * width
    h = source.observed_ground(*cross.T)
    h = h[np.isfinite(h)]
    if not len(h):
        return maximum, 0.0, 0.0
    supported = float(
        np.clip(min(lowest + 0.299 - top, h.max() + 0.10 - top), 0, maximum)
    )
    measured_ground = source.observed_ground(*cross.T)
    surface = source.surface(*cross.T)
    red = source.color(*cross.T)[:, 0].astype(float)
    nir = source.nir(*cross.T).astype(float)
    keep = (
        np.isfinite(surface)
        & np.isfinite(measured_ground)
        & (abs(surface - measured_ground) <= 0.50)
        & (red + nir > 0)
        & ((nir - red) < 0.28 * (nir + red))
    )
    coords, selected = np.unique(
        np.floor(cross[keep]).astype(int), axis=0, return_index=True
    )
    if len(coords) < 2:
        return maximum, supported, 0.0
    top_limit = np.quantile(surface[keep][selected], 0.25)
    return maximum, supported, float(np.clip(top_limit - top, 0, supported))


def model(grid, scene, origin, scenery, source):
    counts = Counter()
    pieces = defaultdict(list)
    lengths = {}
    for tile in grid.tiles():
        nearby = [
            scenery.features[i]
            for i in scenery.index.query(tile.polygon, predicate="intersects")
        ]
        stairs = [
            f
            for f in nearby
            if f.kind == "steps" and f.geometry.intersection(tile.polygon).area > 1e-5
        ]
        if not stairs:
            continue
        name = tile.key + "_ground"
        tr, key = scene.graph[name]
        t = tr.copy()
        t[:3, 3] += origin
        ground = Terrain(scene.geometry[key], t)
        matchers = components(scene, tile, {s.material for s in stairs}, origin)
        for f in stairs:
            line = f.centerline
            nr = int(
                np.clip(
                    _measure(f.tags.get("step_count"), max(2, line.length / 0.36)),
                    1,
                    160,
                )
            )
            lengths[f.id] = nr
            width = f.geometry.area / line.length
            meshes = _stairs(f, tile.polygon, source)
            # Native generator skips treads outside the tile. Recover the original
            # longitudinal index by repeating its exact clipping criterion.
            indices = []
            for k in range(nr):
                run = substring(line, k * line.length / nr, (k + 1) * line.length / nr)
                shape = run.buffer(
                    width / 2, cap_style="flat", join_style="round", quad_segs=3
                ).intersection(tile.polygon)
                if not shape.is_empty and shape.area >= 1e-4:
                    indices.append(k)
            if len(meshes) != len(indices):
                counts["unmatched_source_sequence"] += 1
                continue
            for k, m in zip(indices, meshes):
                entry = match(matchers.get(f.material), m.vertices)
                caps = (
                    shift_limits(source, m, ground, line, nr, k, width)
                    if entry is not None
                    else (0, 0, 0)
                )
                pieces[(f.id, k)].append((entry, caps))
                counts["source_pieces"] += 1
                counts["matched_pieces"] += entry is not None
    deltas = {s: defaultdict(dict) for s in FORMATS}
    for ident, nr in lengths.items():
        caps = np.zeros((nr, len(FORMATS)))
        for k in range(nr):
            group = pieces[(ident, k)]
            if not group or any(entry is None for entry, _ in group):
                continue
            caps[k] = np.min([c for _, c in group], axis=0)
        # Pad endpoints and enforce a uniform bound on additional adjacent rise.
        caps[[0, -1], 1:] = 0
        for k in range(1, nr):
            caps[k, 1:] = np.minimum(caps[k, 1:], caps[k - 1, 1:] + 0.025)
        for k in range(nr - 2, -1, -1):
            caps[k, 1:] = np.minimum(caps[k, 1:], caps[k + 1, 1:] + 0.025)
        for k in range(nr):
            for column, name in enumerate(FORMATS):
                val = caps[k, column]
                if val <= 0.0001:
                    continue
                for entry, _ in pieces[(ident, k)]:
                    node, inds = entry
                    for idx in inds:
                        if int(idx) in deltas[name][node]:
                            raise ValueError("Duplicate tread vertex owner")
                        deltas[name][node][int(idx)] = float(val)
                counts[name + "_raised_treads"] += 1
        counts["mapped_stairways"] += 1
        for j, name in enumerate(FORMATS):
            counts[name + "_changed_ways"] += int(any(caps[:, j] > 0.0001))
    return deltas, counts


def construct(build, asset, cache, output, expected):
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((build / "manifest.json").read_bytes())
    src = json.loads((build / "sources.json").read_bytes())
    if file_hash(asset) != expected:
        raise ValueError("Unpinned source geometry")
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    region = src["survey"]["primary_lidar"]["dataset"]
    if region == "CA_AlamedaCo_3_2021":
        survey = prepare_survey(grid, cache / "worldblox", source="alameda")
    else:
        survey = survey_from_pair(
            grid,
            cache / "worldblox/survey",
            region,
            src["survey"]["evaluation_only_lidar"]["dataset"],
        )
    if (
        survey.provenance["primary_lidar"]["snapshot_manifest_sha256"]
        != src["survey"]["primary_lidar"]["snapshot_manifest_sha256"]
    ):
        raise ValueError("Construction source mismatch")
    scene = trimesh.load(asset, force="scene", process=False, skip_materials=True)
    scenery = pinned_scenery(grid, cache, src["map"]["responses_sha256"])
    delta, counts = model(grid, scene, origin, scenery, survey)
    outputs = {}
    for method in FORMATS:
        tree, bin_ = GLB_TOOLS["read_glb"](asset)
        binary = bytearray(bin_)
        nodes = {n["name"]: n for n in tree["nodes"]}
        for node, changes in delta[method].items():
            prim = tree["meshes"][nodes[node]["mesh"]]["primitives"][0]
            _, k = scene.graph[node]
            pos = scene.geometry[k].vertices.copy()
            mat, _ = scene.graph[node]
            if not np.array_equal(mat[:3, :3], np.eye(3)):
                raise ValueError("Unexpected route rotation")
            indices = np.fromiter(changes, dtype=int)
            pos[indices, 1] += list(changes.values())
            prim["attributes"]["POSITION"] = append_accessor(tree, binary, pos, "VEC3")
        tree["buffers"][0]["byteLength"] = len(binary)
        file = output / (method + ".glb")
        file.write_bytes(GLB_TOOLS["wire_glb"](tree, binary))
        outputs[method] = {
            "sha256": file_hash(file),
            "changed_nodes": len(delta[method]),
            "moved_vertices": sum(map(len, delta[method].values())),
        }
    return {
        "input_sha256": expected,
        "protocol_sha256": file_hash(HERE / "protocol.md"),
        "observed_surface_protocol_sha256": file_hash(
            HERE / "observed-surface-protocol.md"
        ),
        "source_sha256": src["survey"]["primary_lidar"]["snapshot_manifest_sha256"],
        "counts": dict(counts),
        "outputs": outputs,
        "wall_seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--build", default=Path("build/constrained-ground-fit/native"), type=Path
    )
    p.add_argument(
        "--asset",
        default=Path("build/berkeley-campus-conservative/campus.glb"),
        type=Path,
    )
    p.add_argument(
        "--sha256",
        default="e0bfae03b8174dd365825ef256c2f9ec1586fbb3f637ed4bdce7127afa3c0266",
    )
    p.add_argument("--cache", default=Path(".cache"), type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = construct(a.build, a.asset, a.cache, a.output, a.sha256)
    write_json(a.output / "run.json", report)
    print(json.dumps(report, indent=2))
