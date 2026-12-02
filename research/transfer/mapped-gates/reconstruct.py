"""Fit two survey-supported piers and trace the measured open span between them."""

from pathlib import Path
import sys, json, shutil
import numpy as np
import trimesh
from scipy.signal import find_peaks
from worldblox.grid import Grid
from worldblox.export import write_json
from worldblox.verify import verify

sys.path.append(str(Path(__file__).resolve().parents[1] / "world-feature-inventory"))
from package_hedges import RoofAssembly, append_mesh, digest


def reconstruct(data, shared=False):
    frame = json.loads((data / "frame.json").read_bytes())
    center, axis, cross = map(
        np.array, (frame["center"], frame["axis"], frame["cross"])
    )
    g = np.load(data / "primary-ground.npy")
    ground = float(np.median(g[np.linalg.norm(g[:, :2], axis=1) < 3, 2]))
    a = np.load(data / "primary-surface.npy")[:, :3].copy()
    a[:, 2] -= ground
    strip = a[(abs(a[:, 1]) < 1) & (abs(a[:, 0]) < 10) & (a[:, 2] > 2) & (a[:, 2] < 10)]
    bins = np.arange(-10.25, 10.5, 0.5)
    counts = np.histogram(strip[:, 0], bins)[0]
    peaks = find_peaks(counts, prominence=22, distance=4)[0]
    anchors = bins[peaks] + 0.25
    if not any(anchors < 0) or not any(anchors > 0):
        raise ValueError("No pair of supported piers")
    centers = [max(anchors[anchors < 0]), min(anchors[anchors > 0])]

    def xyz(x, y, z):
        xy = center + cross * x + axis * y
        return np.array([xy[0], ground + z, xy[1]])

    members = []

    def beam(p, q, r, color):
        tube = trimesh.creation.cylinder(radius=r, segment=[p, q], sections=10)
        tube.visual.vertex_colors = color
        members.append(tube)

    post_stats = []
    metal = [78, 97, 89, 255]
    stone = [169, 159, 141, 255]
    if shared:
        # Thin laser slices often see just one face. Pool the two piers in aligned coordinates.
        crowns = [
            strip[(abs(strip[:, 0] - pos) < 1) & (strip[:, 2] > 5.35)]
            for pos in centers
        ]
        centers = [float(np.median(cloud[:, 0])) for cloud in crowns]
        bearing = float(np.median(np.concatenate(crowns)[:, 1]))
        pooled = np.concatenate(
            [
                a[(abs(a[:, 0] - pos) < 0.92) & (abs(a[:, 1] - bearing) < 0.90)]
                - [pos, bearing, 0]
                for pos in centers
            ]
        )
    for pos in centers:
        pts = a[
            (abs(a[:, 0] - pos) < 1.05)
            & (abs(a[:, 1]) < 1.05)
            & (a[:, 2] > 0.25)
            & (a[:, 2] < 9)
        ]
        summit = np.percentile(pts[:, 2], 98)
        if shared:
            summit = np.percentile(
                pooled[(pooled[:, 2] > 1) & (pooled[:, 2] < 9), 2], 99
            )
        prev = None
        for level in np.linspace(0, summit, 18):
            layer = pts[abs(pts[:, 2] - level) < 0.29]
            if shared:
                layer = pooled[abs(pooled[:, 2] - level) < 0.36]
            if len(layer) < 4:
                continue
            lo, hi = np.quantile(layer[:, :2], [0.07, 0.93], axis=0)
            radii = np.maximum((hi - lo) / 2, 0.10)
            xy = (hi + lo) / 2
            if shared:
                xy = np.array([pos, bearing])
                radii = np.clip(np.quantile(abs(layer[:, :2]), 0.8, axis=0), 0.12, 0.85)
            ring = [
                xyz(*(xy + radii * np.array([np.cos(t), np.sin(t)])), level)
                for t in np.arange(8) * np.pi / 4
            ]
            if prev is None:
                prev = np.array(ring) - [0, level + 0.08, 0]
            body = trimesh.convex.convex_hull(np.vstack((prev, ring)))
            body.visual.vertex_colors = stone
            members.append(body)
            prev = ring
        post_stats.append(dict(station_m=float(pos), summit_m=float(summit)))
    spans = np.linspace(*centers, 1 + int(np.ceil((centers[1] - centers[0]) / 0.40)))
    previous = None
    for station in spans:
        sample_at = (
            np.clip(station, centers[0] + 0.95, centers[1] - 0.95)
            if shared
            else station
        )
        delta = abs(strip[:, 0] - sample_at)
        if shared:
            delta = np.minimum(delta, abs(strip[:, 0] - (sum(centers) - sample_at)))
        points = strip[
            (delta < (0.48 if shared else 0.36))
            & (abs(strip[:, 1] - np.median(strip[:, 1])) < 0.32)
            & (strip[:, 2] > 3.3)
        ]
        if len(points) < 3:
            continue
        lo, hi = np.quantile(points[:, 2], [0.12, 0.87])
        pair = [xyz(station, np.median(points[:, 1]), z) for z in (lo, hi)]
        if previous is not None:
            for p, q in zip(previous, pair):
                beam(p, q, 0.066, metal)
        previous = pair
    mesh = trimesh.util.concatenate(members)
    return mesh, frame, ground, post_stats


def seat_feet(mesh, base, manifest, origin):
    from worldblox.campus_building_grade import _world_mesh
    from worldblox.experiment import mesh_heights
    from shapely.geometry import box

    foot = np.where(mesh.vertices[:, 1] < mesh.bounds[0, 1] + 0.005)[0]
    points = mesh.vertices[foot]
    patch = box(*points[:, [0, 2]].min(axis=0), *points[:, [0, 2]].max(axis=0)).buffer(
        0.1
    )
    bodies = []
    for row, tile in zip(
        manifest["tiles"], Grid(manifest["bounds_wsen"]).tiles(), strict=True
    ):
        if not tile.polygon.intersects(patch):
            continue
        scene = trimesh.load_scene(base / row["glb"], process=False)
        names = [
            n
            for n in scene.graph.nodes_geometry
            if n.endswith("_ground")
            or n[len(row["id"]) + 1 :].split("_")[0]
            in ("pavers", "asphalt", "concrete", "gravel", "brick", "grass")
        ]
        bodies.append(
            _world_mesh(scene, names, origin + row["translation_in_assembled_m"])
        )
    z = mesh_heights(trimesh.util.concatenate(bodies), points[:, [0, 2]])
    if not np.isfinite(z).all() or np.max(abs(z - points[:, 1])) > 1:
        raise ValueError("Pier footing lacks continuous nearby support")
    delta = z - points[:, 1]
    mesh.vertices[foot, 1] = z - 0.02
    return dict(
        vertices=len(foot),
        support_minus_initial_base_range_m=[float(min(delta)), float(max(delta))],
        embed_m=0.02,
    )


def package(base, data, output, shared=False, seat=False):
    mesh, frame, ground, posts = reconstruct(data, shared)
    m = json.loads((base / "manifest.json").read_bytes())
    quality = json.loads((base / "quality.json").read_bytes())
    sources = json.loads((base / "sources.json").read_bytes())
    assert digest(base / "campus.glb") == m["assembly_sha256"]
    origin = np.array(m["assembled_origin_east_up_south_m"])
    center = np.array(frame["center"])
    seating = seat_feet(mesh, base, m, origin) if seat else None
    from shapely.geometry import Point

    rows = [
        r
        for r, t in zip(m["tiles"], Grid(m["bounds_wsen"]).tiles(), strict=True)
        if t.polygon.covers(Point(center))
    ]
    (row,) = rows
    mesh.apply_translation(-origin - np.array(row["translation_in_assembled_m"]))
    name = row["id"] + "_mapped_gate_" + str(frame["node"])
    shutil.copytree(
        base, output, ignore=shutil.ignore_patterns("*.jpg", "*.png", "cameras.json")
    )
    for file in (row["glb"], "campus.glb"):
        raw = RoofAssembly((base / file).read_bytes())
        append_mesh(raw, name, mesh, row["id"] + "_ground")
        raw.write(output / file)
    n = len(mesh.faces)
    row.update(
        sha256=digest(output / row["glb"]),
        meshes=row["meshes"] + 1,
        triangles=row["triangles"] + n,
    )
    m.update(
        assembly_sha256=digest(output / "campus.glb"),
        assembly_bytes=(output / "campus.glb").stat().st_size,
    )
    quality.update(
        mesh_count=quality["mesh_count"] + 1,
        triangles=quality["triangles"] + n,
        largest_mesh_triangles=max(n, quality["largest_mesh_triangles"]),
    )
    sources["gate_trial"] = dict(
        shared_pier_profile=shared,
        seating=seating,
        frame=frame,
        ground_m=ground,
        piers=posts,
        primary_surface=digest(data / "primary-surface.npy"),
        primary_ground=digest(data / "primary-ground.npy"),
        assumptions="Pier sections interpolated. Span tubing radius and colors estimated. Central span only.",
    )
    cameras = []
    for side in (1, -1):
        eye = center + side * 12 * np.array(frame["axis"])
        target = center + np.mean([p["station_m"] for p in posts]) * np.array(
            frame["cross"]
        )
        cameras.append(
            dict(
                eye=([eye[0], ground + 1.65, eye[1]] - origin).tolist(),
                target=([target[0], ground + 3.3, target[1]] - origin).tolist(),
            )
        )
    for file, data in [
        ("manifest", m),
        ("quality", quality),
        ("sources", sources),
        ("cameras", cameras),
    ]:
        write_json(output / (file + ".json"), data)
    verify(output)
    print(posts, n)


if __name__ == "__main__":
    package(
        *map(Path, sys.argv[1:4]),
        shared="--shared" in sys.argv[4:],
        seat="--seat" in sys.argv[4:],
    )
