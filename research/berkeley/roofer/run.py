"""Run an isolated Roofer class-label control and South Hall roof benchmark."""

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import laspy
import mapbox_earcut
import numpy as np
import shapely
import trimesh
from pyproj import CRS, Transformer

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import GEODETIC_RADIUS, _intersects, _mercator, prepare_survey

FEATURE = "w24024509"
UTM = 32610
VERSION = "roofer 1.0.0 (bb2a85a)"


def write_inputs(folder, grid, footprint, survey, cache, *, feature_id=FEATURE):
    """Reproject real LAS returns to metres and vary only the inferred roof class."""
    halo = footprint.buffer(5)
    shapely.prepare(halo)
    xmin, zmin, xmax, zmax = halo.bounds
    lon, lat = grid.lonlat(np.array([xmin, xmax]), np.array([zmin, zmax]))
    x, y = _mercator(lon, lat)
    bbox = x.min() - 0.2, y.min() - 0.2, x.max() + 0.2, y.max() + 0.2
    raw = cache / "worldblox/survey/raw/CA_AlamedaCo_3_2021"
    cube = json.loads((raw / "ept.json").read_text())["bounds"]
    paths = sorted(
        p for p in (raw / "ept-data").glob("*.laz") if _intersects(p.stem, bbox, cube)
    )
    if not paths:
        raise ValueError("The primary 2021 EPT return cache is missing South Hall")
    utm = Transformer.from_crs(4326, UTM, always_xy=True)

    def crop(path):
        cloud = laspy.read(path, laz_backend=laspy.LazBackend.Lazrs)
        lon = np.degrees(cloud.x / GEODETIC_RADIUS)
        lat = np.degrees(np.arctan(np.sinh(cloud.y / GEODETIC_RADIUS)))
        x, z = grid.project(lon, lat)
        keep = shapely.contains_xy(halo, x, z) & ~np.asarray(cloud.withheld, dtype=bool)
        return np.column_stack(
            (
                lon[keep],
                lat[keep],
                np.asarray(cloud.z)[keep],
                np.asarray(cloud.classification)[keep],
                np.asarray(cloud.return_number)[keep],
                np.asarray(cloud.number_of_returns)[keep],
                x[keep],
                z[keep],
            )
        )

    # Keep each prepared GEOS polygon and point decoder in its owning thread.
    points = np.concatenate([crop(path) for path in paths])
    if not len(points):
        raise ValueError("No non-withheld returns in the South Hall crop")
    lon, lat, height, classes, order, total, x, z = points.T
    # Initialize and use PROJ on the main thread throughout repeated building crops.
    east, north = utm.transform(lon, lat)
    red = survey.color(x, z)[:, 0].astype(float)
    nir = survey.nir(x, z).astype(float)
    ndvi = (nir - red) / np.maximum(nir + red, 1)
    proxy = (
        (classes == 1)
        & (order == 1)
        & (total == 1)
        & shapely.contains_xy(footprint, x, z)
        & (height > survey.ground(x, z) + 2.5)
        & (ndvi < 0.28)
    )
    for name, labels in (
        ("unaltered", classes),
        ("proxy", np.where(proxy, 6, classes)),
    ):
        header = laspy.LasHeader(point_format=6, version="1.4")
        header.add_crs(CRS.from_epsg(UTM))
        header.scales = [0.001] * 3
        header.offsets = np.floor([east.min(), north.min(), height.min()])
        cloud = laspy.LasData(header)
        cloud.x, cloud.y, cloud.z = east, north, height
        cloud.classification = labels.astype("u1")
        cloud.return_number, cloud.number_of_returns = (
            order.astype("u1"),
            total.astype("u1"),
        )
        cloud.write(folder / (name + ".laz"))
    projected = shapely.transform(
        footprint, lambda x, z: utm.transform(*grid.lonlat(x, z)), interleaved=False
    )
    write_json(
        folder / "footprint.geojson",
        {
            "type": "FeatureCollection",
            "name": "footprints",
            "crs": {
                "type": "name",
                "properties": {"name": "urn:ogc:def:crs:EPSG::32610"},
            },
            "features": [
                {
                    "type": "Feature",
                    "properties": {"osm_id": feature_id},
                    "geometry": projected.__geo_interface__,
                }
            ],
        },
    )
    return {
        "ept_nodes": len(paths),
        "returns": len(points),
        "source_classes": dict(Counter(map(int, classes))),
        "inferred_class_6_returns": int(proxy.sum()),
    }


def run_native(binary, folder, variant, environment):
    """Roofer can exit zero with a skipped building. Preserve CityJSON and status."""
    command = [
        str(binary),
        "-j",
        "2",
        "--lod22",
        "--id-attribute",
        "osm_id",
        "--srs",
        "EPSG:32610",
        variant + ".laz",
        "footprint.geojson",
        variant,
    ]
    run = subprocess.run(
        command,
        check=False,
        cwd=folder,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    log = run.stdout + run.stderr
    (folder / (variant + ".log")).write_text(log)
    if run.returncode:
        raise RuntimeError(f"{variant}: Roofer exited {run.returncode}\n{log[-3000:]}")
    files = list((folder / variant).glob("*.city.jsonl"))
    if len(files) != 1:
        raise ValueError(
            f"{variant}: expected one CityJSONSequence file, found {len(files)}"
        )
    with files[0].open() as f:
        metadata, feature = (json.loads(line) for line in f if line.strip())
    return metadata["transform"], feature


def roof_mesh(feature, transform, grid, origin):
    """Triangulate native 3D polygons with holes in their own dominant plane."""
    xyz = np.asarray(feature["vertices"]) * transform["scale"] + transform["translate"]
    solids = [
        g
        for part in feature["CityObjects"].values()
        for g in part.get("geometry", [])
        if g["type"] == "Solid" and g["lod"] == "2.2"
    ]
    if not solids:
        raise ValueError("The roof proxy produced no native LoD2.2 solid")
    triangles, colors, surface_counts = [], [], Counter()
    palette = {
        "RoofSurface": (188, 151, 99, 255),
        "WallSurface": (155, 139, 117, 255),
        "GroundSurface": (99, 99, 99, 255),
    }
    for solid in solids:
        semantics = solid["semantics"]
        for shell, labels in zip(solid["boundaries"], semantics["values"], strict=True):
            for rings, label in zip(shell, labels, strict=True):
                kind = semantics["surfaces"][label]["type"]
                outer = xyz[rings[0]] - xyz[rings[0][0]]
                normal = np.cross(outer, np.roll(outer, -1, axis=0)).sum(axis=0)
                ids = np.concatenate(rings)
                xy = np.delete(xyz[ids] - xyz[ids[0]], np.argmax(abs(normal)), axis=1)
                ends = np.cumsum([len(ring) for ring in rings], dtype=np.uint32)
                faces = ids[mapbox_earcut.triangulate_float64(xy, ends)].reshape(-1, 3)
                if not len(faces):
                    raise ValueError(f"No triangle for native {kind}")
                a, b, c = xyz[faces].transpose(1, 0, 2)
                reverse = np.cross(b - a, c - a) @ normal < 0
                faces[reverse] = faces[reverse, ::-1]
                triangles.extend(faces)
                colors.extend([palette[kind]] * len(faces))
                surface_counts[kind] += 1

    to_lonlat = Transformer.from_crs(UTM, 4326, always_xy=True)
    x, z = grid.project(*to_lonlat.transform(xyz[:, 0], xyz[:, 1]))
    mesh = trimesh.Trimesh(
        np.column_stack((x, xyz[:, 2], z)) - origin, triangles, process=False
    )
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals(multibody=True)
    if not mesh.is_volume:
        raise ValueError("The resulting model lacks a closed, correctly wound solid")
    mesh.visual.face_colors = colors
    return mesh, surface_counts


def export_glb(
    folder,
    feature,
    transform,
    grid,
    origin,
    *,
    stem="south-hall-roofer",
    node="south_hall_lod22",
):
    mesh, surface_counts = roof_mesh(feature, transform, grid, origin)
    path = folder / (stem + ".glb")
    scene = trimesh.Scene()
    scene.add_geometry(mesh, geom_name=node, node_name=node)
    scene.export(path)
    loaded = trimesh.load(path, force="mesh", process=False)
    np.testing.assert_allclose(loaded.bounds, mesh.bounds, atol=0.0001, rtol=0)
    return {
        "triangles": len(loaded.faces),
        "semantic_surfaces": dict(surface_counts),
        "extents_east_up_south_m": loaded.extents.tolist(),
        "regional_origin_east_up_south_m": origin,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roofer", type=Path, required=True, help="Native release executable"
    )
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument(
        "--campus", type=Path, default=Path("build/berkeley/manifest.json")
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for both controls and the GLB",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a fresh path")
    binary = args.roofer.resolve(strict=True)
    environment = os.environ.copy()
    for label in ("proj", "gdal"):
        bundled = binary.parent.parent / "share" / label
        if bundled.is_dir():
            environment[label.upper() + "_DATA"] = str(bundled)
    grid = Grid()
    campus = json.loads(args.campus.read_text())
    if tuple(campus["bounds_wsen"]) != grid.bounds:
        parser.error("--campus must describe the Berkeley grid")
    features, _, osm = load_map(grid, args.cache / "osm")
    survey = prepare_survey(grid, args.cache / "worldblox")
    snapshot = {
        "map": osm["responses_sha256"],
        "survey": survey.provenance["primary_lidar"]["snapshot_manifest_sha256"],
    }
    if (
        snapshot
        != json.loads((Path(__file__).resolve().parents[1] / "split.json").read_text())[
            "source_snapshot"
        ]
    ):
        raise ValueError("Frozen source snapshot changed")
    footprint = next(p for ident, p, _ in features if ident == FEATURE)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        folder = Path(work).resolve() / "experiment"
        folder.mkdir()
        version = subprocess.check_output(
            [binary, "--version"], cwd=folder, env=environment, text=True
        ).strip()
        if version != VERSION:
            raise ValueError(f"Expected {VERSION}, found {version}")
        counts = write_inputs(folder, grid, footprint, survey, args.cache)
        _, unaltered = run_native(binary, folder, "unaltered", environment)
        transform, proxy = run_native(binary, folder, "proxy", environment)
        model = export_glb(
            folder, proxy, transform, grid, campus["assembled_origin_east_up_south_m"]
        )
        write_json(
            folder / "run.json",
            {
                "feature": FEATURE,
                "roofer": version,
                "inputs": counts,
                "sources": snapshot,
                "naip_sha256": survey.provenance["naip"]["sha256"],
                "unaltered": unaltered["CityObjects"][FEATURE]["attributes"],
                "proxy": proxy["CityObjects"][FEATURE]["attributes"],
                "glb": model,
            },
        )
        folder.rename(args.output)
    print(
        f"{counts['returns']} input returns; {model['triangles']} triangles -> {args.output}"
    )


if __name__ == "__main__":
    main()
