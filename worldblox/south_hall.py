"""Generate the Berkeley South Hall exterior experiment and a matching-frame baseline."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from .export import MAX_TRIANGLES, store_glb, write_json
from .facades import _registry
from .grid import METERS_PER_STUD, Grid
from .mapdata import load_map
from .south_hall_elevations import build_elevations
from .south_hall_entry import build_entry
from .south_hall_masonry import build_walls
from .south_hall_roof import EAVE_M, build_south_hall_roof
from .survey import prepare_survey
from .tangent_export import export_textured_glb

FEATURE = "w24024509"
# Material swatches use sRGB. Using a small sRGB base-color texture preserves the
# same pigment in glTF viewers and Studio without relying on vertex-color import.
MATERIALS = {
    "cast_surround": ((178, 159, 131), 0.73, 0),
    "cast_bead": ((208, 188, 158), 0.68, 0),
    "window_sash": ((75, 70, 61), 0.60, 0),
    "window_glass_blue": ((60, 88, 112), 0.19, 0.14),
    "window_glass_cool": ((53, 78, 94), 0.17, 0.13),
    "window_glass_shade": ((43, 60, 67), 0.24, 0.10),
    "blind_slat": ((151, 154, 142), 0.72, 0),
    "door_glass": ((36, 42, 40), 0.16, 0.10),
    "mahogany": ((101, 57, 43), 0.43, 0),
    "accessible_door": ((74, 79, 76), 0.62, 0),
    "bronze": ((108, 93, 64), 0.37, 0.62),
    "porch_stone": ((170, 156, 138), 0.84, 0),
    "porch_cast": ((196, 182, 158), 0.67, 0),
    "porch_panel": ((185, 168, 144), 0.70, 0),
    "balusters": ((197, 182, 157), 0.68, 0),
    "finials": ((190, 175, 150), 0.70, 0),
    "globe": ((230, 222, 191), 0.27, 0),
}


@lru_cache(maxsize=128)
def swatch(name, colors, roughness, metalness):
    image = Image.new("RGB", (len(colors), 1))
    image.putdata(list(colors))
    return PBRMaterial(
        name=name,
        baseColorTexture=image,
        metallicFactor=metalness,
        roughnessFactor=roughness,
    )


def color_material(mesh, name):
    if name in MATERIALS:
        color, roughness, metalness = MATERIALS[name]
        colors = (color,)
        uv = np.full((len(mesh.vertices), 2), 0.5)
    else:
        palette, index = np.unique(
            mesh.visual.face_colors[:, :3], axis=0, return_inverse=True
        )
        colors = tuple(map(tuple, palette.astype(int).tolist()))
        if len(colors) > 1:
            # Split shared corners at pigment boundaries; one UV set and one material per MeshPart.
            mesh = trimesh.Trimesh(
                mesh.triangles.reshape(-1, 3),
                np.arange(len(mesh.faces) * 3).reshape(-1, 3),
                process=False,
            )
            uv = np.c_[
                (index.repeat(3) + 0.5) / len(colors), np.full(index.size * 3, 0.5)
            ]
        else:
            uv = np.full((len(mesh.vertices), 2), 0.5)
        roughness, metalness = (
            (0.20, 0.12) if "glazing" in name or "transom" in name else (0.78, 0)
        )
    mesh.visual = TextureVisuals(
        uv=uv, material=swatch(name, colors, roughness, metalness)
    )
    return mesh


def extract_baseline(campus, manifest, origin):
    feature = next(row for row in manifest["features"] if row["id"] == FEATURE)
    tile = next(row for row in manifest["tiles"] if row["id"] == feature["owner"])
    path = campus / tile["glb"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != tile["sha256"]:
        raise ValueError("Baseline tile hash differs from the selected campus build")
    scene = trimesh.load_scene(path, process=False)
    tile_origin = (
        np.array(manifest["assembled_origin_east_up_south_m"])
        + tile["translation_in_assembled_m"]
    )
    result = trimesh.Scene()
    for node in scene.graph.nodes_geometry:
        if f"_{FEATURE}_" not in node:
            continue
        transform, geom = scene.graph[node]
        mesh = scene.geometry[geom].copy()
        mesh.apply_transform(transform)
        mesh.apply_translation(tile_origin - origin)
        result.add_geometry(mesh, node_name=node, geom_name=node)
    if not result.geometry:
        raise ValueError("No South Hall meshes in the baseline tile")
    return result, tile["sha256"]


def make_model(cache, campus, out):
    manifest = json.loads((campus / "manifest.json").read_text())
    grid = Grid(manifest["bounds_wsen"])
    survey = prepare_survey(grid, cache / "worldblox")
    buildings, _, _ = load_map(grid, cache / "osm")
    footprint = next(poly for fid, poly, _ in buildings if fid == FEATURE)
    obs = _registry()[FEATURE]
    origin = np.array(grid.project(*obs["axis_origin_lonlat"]))
    axis = np.array(grid.project(*obs["axis_positive_lonlat"])) - origin
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    grade = float(
        survey.ground(*(origin + obs["datum_station_m"] * axis + normal * 0.8))
    )
    offset = np.array([origin[0], grade, origin[1]])
    baseline, source_hash = extract_baseline(campus, manifest, offset)
    baseline_hash = store_glb(baseline, out / "baseline.glb")
    elevations, evidence = build_elevations(grid, footprint, grade)
    entry, central_apertures = build_entry(obs, origin, axis, grade)
    openings = evidence.pop("openings")
    roof, roof_evidence = build_south_hall_roof(grid, footprint, survey)
    outer = np.asarray(footprint.exterior.coords)
    base = float(np.floor(np.min(survey.ground(*outer.T)) - 0.30))
    walls = list(build_walls(footprint, base, EAVE_M, [*openings, *central_apertures]))
    scene = trimesh.Scene()
    count = Counter()
    for name, mesh in [*walls, *roof, *elevations, *entry]:
        if mesh.visual.kind != "texture":
            mesh = color_material(mesh, name)
        if not (
            0 < len(mesh.faces) <= MAX_TRIANGLES and np.isfinite(mesh.vertices).all()
        ):
            raise ValueError(f"Invalid Studio mesh {name}")
        count[name] += 1
        node = name if count[name] == 1 else f"{name}_{count[name]:02d}"
        mesh.apply_translation(-offset)
        scene.add_geometry(mesh, geom_name=node, node_name=node)
    digest = export_textured_glb(scene, out / "south-hall.glb")
    meta = {
        "assembly": "south-hall.glb",
        "assembly_sha256": digest,
        "baseline": "baseline.glb",
        "baseline_sha256": baseline_hash,
        "baseline_tile_sha256": source_hash,
        "feature_id": FEATURE,
        "axes": "X east, Y up, Z south",
        "origin_east_up_south_m": offset.tolist(),
        "bounds_wsen": grid.bounds,
        "meters_per_stud": METERS_PER_STUD,
        "wall_base_navd88_m": base,
        "eave_navd88_m": EAVE_M,
        "extent_m": scene.extents.tolist(),
        "extent_studs": (scene.extents / METERS_PER_STUD).tolist(),
        "mesh_count": len(scene.geometry),
        "triangles": sum(len(m.faces) for m in scene.geometry.values()),
        "max_triangles_per_mesh": max(len(m.faces) for m in scene.geometry.values()),
        "apertures_by_face": dict(
            Counter(a["face"] for a in [*openings, *central_apertures])
        ),
        "roof": roof_evidence,
        "elevations": evidence,
        "east_entrance": {
            "sources": obs["sources"],
            "accessible_door_source": "https://odac.berkeley.edu/wayfinding/campus-buildings/south-hall",
            "stereo_controls": obs["portico"]["basis"],
            "estimates": "Repetition and profiles of the rail spindles, cornice, doors, trim, window joinery, painted finish, individual brick courses and hidden porch sections.",
        },
    }
    write_json(out / "manifest.json", meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument(
        "--campus", type=Path, default=Path("build/berkeley-walking-scale")
    )
    parser.add_argument("--output", type=Path, default=Path("build/south-hall"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory to preserve existing comparisons")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(
        dir=args.output.parent, prefix=".south-hall-"
    ) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        meta = make_model(args.cache, args.campus, stage)
        stage.rename(args.output)
    print(
        f"{meta['mesh_count']} meshes, {meta['triangles']:,} triangles -> {args.output / meta['assembly']}"
    )


if __name__ == "__main__":
    main()
