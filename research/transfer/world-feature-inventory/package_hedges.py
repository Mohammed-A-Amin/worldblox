"""Add only new hedge meshes to a frozen region export, preserving its measured geometry."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from shapely import STRtree

from worldblox.export import MAX_TRIANGLES, PALETTE, write_json
from worldblox.grid import Grid
from worldblox.mapdata import Scenery, build_scenery, load_map
from worldblox.terrain import TerrainFaces
from worldblox.verify import verify

sys.path.append(str(Path(__file__).resolve().parents[2] / "berkeley/wall-observability"))
from setback_trial import RoofAssembly, digest, set_mesh


def append_mesh(raw, name, mesh, ground_name):
    tree = raw.tree
    node = dict(raw.nodes[ground_name], mesh=len(tree["meshes"]), name=name)
    tree["scenes"][0]["nodes"].append(len(tree["nodes"]))
    tree["nodes"].append(node)
    tree["meshes"].append({"name": name, "primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 0}}]})
    raw.nodes[name] = node
    set_mesh(raw, name, mesh)


def package(base, output):
    def load(name):
        return json.loads((base / name).read_bytes())

    m = load("manifest.json")
    sources = load("sources.json")
    assert digest(base / "campus.glb") == m["assembly_sha256"]
    grid = Grid(m["bounds_wsen"])
    _, scene, evidence = load_map(grid, Path(".cache/osm"))
    assert sources["map"]["responses_sha256"] == evidence["responses_sha256"]
    hedges = [f for f in scene.features if f.kind == "hedge"]
    scene = Scenery(hedges, STRtree([f.geometry for f in hedges]), grid.polygon)
    shutil.copytree(base, output, ignore=shutil.ignore_patterns("*.png", "*.jpg", "cameras.json"))
    assembly = RoofAssembly((base / "campus.glb").read_bytes())
    origin = np.array(m["assembled_origin_east_up_south_m"])
    quality = load("quality.json")
    triangles = 0
    tiles = 0
    camera = None
    for row, tile in zip(m["tiles"], grid.tiles(), strict=True):
        heights = np.load(base / "terrain" / (row["id"] + ".npy"))
        meshes = build_scenery(scene, tile.polygon, None, heights)
        if not meshes:
            continue
        (material, mesh), = meshes
        faces = len(mesh.faces)
        assert faces <= MAX_TRIANGLES and material == "foliage"
        feature = next((f for f in hedges if tile.polygon.contains(f.centerline) and f.centerline.length > 4), None)
        if camera is None and feature is not None:
            line = feature.centerline
            pt = np.array(line.interpolate(.5, normalized=True).coords[0])
            vec = pt - line.interpolate(.49, normalized=True).coords[0]
            eye = pt + np.array([-vec[1], vec[0]]) * 5 / np.linalg.norm(vec)
            z = TerrainFaces(tile.polygon.bounds, heights).height(np.array([pt, eye]))
            camera = dict(eye=([eye[0],z[1]+1.65,eye[1]]-origin).tolist(),
                          target=([pt[0],z[0]+.7,pt[1]]-origin).tolist())
        mesh.apply_translation(-origin-np.array(row["translation_in_assembled_m"]))
        mesh.visual.vertex_colors = [*PALETTE[material], 255]
        path = output / row["glb"]
        raw = RoofAssembly(path.read_bytes())
        for target in (raw, assembly):
            append_mesh(target, row["id"]+"_hedges", mesh, row["id"]+"_ground")
        raw.write(path)
        row.update(sha256=digest(path), triangles=row["triangles"]+faces, meshes=row["meshes"]+1)
        triangles += faces
        tiles += 1
        quality["largest_mesh_triangles"] = max(quality["largest_mesh_triangles"], faces)
    assembly.write(output / "campus.glb")
    m.update(assembly_sha256=digest(output/"campus.glb"), assembly_bytes=(output/"campus.glb").stat().st_size)
    quality["triangles"] += triangles
    quality["mesh_count"] += tiles
    sources["hedges"] = dict(base_sha256=digest(base/"campus.glb"), ids=[f.id for f in hedges],
                             dimensions=evidence.get("hedge_dimensions"), tiles=tiles, triangles=triangles,
                             tagged_height=sum("height" in f.tags for f in hedges),
                             tagged_width=sum("width" in f.tags for f in hedges))
    for name, data in [("sources",sources), ("manifest",m), ("quality",quality), ("cameras",[camera] if camera else [])]:
        write_json(output / (name+".json"), data)
    verify(output)
    print(sources["hedges"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.base, args.output)
