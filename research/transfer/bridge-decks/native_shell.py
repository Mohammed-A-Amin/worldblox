"""Replay a source-matched planar shell while retaining its existing floor and roof texture atlas."""

from pathlib import Path
import json, shutil, sys
import numpy as np
import trimesh
from research.berkeley.roofer.assemble import textured_native, silhouette, glb
from worldblox.export import write_json
from worldblox.verify import verify

sys.path.append(str(Path(__file__).resolve().parents[1] / "world-feature-inventory"))
from package_hedges import RoofAssembly, digest


def package(base, guides, out, fid):
    manifest = json.loads((base / "manifest.json").read_bytes())
    sources = json.loads((base / "sources.json").read_bytes())
    assert digest(base / "campus.glb") == manifest["assembly_sha256"]
    evidence = json.loads((guides / "run.json").read_bytes())
    assert evidence["construction_snapshot"] == dict(
        map=sources["map"]["responses_sha256"],
        survey=sources["survey"]["primary_lidar"]["snapshot_manifest_sha256"],
    )
    np.testing.assert_allclose(
        evidence["origin"],
        manifest["assembled_origin_east_up_south_m"],
        atol=1e-6,
        rtol=0,
    )
    file = guides / "models" / (fid + ".glb")
    assert digest(file) == evidence["features"][fid]["sha256"]
    scene = trimesh.load_scene(base / "campus.glb", process=False)
    (node,) = [n for n in scene.graph.nodes_geometry if "_" + fid + "_" in n]
    assert node.endswith("_building")
    transform, key = scene.graph[node]
    old = scene.geometry[key]
    native = trimesh.load_mesh(file, process=False)
    native.apply_transform(np.linalg.inv(transform))
    before, after = [silhouette(m) for m in [old, native]]
    common = before.intersection(after).area
    assert common / max(before.area, after.area) > 0.99
    # Match the original flat underside on all duplicated glTF corners.
    for mesh in (old, native):
        floor = mesh.vertices[np.unique(mesh.faces[mesh.face_normals[:, 1] < -0.5]), 1]
        if np.ptp(floor) > 0.01 or abs(floor.mean() - mesh.bounds[0, 1]) > 0.01:
            raise ValueError("Unresolved nonflat foundation")
    native.vertices[
        np.isclose(native.vertices[:, 1], native.bounds[0, 1], rtol=0, atol=0.001), 1
    ] = old.bounds[0, 1]
    fitted = textured_native(old, native)
    shutil.copytree(base, out, ignore=shutil.ignore_patterns("*.png", "*.jpg"))
    (row,) = [x for x in manifest["tiles"] if node.startswith(x["id"] + "_")]
    for path in ("campus.glb", row["glb"]):
        assembly = RoofAssembly((base / path).read_bytes())
        (primitive,) = assembly.tree["meshes"][assembly.nodes[node]["mesh"]][
            "primitives"
        ]
        if set(primitive["attributes"]) == {"POSITION", "TEXCOORD_0"}:
            # This shell used implicit flat normals. The writer fills all three accessors.
            primitive["attributes"]["NORMAL"] = None
        glb.replace_ground(assembly.tree, assembly.binary, assembly.nodes[node], fitted)
        assembly.write(out / path)
    diff = len(native.faces) - len(old.faces)
    row.update(triangles=row["triangles"] + diff, sha256=digest(out / row["glb"]))
    manifest.update(
        assembly_sha256=digest(out / "campus.glb"),
        assembly_bytes=(out / "campus.glb").stat().st_size,
    )
    f = next(f for f in manifest["features"] if f["id"] == fid)
    up = (
        native.vertices[np.unique(native.faces[native.face_normals[:, 1] > 1e-8]), 1]
        + transform[1, 3]
        + manifest["assembled_origin_east_up_south_m"][1]
    )
    (piece,) = f["pieces"]
    piece.pop("roof_fit", None)
    piece.update(
        roof_method="native planar survey reconstruction",
        min_roof_elevation_m=float(up.min()),
        max_roof_elevation_m=float(up.max()),
    )
    quality = json.loads((base / "quality.json").read_bytes())
    quality["triangles"] += diff
    from collections import Counter

    quality["roof_methods"] = dict(
        Counter(p["roof_method"] for f in manifest["features"] for p in f["pieces"])
    )
    sources["native_shell_trial"] = dict(
        feature=fid,
        guide_sha256=digest(file),
        map_overlap_fraction=common / max(before.area, after.area),
        base_sha256=digest(base / "campus.glb"),
    )
    for name, data in [
        ("manifest", manifest),
        ("sources", sources),
        ("quality", quality),
    ]:
        write_json(out / (name + ".json"), data)
    verify(out)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    base, guides, output = map(Path, sys.argv[1:4])
    if output.exists():
        raise ValueError("Use a fresh output directory")
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "package"
        package(base, guides, staged, sys.argv[4])
        staged.rename(output)
