"""Fit the elevation of one surveyed pavement span and preserve nearby lawn clearance."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.survey import prepare_survey
from worldblox.verify import verify

sys.path.append(str(Path(__file__).resolve().parents[2] / "berkeley/roof-residuals"))
from assembly import RoofAssembly


def main(base, out):
    manifest = json.loads((base / "manifest.json").read_bytes())
    tile = next(t for t in manifest["tiles"] if t["id"] == "r04_c07")
    scene = trimesh.load_scene(base / tile["glb"], process=False)
    origin = np.array(manifest["assembled_origin_east_up_south_m"]) + tile["translation_in_assembled_m"]
    edge = json.loads(Path("build/wall-observability/edges.json").read_bytes())["features"]["w24025043-e0013"]
    start, axis, normal = map(np.array, (edge["start"], edge["axis"], edge["outward"]))
    survey = prepare_survey(Grid(manifest["bounds_wsen"]), Path(".cache/worldblox"))
    along, depth = np.meshgrid(np.arange(10., 30., .5), np.arange(5.5, 9., .25))
    xy = start + along.reshape(-1, 1)*axis + depth.reshape(-1, 1)*normal

    def surface(owner, name):
        return mesh_heights(_world_mesh(owner, [tile["id"] + name], origin), xy)

    road_name = tile["id"] + "_asphalt_0"
    before = surface(scene, "_asphalt_0")
    under = np.fmax(surface(scene, "_ground"), surface(scene, "_grass_4"))
    primary = survey.observed_ground(*xy.T)
    reference = survey.reference_ground(*xy.T)
    # Keep two centimetres above the modeled terrain and lawn where they overlap.
    lowering = min(np.nanmedian(before-primary), np.nanmin(before-under) - .02)
    assert .03 < lowering < .23 and np.isfinite(before).all()
    transform, key = scene.graph[road_name]
    vertices = scene.geometry[key].vertices
    world = trimesh.transform_points(vertices, transform) + origin
    delta = world[:, [0, 2]] - start
    s, d = delta @ axis, delta @ normal
    # Four-metre transitions keep both joins continuous. End before the mapped
    # bollard and the cross-path. Move both faces of the closed pavement solid.
    weights = np.clip(np.minimum(s-6, 34-s)/4, 0, 1) * ((d > 4.8) & (d < 9.6))
    corrected = vertices.copy()
    assert np.allclose(transform[:3,:3], np.eye(3))
    corrected[:, 1] -= lowering * weights
    out.mkdir()
    (out / "tiles").mkdir()
    for filename in ["terrain","place_tiles.luau","scale-28m.glb","quality.json","sources.json"]:
        (out / filename).symlink_to((base / filename).resolve())
    for t in manifest["tiles"]:
        if t != tile:
            (out / t["glb"]).symlink_to((base / t["glb"]).resolve())
    for row, field, checksum in [(tile,"glb","sha256"),(manifest,"assembly","assembly_sha256")]:
        raw = RoofAssembly((base / row[field]).read_bytes())
        prim, = raw.tree["meshes"][raw.nodes[road_name]["mesh"]]["primitives"]
        assert "NORMAL" not in prim["attributes"]
        raw._append_vec3(prim, "POSITION", corrected)
        dest = out / row[field]
        raw.write(dest)
        row[checksum] = hashlib.sha256(dest.read_bytes()).hexdigest()
    manifest["assembly_bytes"] = (out / manifest["assembly"]).stat().st_size
    write_json(out / "manifest.json", manifest)
    shutil.copyfile(base / "cameras.json", out / "cameras.json")
    verify(out)
    after = surface(trimesh.load_scene(out / tile["glb"], process=False), "_asphalt_0")
    assert np.min(after-under) > .018
    results = dict(samples=len(xy), fitted_lowering_m=lowering, vertices_changed=int((weights>0).sum()),
                   min_clearance_m=float(np.min(after-under)))
    for name, obs in [("construction",primary),("older",reference)]:
        valid=np.isfinite(obs)
        results[name] = dict(samples=int(valid.sum()),mae_before_m=np.mean(abs(before[valid]-obs[valid])),
                             mae_after_m=np.mean(abs(after[valid]-obs[valid])))
    write_json(out / "frontage-paving-grade.json", results)
    print(results)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
