"""Exercise exact Esplanade selective replacement on the original packed native tile."""

from pathlib import Path

import numpy as np
import trimesh

from audit_native_walls import once, read_manifest
from native_esplanade_trees import replay_esplanade_trees
from prototype import BUILD, ROOT, TILE, decode
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


manifest = read_manifest(BUILD)
origin = np.array(manifest["assembled_origin_east_up_south_m"])
grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
_, scenery, _ = load_map(grid, Path(".cache/osm"), building_passages=True)
survey = prepare_survey(grid, Path(".cache/worldblox"), source="alameda", imagery=False)
meshes = decode(once(BUILD), origin, lambda row: row["node"].startswith(TILE + "_"))
scene = trimesh.Scene()
for node, mesh in meshes.items():
    scene.add_geometry(mesh.apply_translation(-origin), node_name=node, geom_name=node)
old_trunks = {node: scene.geometry[node].triangles.copy()
              for node in scene.graph.nodes_geometry if node.startswith(TILE + "_bark_")}
old = sum(len(mesh.faces) for name, mesh in meshes.items() if name.startswith(TILE + "_foliage_"))
result = replay_esplanade_trees(scene, manifest, grid, scenery, survey, ROOT)
preserved = sum(len(scene.geometry[node].faces) for node in scene.graph.nodes_geometry
                if node.startswith(TILE + "_foliage_") and node not in result["replacement_nodes"])
assert preserved + result["replaced_crown_faces"] == old
for node, triangles in old_trunks.items():
    assert np.array_equal(scene.geometry[node].triangles, triangles)
write_json(ROOT / "selective-replay-receipt.json", result)
print(result["matched_faces"], result["route"], flush=True)
