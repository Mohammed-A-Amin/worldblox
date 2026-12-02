from pathlib import Path
from runpy import run_path

import trimesh

from scripts.preview_south_hall import pack_glb


def test_studio_preserves_flat_and_authored_normals(tmp_path):
    scene = trimesh.Scene()
    for name in ("flat", "smooth"):
        mesh = trimesh.creation.box()
        mesh.visual.vertex_colors = [123, 102, 87, 255]
        scene.add_geometry(mesh, node_name=name, geom_name=name)

    def flat_face_normals(tree):
        flat = next(mesh for mesh in tree["meshes"] if mesh["name"] == "flat")
        del flat["primitives"][0]["attributes"]["NORMAL"]

    source = tmp_path / "control.glb"
    source.write_bytes(scene.export(file_type="glb", include_normals=True, tree_postprocessor=flat_face_normals))
    place = tmp_path / "control.rbxlx"
    result = pack_glb(source, place)
    counts = {mesh["name"]: mesh["counts"][1] for mesh in result["meshes"]}
    assert counts == {"flat": 6, "smooth": 8}
    verifier = Path(__file__).resolve().parents[1] / "research/transfer/paving-material/verify_place.py"
    assert run_path(str(verifier))["verify"](source, place)["faces"] == 24
