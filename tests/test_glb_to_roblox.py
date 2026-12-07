from collections import Counter
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import pytest
import trimesh

from worldblox.glb_to_roblox import convert, face_colors, surface_parts


@pytest.mark.parametrize("ext", ["rbxlx", "rbxmx"])
def test_rotated_instanced_cuboids(tmp_path, ext):
    scene = trimesh.Scene()
    box = trimesh.creation.box(extents=[.28, .56, .84])
    t = trimesh.transformations.rotation_matrix(.61, [1, 2, 3])
    t[:3, 3] = [2.8, 5.6, 8.4]
    scene.add_geometry(box, node_name="rotated", geom_name="box", transform=t)
    scene.graph.update(frame_to="second", matrix=np.eye(4), geometry="box")
    source, output = tmp_path / "box.glb", tmp_path / f"box.{ext}"
    scene.export(source)
    assert convert(source, output)["Part"] == 2
    xml = ET.parse(output)
    assert (xml.find('.//Item[@class="Workspace"]') is not None) == (ext == "rbxlx")
    model = next(g for g in xml.findall('.//Item[@class="Model"]')
                 if g.findtext('Properties/string') == 'rotated')
    props = model.find('Item/Properties')
    size = [float(v.text) for v in props.find('Vector3')]
    cf = [float(v.text) for v in props.find('CoordinateFrame')]
    np.testing.assert_allclose(cf[:3], [10, 20, 30], atol=1e-6)
    np.testing.assert_allclose(sorted(size), [1,2,3], atol=1e-6)
    rotation = np.array(cf[3:]).reshape(3,3)
    np.testing.assert_allclose(rotation @ np.diag(np.square(size)) @ rotation.T,
                               t[:3,:3] @ np.diag([1,4,9]) @ t[:3,:3].T, atol=1e-5)


def test_wedge_vertices_cover_oblique_triangle():
    tri = np.array([[1., 4., 1.], [3., -1., 4.], [-4., 2., 2.]])
    parts = list(surface_parts([tri], [[60, 70, 80, 255]], .05, Counter()))
    corners = []
    area = 0
    for part in parts:
        _, h, d = part.size
        local = np.array([[0,-h/2,d/2],[0,h/2,d/2],[0,-h/2,-d/2]])
        corners.extend(local @ part.rotation.T + part.center)
        area += h*d/2
        assert np.linalg.det(part.rotation) == pytest.approx(1)
    for point in tri:
        assert np.min(np.linalg.norm(np.asarray(corners)-point, axis=1)) < 1e-7
    assert area == pytest.approx(np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))/2)


def test_bakes_base_texture_colors_and_uv_orientation():
    pixels = np.array([[[1, 20, 80], [100, 3, 4]], [[55, 10, 0], [30, 40, 110]]], dtype=np.uint8)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(pixels))
    visual = trimesh.visual.TextureVisuals(uv=[[.1,.7],[.4,.8],[.2,.9]],material=mat)
    mesh = trimesh.Trimesh(vertices=[[0,0,0],[1,0,0],[0,1,0]],faces=[[0,1,2]],visual=visual,process=False)
    np.testing.assert_array_equal(face_colors(mesh), [[1,20,80,255]])
