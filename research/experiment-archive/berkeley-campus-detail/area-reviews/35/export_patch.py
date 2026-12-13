"""Rebase the sealed portal and add the photo-measured central stringcourse."""
from hashlib import sha256

from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from shapely.ops import unary_union

from measure import OUT, ROOT, np, read, save, trimesh


def main():
    evidence = read(OUT / "measurements.json")
    prior_reference = ROOT / "research/berkeley/giannini-portal/construction.json"
    source = ROOT / "build/giannini-portal/giannini-portal-studio.glb"
    assert sha256(source.read_bytes()).hexdigest() == read(prior_reference)["exports"]["studio"]
    model = trimesh.load(source, force="scene", process=False)
    old_manifest = ROOT / "build/berkeley-walking-survey-v4/manifest.json"
    old_origin = np.array(read(old_manifest)["assembled_origin_east_up_south_m"])
    origin = np.array(evidence["assembled_origin_m"])
    model.apply_translation(old_origin - origin)
    edge = evidence["walls"]["w24025042-e0006"]
    start, axis, outward = (np.array(edge[key]) for key in ("start", "axis", "outward"))

    def station_up(xyz):
        world = xyz + origin
        return np.c_[(world[:, [0, 2]] - start) @ axis, world[:, 1]]


    placed = {node: model.geometry[model.graph[node][1]].copy()
              for node in model.graph.nodes_geometry}
    for node, mesh in placed.items():
        mesh.apply_transform(model.graph[node][0])
    print("Prior portal parts", list(placed))
    front_name = next(name for name in placed if "front" in name)
    front = placed[front_name]
    trim = np.array(evidence["trim_station_elevation_m_plane_projections"]["central_stringcourse"])
    projected_front = unary_union([Polygon(station_up(triangle)) for triangle in front.triangles])
    area_on_stone = projected_front.intersection(Polygon(trim)).area / Polygon(trim).area
    assert area_on_stone > 0.99, area_on_stone

    # A shallow profile is inferred. The photograph establishes only the face outline.
    depth = np.c_[trim, np.ones(4)] @ evidence["portal_plane_depth_coefficients_for_station_elevation_constant"]
    vertices = []
    for relief in (-0.01, 0.035):
        xy = start + trim[:, :1] * axis + (depth + relief)[:, None] * outward
        vertices.extend(np.c_[xy[:, 0], trim[:, 1], xy[:, 1]] - origin)
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    for index in range(4):
        following = (index + 1) % 4
        faces.extend([[index, following, following+4], [index, following+4, index+4]])
    band = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    band.fix_normals()
    assert band.is_watertight and band.volume > 0
    band.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            name="Pale limestone", baseColorFactor=[0.70, 0.66, 0.60, 1.0], roughnessFactor=0.94
        )
    )
    placed["photo-marked-central-stringcourse"] = band

    mesh_summary = {}
    for name, mesh in placed.items():
        world = mesh.vertices + origin
        offsets = (world[:, [0, 2]] - start) @ outward
        local = station_up(mesh.vertices)
        assert offsets.min() > edge["packed"]["normal_offset_bounds_m"][1]
        assert local[:, 0].min() > 0 and local[:, 0].max() < edge["length_m"]
        assert (mesh.area_faces > 1e-12).all()
        assert np.isfinite(world).all()
        for field in ("baseColorTexture", "normalTexture", "metallicRoughnessTexture",
                      "occlusionTexture", "emissiveTexture"):
            assert getattr(mesh.visual.material, field, None) is None
        assert getattr(mesh.visual.material, "alphaMode", None) in (None, "OPAQUE")
        mesh_summary[name] = {
            "triangles": len(mesh.faces), "station_bounds_m": [local[:, 0].min(), local[:, 0].max()],
            "elevation_bounds_m": [world[:, 1].min(), world[:, 1].max()],
            "outward_offsets_m": [offsets.min(), offsets.max()],
        }
    destination = OUT / "giannini-southeast-portal-patch.glb"
    scene = trimesh.Scene()
    for name, mesh in placed.items():
        scene.add_geometry(mesh, geom_name=name, node_name=name)
    scene.export(destination)
    reopened = trimesh.load(destination, force="scene", process=False)
    assert reopened.geometry.keys() == placed.keys()
    for name, mesh in placed.items():
        np.testing.assert_array_equal(reopened.geometry[name].triangles, mesh.triangles.astype("float32"))
    save("mesh-verification.json", {
        "sha256": sha256(destination.read_bytes()).hexdigest(),
        "source_portal_sha256": sha256(source.read_bytes()).hexdigest(),
        "old_origin_m": old_origin.tolist(), "patch_origin_m": origin.tolist(),
        "local_axis_order": ["east", "up", "south"], "units": "meters",
        "mesh_parts": mesh_summary, "stringcourse_overlap_with_prior_stone_area_fraction": area_on_stone,
        "stringcourse_inferred_outward_relief_m": 0.035,
        "round_trip": "All named local triangles match float32 GLB export exactly.",
    })
    photo = Image.open(OUT / "haviland-entry.jpg").convert("RGB")
    draw = ImageDraw.Draw(photo)
    marks = read(OUT / "landmarks.json")["haviland"]["reference_pixels"]
    for points in marks.values():
        for point in points:
            if point is not None:
                x, y = point
                draw.ellipse((x-3, y-3, x+3, y+3), outline="yellow", width=2)
    photo.save(OUT / "haviland-marked.jpg", quality=92)
    print("Verified mesh parts and faces", len(placed), sum(len(mesh.faces) for mesh in placed.values()))
    print("Stringcourse support", area_on_stone)


if __name__ == "__main__":
    main()
