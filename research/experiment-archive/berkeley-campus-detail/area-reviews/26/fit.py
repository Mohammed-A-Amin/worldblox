"""Inspect and fit Birge Hall in the Berkeley shared east/up/south frame."""
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from shapely.geometry import Polygon
from shapely import union_all

from worldblox.grid import Grid
from worldblox.survey import Survey

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
ROOT = Path(".cache/worldblox/survey")
sys.path.insert(0, "research/berkeley/accuracy-pilot")
from benchmark_native import geometry_columns, once

selected_payloads = runpy.run_path(str(OUT.parent / "02/check_crosswalk.py"))["selected_payloads"]


def load(build):
    manifest = json.loads((build / "Rebuilt/geometry/manifest.json").read_text())
    place = once(build)
    meta = json.loads(place.with_name("conversion.json").read_text())
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    entries = {e["key"]: e for e in meta["meshes"] if "w24024501" in e["node"]}
    payloads = selected_payloads(place, set(entries))
    meshes = {
        entries[key]["node"]: ((geometry_columns(entries[key], data)[0].astype(float)
                                + entries[key]["center"]) * meta["metersPerStud"] + origin)
        for key, data in payloads.items()
    }
    return manifest, meshes, origin, list(entries.values())


def survey_for(manifest):
    grid = Grid(manifest["bounds_wsen"])
    derived = ROOT / "derived/24e46ae809798600"
    with np.load(derived / "CA_AlamedaCo_3_2021/raster.npz") as p, np.load(
        derived / "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/raster.npz"
    ) as r:
        return Survey(grid, p["ground"], p["surface"], r["ground"], r["surface"], None, None, {})


def roof(meshes):
    return next(triangles for node, triangles in meshes.items() if node.endswith("roof-finish"))


def plot(manifest, meshes, well, island):
    import rasterio
    from PIL import Image, ImageDraw
    from pyproj import Transformer

    triangles = roof(meshes)
    west, north, east, south = 832, 330, 884, 380
    x, z = np.arange(west+.5, east), np.arange(north+.5, south)
    a, b = np.meshgrid(x, z)
    survey = survey_for(manifest)
    path = ROOT / "raw/naip-2022/24e46ae809798600/rgba-nir.tif"
    with rasterio.open(path) as ds:
        t = Transformer.from_crs(4326, ds.crs, always_xy=True)
        xx, zz = np.meshgrid(np.arange(west+.25,east,.5),np.arange(north+.25,south,.5))
        uv = t.transform(*survey.grid.lonlat(xx.ravel(),zz.ravel()))
        image = np.asarray(list(ds.sample(zip(*uv), indexes=[1,2,3]))).reshape(*xx.shape,3)
    fields = [survey.surface(a,b), survey.reference_surface(a,b)]
    planes = []
    for field in fields:
        v = np.uint8(np.clip((np.nan_to_num(field)-119)*35, 0, 255))
        planes.append(Image.fromarray(np.stack((v, 255-v, v//2),axis=2)))
    planes.append(Image.fromarray(image))
    zoom = 10
    output = Image.new("RGB",((east-west)*zoom*3,(south-north)*zoom+24))
    for i,(panel,title) in enumerate(zip(planes,("2021 lidar","2018 lidar","May 2022 NAIP"))):
        offset = i*(east-west)*zoom
        output.paste(panel.resize(((east-west)*zoom,(south-north)*zoom),Image.Resampling.NEAREST),(offset,24))
        d = ImageDraw.Draw(output)
        d.text((offset+20,4),title,fill="white")
        for k in range(835,884,5):
            d.text((offset+(k-west)*zoom,12),str(k),fill="white")
        for k in range(335,380,5):
            d.text((offset,(k-north)*zoom+24),str(k),fill="white")
        if i < 2:
            for poly, color in ((well, "cyan"), (island, "#ffdb6d")):
                d.line([(offset+(x-west)*zoom,24+(z-north)*zoom) for x,z in poly.exterior.coords],
                       fill=color, width=2)
        for tri in triangles:
            d.line([(offset+(a-west)*zoom,24+(b-north)*zoom) for a,_,b in [*tri,tri[0]]],
                   fill="white",width=1)
    output.save(OUT / "roof-evidence.png")


def triangulate_surface(polygon, y):
    from shapely import constrained_delaunay_triangles

    faces = []
    for triangle in constrained_delaunay_triangles(polygon).geoms:
        x, z = np.asarray(triangle.exterior.coords)[:3].T
        face = np.column_stack((x, np.full(3, y), z))
        if np.cross(face[1] - face[0], face[2] - face[0])[1] < 0:
            face = face[::-1]
        faces.append(face)
    return faces


def walls(polygon, top, bottom, *, inward):
    from shapely.geometry.polygon import orient

    edge = list(orient(polygon, sign=-1 if inward else 1).exterior.coords)
    faces = []
    for (x1, z1), (x2, z2) in zip(edge[:-1], edge[1:]):
        a, b, c, d = ([x1, bottom, z1], [x2, bottom, z2],
                      [x2, top, z2], [x1, top, z1])
        faces.extend(((a, c, b), (a, d, c)))
    return faces


def top_at(triangles, xy):
    heights = np.full(len(xy), -np.inf)
    for tri in triangles:
        p = tri[:, [0, 2]]
        edges = (p[1:] - p[0]).T
        if abs(np.linalg.det(edges)) < 1e-9:
            continue
        weights = (xy - p[0]) @ np.linalg.inv(edges).T
        inside = (weights >= -1e-7).all(axis=1) & (weights.sum(axis=1) <= 1 + 1e-7)
        y = tri[0, 1] + weights[inside] @ (tri[1:, 1] - tri[0, 1])
        heights[inside] = np.maximum(heights[inside], y)
    return heights


def fit_breaks(xy, values, axis, center):
    from itertools import product
    from shapely.geometry import box

    local = (xy - center) @ axis.T
    observed = values < 124.0
    chosen = None
    # NAIP and the 2021 raster bracket the long sides. Sweep each bracket
    # in 0.25 m steps against primary-flight cells only.
    for lo, hi, north, south in product(
        np.arange(-12.25, -10.24, .25), np.arange(1.25, 3.76, .25),
        np.arange(-5.25, -3.74, .25), np.arange(7.25, 9.26, .25)
    ):
        limits = (lo, north, hi, south)
        inside = ((local >= [lo, north]) & (local <= [hi, south])).all(axis=1)
        score = np.count_nonzero(inside != observed)
        tie = np.linalg.norm(np.array(limits) - [-11.5, -4.5, 2, 8])
        if chosen is None or (score, tie) < chosen[0]:
            chosen = ((score, tie), limits, inside)
    assert chosen is not None
    _, limits, inside = chosen
    well = Polygon(np.asarray(box(*limits).exterior.coords) @ axis + center)
    floor = float(np.median(values[inside & (values < 122.0)]))
    return well, limits, floor, chosen[0][0]


def main():
    from hashlib import file_digest
    from shapely import contains_xy
    from shapely.geometry import box
    import trimesh

    current = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "refined"
    manifest, meshes, origin, selected = load(current)
    _, stock, stock_origin, stock_selected = load(BASE.parent / "berkeley-native-p516")
    assert np.array_equal(origin, stock_origin)
    triangles = roof(meshes)
    cap = np.isclose(triangles[:, :, 1], 124.25).all(axis=1)
    cap_outline = union_all([Polygon(tri[:, [0, 2]]) for tri in triangles[cap]])
    # Use the surveyed building's approximately east–west south eave for orientation.
    edge = np.array([879.8960244750978, 363.56101882934576]) - [843.8308839416504, 373.4616833496094]
    east = edge / np.linalg.norm(edge)
    axis = np.array([east, [-east[1], east[0]]])
    center = np.array([859., 354.])
    survey = survey_for(manifest)
    xy, primary = survey.surface_observations(cap_outline.bounds)
    uv = (xy - center) @ axis.T
    region = ((uv >= [-14, -6]) & (uv <= [5, 10])).all(axis=1)
    region &= contains_xy(cap_outline.buffer(-.5), *xy.T)
    fit = region & np.isfinite(primary)
    well, limits, floor, errors = fit_breaks(xy[fit], primary[fit], axis, center)
    assert cap_outline.boundary.distance(well) > .5
    # NAIP shows a central equipment island. Keep one simple raised mass
    # inside the well and use only 2021 cells to fit its representative level.
    island = Polygon(np.asarray(box(-10.6, -1.1, 1.2, 5.25).exterior.coords) @ axis + center)
    island_samples = fit & contains_xy(island, *xy.T)
    island_y = float(np.median(primary[island_samples]))
    assert well.contains(island) and island.distance(well.boundary) > .2
    assert floor < island_y < 124.25
    top_faces = triangulate_surface(cap_outline.difference(well), 124.25)
    well_faces = triangulate_surface(well.difference(island), floor) + walls(well, 124.25, floor, inward=True)
    island_faces = triangulate_surface(island, island_y) + walls(island, island_y, floor, inward=False)
    candidate = np.concatenate((triangles[~cap], top_faces, well_faces, island_faces))

    # Cut the same footprint in the native collision shell. Check for any
    # separate Birge geometry that would still cover the opening.
    collision_node = next(key for key in meshes if key.startswith("Collision-"))
    collision = meshes[collision_node]
    collision_cap = np.isclose(collision[:, :, 1], 124.25).all(axis=1)
    assert union_all([Polygon(t[:, [0, 2]]) for t in collision[collision_cap]]).symmetric_difference(cap_outline).area < .002
    new_collision = np.concatenate((collision[~collision_cap], top_faces, well_faces, island_faces))
    interior = contains_xy(well.buffer(-.5), *xy.T)
    assert interior.any()
    others = [t for node, t in meshes.items() if node != collision_node and not node.endswith("roof-finish")]
    assert np.all(top_at(np.concatenate(others), xy[interior]) < floor)
    visible = top_at(candidate, xy)
    assert np.allclose(visible[interior], top_at(new_collision, xy[interior]))
    assert np.all(visible[interior] < 124.25)
    assert np.allclose(visible[~contains_xy(well, *xy.T)], top_at(triangles, xy)[~contains_xy(well, *xy.T)])
    # Check shared eave endpoints, every vertical seam, and recessed surface coverage.
    patch_edges = trimesh.Trimesh(np.concatenate((top_faces, well_faces, island_faces)).reshape(-1, 3),
                                  np.arange(3*(len(top_faces)+len(well_faces)+len(island_faces))).reshape(-1,3))
    counts = np.bincount(patch_edges.edges_unique_inverse)
    assert counts.max() == 2 and patch_edges.is_winding_consistent
    outside_edge = patch_edges.vertices[patch_edges.edges_unique[counts == 1]]
    from shapely.geometry import LineString
    assert all(cap_outline.boundary.distance(LineString(e[:, [0, 2]])) < 1e-7
               and np.allclose(e[:, 1], 124.25) for e in outside_edge)
    assert np.isclose(np.linalg.norm(outside_edge[:, 0] - outside_edge[:, 1], axis=1).sum(),
                      cap_outline.length, atol=.0001)

    def stats(predicted, observed):
        errors = np.abs(predicted - observed)
        return {"mean_abs_m": float(errors.mean()), "median_abs_m": float(np.median(errors)),
                "p90_abs_m": float(np.quantile(errors, .9))}

    holdout = survey.reference_surface(*xy.T)
    check = region & np.isfinite(holdout)
    grades = {}
    for name, mask in (("fixed_region", check), ("well_interior", check & interior)):
        grades[name] = {"samples": int(mask.sum()), "stock": stats(top_at(roof(stock), xy[mask]), holdout[mask]),
                        "input": stats(top_at(triangles, xy[mask]), holdout[mask]),
                        "patch": stats(visible[mask], holdout[mask])}
        assert grades[name]["patch"]["mean_abs_m"] < grades[name]["input"]["mean_abs_m"]

    def export(name, faces):
        artifact = OUT / name
        mesh = trimesh.Trimesh((faces - origin).reshape(-1, 3),
                               np.arange(faces.size // 3).reshape(-1, 3), process=False)
        mesh.export(artifact)
        reread = trimesh.load(artifact, force="mesh", process=False)
        np.testing.assert_allclose(reread.triangles + origin, faces, atol=1e-5, rtol=0)
        return len(faces)

    def digest(path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    result = {
        "area_id": "26", "covered_ids": ["w24024501"], "tile_ids": ["r02_c05"],
        "id": "w24024501", "name": "Birge Hall", "status": "local_patch_verified",
        "completed": 1964, "input": str(current),
        "transform": {"axes": "east/up/south", "origin_absolute_m": origin.tolist(),
                      "export": "absolute east/up/south metres minus origin",
                      "packed_input": "(packed_position + mesh_center) * 0.28 + origin"},
        "fit": {"basis": axis.tolist(), "center_east_south_m": center.tolist(),
                "well_local_min_u_min_v_max_u_max_v_m": limits, "well_polygon_absolute_east_south_m": list(well.exterior.coords),
                "well_area_m2": well.area, "floor_elevation_m": floor, "native_cap_elevation_m": 124.25,
                "island_polygon_absolute_east_south_m": list(island.exterior.coords),
                "island_elevation_m": island_y, "primary_region_cells": int(fit.sum()),
                "2021_threshold_m": 124, "2021_classification_mismatches": int(errors)},
        "holdout_2018": grades,
        "attachment": {"well_to_native_cap_margin_m": cap_outline.boundary.distance(well),
                       "well_interior_vertical_probes": int(interior.sum()),
                       "visual_and_collision_match": True, "other_birge_geometry_occluding_well_probes": 0,
                       "boundary_edges_match_existing_cap_perimeter": True,
                       "consistent_patch_winding": True, "obj_readback_tolerance_m": 1e-5},
        "replace_nodes": {
            next(k for k in meshes if k.endswith("roof-finish")): {
                "file": "birge-roof-finish.obj", "faces": export("birge-roof-finish.obj", candidate)},
            collision_node: {
                "file": "birge-collision.obj", "faces": export("birge-collision.obj", new_collision)}
        },
        "material": "Keep existing perimeter roof finish. Well lining and equipment finish unresolved; OBJ carries geometry only.",
        "native_chunks": {role: [item["key"] for item in entries]
                          for role, entries in (("input", selected), ("stock", stock_selected))},
        "source_sha256": {
            str(path): digest(path) for path in (
                current / "Rebuilt/geometry/manifest.json",
                ROOT / "derived/24e46ae809798600/CA_AlamedaCo_3_2021/raster.npz",
                ROOT / "derived/24e46ae809798600/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/raster.npz",
                ROOT / "raw/naip-2022/24e46ae809798600/rgba-nir.tif",
            )
        },
        "evidence": {
          "primary_lidar": {"date": "2021", "url": "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json"},
          "holdout_lidar": {"date": "2018", "url": "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json"},
          "naip": {"date": "2022-05-18", "artifact": "roof-evidence.png", "role": "rectangular roof recess and equipment context",
                   "url": "https://www.fsa.usda.gov/resources/programs/national-agriculture-imagery-program",
                   "note": "Source imagery is displaced at the roof relative to the survey. Used for interpretation, not coordinate fitting."},
          "campus_exterior": {"date": "capture unknown; asset path dated April 2024",
                              "url": "https://www.berkeley.edu/map/birge-hall/",
                              "observations": "Tall narrow, vertically aligned repeated façade openings behind trees. Photo occlusion prevents a complete elevation count."},
          "campus_history": {"url": "https://www.berkeley.edu/about/history-discoveries/", "completed": 1964},
          "space_plan": {"url": "https://digicoll.lib.berkeley.edu/record/265181/files/berkeley_space_plan_v2_2.pdf",
                         "role": "Historical sixth-floor plan and material evidence. The narrative identifies a red ceramic tile roof, fifth-floor false balconies and two covered glass-sided connections on Birge’s north and east sides. The historical courtyard is between Birge and LeConte.",
                         "pages": "II 2.1–2.7, including PDF page 29",
                         "comparison": "May 2022 imagery shows a red-brown perimeter around a light central equipment area. The historical plan does not date the present equipment layout."}
        },
        "limitations": [
          "Roof equipment represented as one aggregate mass. The 1 m survey raster does not resolve small units.",
          "2018 was withheld from this fit; it was available to parts of the upstream campus reconstruction.",
          "2018 and May 2022 establish persistence of the recess; individual present-day equipment and surfaces remain unverified.",
          "Window positions and exact opening count remain unregistered. Tree-obscured lower elevations, complete north and east connector walls, courtyard ground shape and recessed well wall finishes are unverified.",
          "No full campus build or Studio check performed."
        ]
    }
    plot(manifest, meshes, well, island)
    (OUT / "review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"fit": result["fit"], "holdout": grades, "attachment": result["attachment"]}, indent=2))


if __name__ == "__main__":
    main()
