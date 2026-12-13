"""Fit to the 2021 flight and grade a reopened Hillside 5 roof against 2018."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
import shapely
from shapely.geometry import Polygon, LineString
from shapely.ops import split, triangulate
import trimesh

from check_area import (OUT, FEATURE, PLACE, MANIFEST, CONVERSION, MAP, digest, read,
                        geometry_columns, selected_payloads, model, mesh_heights, stats)

PREFIX = "r00_c07_w35894521_0_0_0_building"
FLOOR = PREFIX
ROOF = f"{PREFIX}-roof-finish"
WALL = f"{PREFIX}-wall-finish"
COLLISION = f"Collision-{PREFIX}"

def raster_grade(manifest, baseline, candidate, offset):
    from worldblox.grid import Grid
    from worldblox.roof_fit import roof_observation_mask
    from worldblox.survey import Survey
    from worldblox.terrain_fit import raster_centers

    grid = Grid(manifest["bounds_wsen"])
    elements = read(MAP)["elements"]
    nodes = {item["id"]: item for item in elements if item["type"] == "node"}
    way = next(item for item in elements if item["type"] == "way" and item["id"] == int(FEATURE[1:]))
    outline = Polygon([grid.project(nodes[n]["lon"],nodes[n]["lat"]) for n in way["nodes"]]).buffer(-.75)
    xy = raster_centers(outline.bounds, 1., (.5, .5))
    xy = xy[shapely.contains_xy(outline,*xy.T)]
    root = Path(".cache/worldblox/survey/derived/24e46ae809798600")
    primary = root / "CA_AlamedaCo_3_2021/raster.npz"
    reference = root / "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/raster.npz"
    with np.load(primary) as p, np.load(reference) as r:
        survey = Survey(grid, p["ground"], p["surface"], r["ground"], r["surface"], None,None,{})
    older = survey.reference_surface(*xy.T)
    keep = np.isfinite(older) & (older > survey.ground(*xy.T) + 1.4)
    keep &= roof_observation_mask(survey, xy)
    older = older[keep] - offset
    results = {label: stats(mesh_heights(mesh,xy[keep]),older)
               for label,mesh in (("before",baseline),("after",candidate))}
    return results | {"raster_sha256":{"primary":digest(primary),"reference":digest(reference)}}

def main():
    manifest = read(MANIFEST)
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    conversion = read(CONVERSION)
    scale = conversion["metersPerStud"]
    entries = {e["key"]: e for e in conversion["meshes"] if e["node"] in (ROOF, FLOOR, COLLISION, WALL)}
    native = {entries[k]["node"]: (geometry_columns(entries[k], blob)[0].astype(float)
              + entries[k]["center"]) * scale + origin
              for k, blob in selected_payloads(PLACE, set(entries))}
    mesh_xy = native[ROOF][:, :, [0, 2]].reshape(-1, 2)
    plan = Polygon(mesh_xy[np.unique(mesh_xy, axis=0, return_index=True)[1]]).convex_hull
    assert len(plan.exterior.coords) == 5
    center = np.asarray(plan.centroid.coords[0])
    edge = np.diff(np.asarray(plan.exterior.coords), axis=0)
    axis = edge[np.argmax(np.linalg.norm(edge, axis=1))]
    axis *= np.sign(axis[0])
    axis /= np.linalg.norm(axis)
    transverse = np.array([-axis[1], axis[0]])
    paths = {role: Path(".cache/return-roofs-campus") / f"{FEATURE}-{role}.npy"
             for role in ("primary", "reference")}
    p, r = (np.load(paths[role]) for role in ("primary", "reference"))
    offset = -0.01499176025390625
    def planes(b):
        peak, ridge, slope, tilt, start, end, hip = b
        # Coefficients in (along ridge, across ridge, height offset) form.
        return np.asarray([[tilt, -slope, peak+slope*ridge],
                           [tilt, slope, peak-slope*ridge],
                           [tilt+hip, 0, peak-hip*start],
                           [tilt-hip, 0, peak+hip*end]])
    def design(xy):
        return np.column_stack(((xy-center)@axis, (xy-center)@transverse, np.ones(len(xy))))
    fit = least_squares(lambda b: np.min(design(p[:,:2])@planes(b).T,axis=1)-p[:,2],
                        [144,0,.5,0,-8,8,.5],
                        bounds=([141,-5,.05,-.3,-25,0,.05],[146,5,1,.3,0,25,1]),
                        loss="soft_l1", f_scale=.15)
    assert fit.success
    coefficients = planes(fit.x)
    roof_faces = []
    for plane in coefficients:
        face = plan
        for other in coefficients:
            delta = plane-other
            normal = delta[0]*axis + delta[1]*transverse
            if np.linalg.norm(normal) < 1e-10:
                continue
            on_line = center - delta[2]*normal/(normal@normal)
            tangent = np.array([-normal[1],normal[0]])/np.linalg.norm(normal)
            face_parts = split(face, LineString([on_line - 300*tangent, on_line + 300*tangent]))
            face = next((part for part in face_parts.geoms
                         if (np.asarray(part.representative_point().coords[0])-on_line)@normal < 1e-9), None)
            if face is None:
                break
        if face is not None:
            for tri in triangulate(face):
                xy = np.asarray(tri.exterior.coords[:3])
                roof_faces.append(np.column_stack((xy[:,0], design(xy)@plane, xy[:,1])))

    # Weld the independent plane intersections and keep the source plan boundary.
    roof = trimesh.Trimesh(vertices=np.round(np.asarray(roof_faces).reshape(-1,3),8),
                          faces=np.arange(3*len(roof_faces)).reshape(-1,3), process=True)
    face_normals = roof.face_normals[:,1]
    roof.faces[face_normals < 0] = roof.faces[face_normals < 0, ::-1]
    boundary = roof.edges_unique[np.bincount(roof.edges_unique_inverse) == 1]
    footprint = shapely.MultiPoint(roof.vertices[:, [0, 2]]).convex_hull
    assert plan.symmetric_difference(footprint).area < 1e-5
    # Vertical sides and flat base provide a separate closed collision candidate.
    bottom = roof.vertices.copy()
    bottom[:,1] = native[FLOOR][0,0,1]
    n = len(bottom)
    side_faces = [[a,b,b+n] for a,b in boundary] + [[a,b+n,a+n] for a,b in boundary]
    collision = trimesh.Trimesh(vertices=np.vstack((roof.vertices,bottom)),
                               faces=np.vstack((roof.faces, side_faces, (roof.faces+n)[:,::-1])), process=True)
    collision.fix_normals()
    assert collision.is_volume
    assert np.all(roof.area_faces > 0) and np.all(collision.area_faces > 0)

    tile = next(t for t in manifest["tiles"] if t["id"] == "r00_c07")
    shift = np.asarray([tile["bounds_east_south_m"][0], origin[1], tile["bounds_east_south_m"][1]])
    path = OUT / "hillside5-roof-candidate.npz"
    np.savez_compressed(path, roof_vertices_tile_m=roof.vertices-shift, roof_faces=roof.faces,
                        collision_vertices_tile_m=collision.vertices-shift, collision_faces=collision.faces,
                        tile_to_region_m=shift, region_to_assembled_m=-origin)
    baseline = model(np.concatenate([native[name] for name in (FLOOR, ROOF, WALL)]))
    with np.load(path) as artifact:
        new = trimesh.Trimesh(artifact["roof_vertices_tile_m"]+shift, artifact["roof_faces"], process=False)
        proxy = trimesh.Trimesh(artifact["collision_vertices_tile_m"]+shift,artifact["collision_faces"], process=False)
        assert proxy.is_volume and new.is_winding_consistent
    metrics = {}
    for role, cells in (("primary",p),("reference",r)):
        expected = cells[:,2] - (offset if role == "reference" else 0)
        before, after = [mesh_heights(mesh,cells[:,:2]) for mesh in (baseline,new)]
        assert np.array_equal(np.isfinite(before), np.isfinite(after))
        metrics[role] = dict(before=stats(before,expected), after=stats(after,expected))
    assert metrics["reference"]["after"]["p90_m"] < metrics["reference"]["before"]["p90_m"]
    report = dict(feature_id=FEATURE,tile_id=tile["id"],native_place_sha256=digest(PLACE),
                  native_manifest_sha256=digest(MANIFEST),source_cells_sha256={role:digest(path) for role,path in paths.items()},
                  source_roof_mesh_sha256=sha256(native[ROOF].astype("<f8").tobytes()).hexdigest(),
                  artifact_sha256=digest(path), metrics=metrics, old_minus_primary_datum_m=offset,
                  tile_to_region_east_up_south_m=shift.tolist(),
                  region_to_assembled_east_up_south_m=(-origin).tolist(), native_meters_per_stud=scale,
                  baseline_target_node=ROOF,native_collision_target_node=COLLISION, native_wall_join_node=WALL,
                  historic_raster=raster_grade(manifest, baseline, new, offset),
                  roof_faces=len(new.faces),collision_faces=len(proxy.faces),closed_collision=proxy.is_volume,
                  roof_height_range_m=[float(new.vertices[:,1].min()),float(new.vertices[:,1].max())],
                  flat_native_roof_m=float(native[ROOF][0,0,1]),
                  plan_symmetric_difference_m2=plan.symmetric_difference(footprint).area,
                  fit=dict(center_east_south_m=center.tolist(),axis_east_south=axis.tolist(),
                           peak_ridge_offset_cross_slope_along_tilt_hip_start_hip_end_hip_slope=fit.x.tolist()))
    (OUT / "hillside5-roof-grade.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__ == "__main__":
    main()
