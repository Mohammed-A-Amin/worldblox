"""Verify the measured Bancroft strip and registered opening rays in the delivered copy."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from audit_native_walls import geometry_columns, once, read_manifest, streamed_values
from native_bancroft_eave import FEATURE, PREFIX
from worldblox.experiment import mesh_heights
from worldblox.export import write_json


AREA = Path(__file__).resolve().parents[1]
EDGE_SOURCE = Path("build/wall-observability/edges.json")


def bancroft_meshes(directory, origin, scale):
    place = once(directory)
    [(_, raw)] = streamed_values(place, {"manifest"})
    rows = {item["key"]: item for item in json.loads(raw)["meshes"] if item["node"].startswith(PREFIX)}
    parts = {key: [] for key in rows}
    for (_, key, chunk), data in streamed_values(place, {"Geometry"}, keys=rows):
        parts[key].append((chunk,data))
    meshes = []
    roofs = []
    for key, row in rows.items():
        blob = base64.b64decode("".join(value for _, value in sorted(parts[key])), validate=True)
        vertices = (geometry_columns(row,blob)[0].reshape(-1,3) + row["center"])*scale + origin
        mesh = trimesh.Trimesh(vertices=vertices, faces=np.arange(len(vertices)).reshape(-1,3), process=False)
        meshes.append(mesh)
        if row["node"].endswith("roof-finish") or row["node"].endswith(("east_eave_granite","east_eave_clay_tile")):
            roofs.append(mesh)
    return trimesh.util.concatenate(meshes), trimesh.util.concatenate(roofs)


def run(before, after):
    manifest = read_manifest(after)
    receipt = json.loads((after / "Generation evidence.json").read_text())
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    scale = manifest["meters_per_stud"]
    edge = json.loads(EDGE_SOURCE.read_text())["features"][FEATURE + "-e0001"]
    start, along, out = [np.asarray(edge[key]) for key in ["start","axis","outward"]]
    refinement = receipt["campus_refinement"]
    centers, target = [], []
    for row in refinement["ground_photo_facades"]:
        if row["feature"] != FEATURE:
            continue
        for index, (left, bottom, right, top) in enumerate(row["opening_bounds_station_elevation_m"]):
            centers.append([left+.45*(right-left), bottom+.37*(top-bottom)])
            target.append(row["wall_depth_m"]-(.28 if index >= row["window_count"] else .20))
    xy = start + np.asarray(centers)[:,:1]*along + 2*out
    eyes = np.c_[xy[:,0], np.asarray(centers)[:,1], xy[:,1]]
    heading = np.tile([-out[0],0,-out[1]], (len(eyes),1))
    data = np.load(AREA / "28" / "w24024508-diagnostic.npz", allow_pickle=False)
    x,z = np.meshgrid(data["x"],data["z"])
    xy = np.c_[x.ravel(), z.ravel()]
    station, depth = (xy-start)@along, (xy-start)@out
    survey = data["older"].ravel()
    strip = (station>0)&(station<edge["length_m"])&(depth>=-3.50)&(depth<=0)&np.isfinite(survey)
    reports, roof_heights, footprints = [], [], []
    for build in (before,after):
        whole, roof = bancroft_meshes(build, origin, scale)
        hits, idx, _ = whole.ray.intersects_location(eyes,heading,multiple_hits=False)
        miss = np.abs((hits[:,[0,2]]-start)@out - np.asarray(target)[idx])
        if len(idx) != 58 or max(miss) >= .03:
            raise ValueError("The packed Bancroft campus copy obstructs a registered opening")
        roof_heights.append(mesh_heights(roof, xy[strip]))
        upward = roof.face_normals[:,1] > 1e-8
        footprints.append(shapely.union_all(shapely.polygons(roof.triangles[upward][:,:,[0,2]])))
        reports.append(dict(build=str(build), opening_hits=len(idx), maximum_opening_depth_error_m=float(max(miss))))
    before_support, after_support = [np.isfinite(values) for values in roof_heights]
    lost = before_support & ~after_support
    edge_gap = shapely.distance(shapely.points(xy[strip][lost]), footprints[-1])
    if len(edge_gap) and max(edge_gap) > 1e-5:
        raise ValueError("Bancroft east strip lost older-flight support away from a floating-point boundary")
    paired = before_support & after_support
    if int(paired.sum()+lost.sum()) != 770:
        raise ValueError("The Bancroft roof comparison no longer matches the 770 older-flight controls")
    for report, heights in zip(reports,roof_heights,strict=True):
        report.update(older_roof_strip_returns=int(paired.sum()),
                      older_roof_strip_mae_m=float(abs(heights[paired]-survey[strip][paired]).mean()))
    reports[-1]["boundary_probes_without_direct_intersection"] = int(lost.sum())
    reports[-1]["maximum_boundary_probe_distance_m"] = float(max(edge_gap, default=0.))
    aliases = {name: FEATURE for name in refinement["bancroft_east_eave"]["added_native_nodes"]}
    if "doe_north_portico" in refinement:
        doe = refinement["doe_north_portico"]
        aliases.update({name:doe["feature"] for name in doe["mesh_triangles"]})
    write_json(after / "native-landmark-node-aliases.json", aliases)
    write_json(after / "bancroft-eave-readback.json", reports)
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    run(**vars(parser.parse_args()))
