"""Build physical bay relief from a registered elevation on a frozen campus shell."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.export import linear_colors, write_json
from worldblox.terrain import TerrainFaces
from worldblox.verify import verify

transfer = Path(__file__).resolve().parents[1]
sys.path.extend(str(transfer / folder) for folder in ("facade-depth", "world-feature-inventory"))
from canopies import build_canopies, build_stair_flights
from trial import frame
from package_hedges import RoofAssembly, append_mesh, digest


def make_bays(shell, records):
    bodies, probes = [], []
    for bay in records:
        left, right = bay["station_m"]
        bottom, top = bay["elevation_m"]
        x, z = (left + right) / 2, (top + bottom) / 2
        width, height = right - left, top - bottom
        corners = [(s, e) for s in (left-.1, right+.1) for e in (bottom-.1, top+.1)] + [(x, z)]
        offsets = np.array(corners) - [x, z]
        coordinates = np.column_stack([offsets, np.ones(len(offsets))])
        depths = mesh_heights(shell, np.array(corners))
        if not np.isfinite(depths).all():
            raise ValueError(f"Shell missing behind bay at {x:.2f} m")
        along, up, depth = np.linalg.lstsq(coordinates, depths, rcond=None)[0]
        if np.max(abs(coordinates @ [along, up, depth] - depths)) > .01:
            raise ValueError(f"Shell is uneven behind bay at {x:.2f} m")

        def solid(dx, dz, w, h, back, front, rgb):
            box = trimesh.creation.box(extents=[w, front-back, h])
            box.apply_transform([[1,0,0,x+dx],[along,1,up,depth+along*dx+up*dz+(back+front)/2],
                                 [0,0,1,z+dz],[0,0,0,1]])
            box.visual.vertex_colors = linear_colors([[*rgb,255]])[0]
            bodies.append(box)

        solid(0, 0, width, height, -.015, .025, (47,54,65))
        rim = .085
        for sign in (-1,1):
            solid(sign*(width+rim)/2, 0, rim, height, -.015, .135, (161,153,135))
            solid(0, sign*(height+rim)/2, width+2*rim, rim, -.015, .135, (161,153,135))
        if bay["row"] in ("lower","door"):
            solid(0, 0, .065, height, .024, .078, (69,67,63))
            for elevation in bay["rail_elevations_m"]:
                solid(0, elevation-z, width, .055, .024, .063, (78,76,73))
        probe_z = next(z+offset for offset in (0,.11,.22,.33) if
                       all(abs(z+offset-h)>.04 for h in bay["rail_elevations_m"]))
        probes.extend([(x+.22*width,probe_z), (right+rim/2,probe_z)])
    return trimesh.util.concatenate(bodies), np.array(probes)


def package(base, out, measurements, strip, canopy_reference=None, stair_profiles=None):
    def load(name):
        return json.loads((base / (name + ".json")).read_bytes())
    m, q, sources = (load(name) for name in ("manifest", "quality", "sources"))
    survey = json.loads(measurements.read_bytes())
    scene = trimesh.load_scene(base / "campus.glb", process=False)
    node, = [n for n in scene.graph.nodes_geometry if "_"+survey["feature"]+"_" in n and n.endswith("_building")]
    transform, key = scene.graph[node]
    origin = np.array(m["assembled_origin_east_up_south_m"])
    world = frame(np.load(strip))
    local = world @ trimesh.transformations.translation_matrix(origin) @ transform
    shell = scene.geometry[key].copy()
    shell.apply_transform(local)
    bays, probes = make_bays(shell, survey["openings"])

    canopy_reports = []
    if canopy_reference:
        additions, canopy_reports = build_canopies(shell,np.load(strip),np.load(canopy_reference),survey)
        bays = trimesh.util.concatenate([bays,*additions])
    stair_reports = []
    if stair_profiles:
        center = survey["canopy_center_station_m"]
        wall, = mesh_heights(shell,np.array([[center,survey["canopy_prediction_m"]]]))
        profiles = json.loads(stair_profiles.read_bytes())
        strip_data=np.load(strip)
        landing_xy = np.array([strip_data["a"]+s*strip_data["d"]+n*strip_data["v"]
                               for s in (center-7,center,center+7) for n in (3,7,10)])
        ground_values=[]
        for row in m["tiles"]:
            bounds=np.array(row["bounds_east_south_m"])
            inside=np.all((landing_xy>=bounds[:2])&(landing_xy<=bounds[2:]),axis=1)
            if inside.any():
                terrain=TerrainFaces(bounds,np.load(base/"terrain"/(row["id"]+".npy")))
                ground_values.extend(terrain.height(landing_xy[inside]))
        foundation=min(ground_values)-.1
        steps,stair_reports = build_stair_flights(profiles.values(),center,wall,foundation)
        bays = trimesh.util.concatenate([bays,*steps])
        if canopy_reports:
            records=[]
            for entry,canopy in zip(survey["entries"],canopy_reports,strict=True):
                sill=entry["threshold_m"]
                head=canopy["top_m"]-.20
                records.extend([dict(row="door",station_m=entry["station_m"],elevation_m=[sill,head],
                                     rail_elevations_m=[sill+(head-sill)*.62]),
                                dict(row="transom",station_m=entry["station_m"],elevation_m=[canopy["top_m"],entry["head_m"]],
                                     rail_elevations_m=[])])
            entries,door_probes=make_bays(shell,records)
            bays=trimesh.util.concatenate([bays,entries])
            probes=np.concatenate([probes,door_probes])
    intended = mesh_heights(bays, probes)
    bays.apply_transform(np.linalg.inv(local))
    tile, = [t for t in m["tiles"] if node.startswith(t["id"]+"_")]
    shutil.copytree(base, out, ignore=shutil.ignore_patterns("*.jpg","*.png","*.log","cameras.json"))
    name = tile["id"]+"_registered_bays"
    for path in (out/tile["glb"],out/"campus.glb"):
        raw = RoofAssembly(path.read_bytes())
        append_mesh(raw, name, bays, node)
        raw.write(path)
        loaded = trimesh.load_scene(path, process=False)
        mesh = loaded.geometry[loaded.graph[name][1]].copy()
        mesh.apply_transform(local)
        if stair_reports:
            # Rotate facade coordinates (station, outward, up) to a Y-up stair frame.
            steps = mesh.copy()
            steps.apply_transform([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]])
            probes_top = np.array([[np.mean(r["station"]),-np.mean(r["normal"])] for r in stair_reports])
            np.testing.assert_allclose(mesh_heights(steps,probes_top),[r["top_m"] for r in stair_reports],atol=.0001)
        for canopy in canopy_reports:
            center = np.mean(canopy["station"])
            probe = [[center,canopy["top_m"]-.10]]
            np.testing.assert_allclose(mesh_heights(mesh,np.array(probe)),canopy["normal"][1],atol=.0001)
        np.testing.assert_allclose(mesh_heights(mesh, probes), intended, atol=.0001)
    relief = (intended - mesh_heights(shell, probes)).reshape(-1,2)
    np.testing.assert_allclose(relief, np.tile([.025,.135],(len(relief),1)),atol=.001)
    triangles = len(bays.faces)
    tile.update(sha256=digest(out/tile["glb"]), triangles=tile["triangles"]+triangles, meshes=tile["meshes"]+1)
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    q["triangles"] += triangles
    q["mesh_count"] += 1
    q["largest_mesh_triangles"] = max(q["largest_mesh_triangles"],triangles)
    sources["registered_bays"] = dict(measurements=survey, author="Daniel L. Lu (dllu)",
        photo="https://commons.wikimedia.org/wiki/File:Exterior_of_the_Valley_Life_Sciences_Building_dllu.jpg",
        license="https://creativecommons.org/licenses/by-sa/4.0/", changes="Photo-derived bay outlines converted to geometric relief.",
        priors="Frame profile, depth, width and colors are approximate.", triangles=triangles)
    if canopy_reports:
        sources["entrance_canopies"] = dict(feature=survey["feature"], faces=canopy_reports,
            priors="Fascia thickness 0.20 m and color estimated; flat top uses median elevation.")
    if stair_reports:
        sources["entrance_stairs"] = dict(feature=survey["feature"],treads=stair_reports,
            surveys=list(profiles),scope="North landing and contiguous observed flight profiles")
    def point(station, normal, elevation):
        return trimesh.transform_points([[station,normal,elevation]],np.linalg.inv(world))[0]-origin
    cameras = []
    for st, distance, look in [(53,35,53),(72,14,67)]:
        eye = point(st,distance,0)
        xy = eye[[0,2]]+origin[[0,2]]
        ground, = [t for t in m["tiles"] if all(np.array(t["bounds_east_south_m"][:2]) <= xy)
                   and all(xy <= np.array(t["bounds_east_south_m"][2:]))]
        surface = TerrainFaces(ground["bounds_east_south_m"],np.load(base/"terrain"/(ground["id"]+".npy")))
        eye[1] = surface.height(xy[None,:])[0]+1.65-origin[1]
        cameras.append(dict(eye=eye.tolist(), target=point(look,2,84).tolist()))
    for file, obj in [("manifest",m),("quality",q),("sources",sources),("cameras",cameras)]:
        write_json(out/(file+".json"),obj)
    verify(out)
    print(len(relief),"bays;",triangles,"triangles; tile and assembly readback passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base","out","measurements","strip"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--canopy-reference",type=Path)
    parser.add_argument("--stair-profiles",type=Path)
    args = parser.parse_args()
    package(args.base,args.out,args.measurements,args.strip,args.canopy_reference,args.stair_profiles)
