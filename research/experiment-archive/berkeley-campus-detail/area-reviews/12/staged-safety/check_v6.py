import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA))
from probe import archive_triangles, digest, geometry_columns, intersects, mesh_heights, selected_blobs, soup
from probe import ARCHIVE, FLOOR_NAME, TILES, once, read

ROOT = Path("build/berkeley-campus-detail")
PROFILE = read(AREA/"north-stairs-profile.json")
CENTER = np.asarray(PROFILE["ordered_centerline_east_south_m"])
AXIS = (CENTER[1]-CENTER[0])/np.linalg.norm(CENTER[1]-CENTER[0])
ACROSS = AXIS[::-1]*[-1,1]
ORIGIN = np.asarray(PROFILE["transform"]["assembled_to_regional_xyz_m"])
WIDTH = PROFILE["modeled_width_m"]
EDGES = np.asarray(PROFILE["station_edges_m"])
LEVELS = np.asarray(PROFILE["riser_top_elevations_navd88_m"])
STUDS = PROFILE["transform"]["native_studs_to_m"]
CORRIDOR = shapely.LineString(CENTER).buffer(WIDTH/2+.25,cap_style="square")


def data(place):
    rows = {item["key"]:item for item in read(place.with_name("conversion.json"))["meshes"]
            if item["node"].removeprefix("Collision-")[:7] in TILES
            and item["walkable"] and FLOOR_NAME.search(item["node"])}
    out = {}
    for key,value in selected_blobs(place, rows):
        row=rows[key]
        tri=(geometry_columns(row,value)[0]+row["center"])*STUDS+ORIGIN
        kept=tri[intersects(tri,CORRIDOR)]
        if len(kept):
            out[row["node"]]=kept
    return out


def heights(tri,stations,lanes):
    stations,lanes=np.broadcast_arrays(stations,lanes)
    probes = CENTER[0]+stations.ravel()[:,None]*AXIS+lanes.ravel()[:,None]*ACROSS
    sampled = mesh_heights(soup(tri),probes)
    return sampled.reshape(stations.shape)


def interior(tri):
    stations = np.concatenate([a+(b-a)*np.array([.2,.5,.8]) for a,b in zip(EDGES[:-1],EDGES[1:])])
    y=heights(tri,stations[:,None],WIDTH*np.array([-.25,0,.25])[None,:])
    err=y-np.repeat(LEVELS,3)[:,None]
    return dict(probes=y.size, hits=int(np.isfinite(y).sum()), within5cm=int((abs(err)<=.05).sum()),
                mae_m=float(np.abs(err).mean()), p90_m=float(np.quantile(np.abs(err),.9)))


def endpoints(tri):
    end_stations = np.ravel([np.linspace(-1,1,41), EDGES[-1]+np.linspace(-1,1,41)])
    probes = heights(tri,end_stations[:,None],(np.linspace(-.7,.7,9)*WIDTH)[None,:])
    sections=[]
    for section in probes.reshape(2,41,9):
        jumps=np.diff(section[:,2:7],axis=0)
        sections.append(dict(axis_heights=np.round(section[:,4],4).tolist(),
                             sample_rows=len(section), supported_center=int(np.isfinite(section[:,4]).sum()),
                             all_center_lane_jumps_under_025=bool(np.all(np.abs(jumps)<.25)),
                             largest_center_lane_jump_m=float(np.abs(jumps[np.isfinite(jumps)]).max())))
    return sections


def main():
    place=once(ROOT/"ground-photo-campus-v6-verified")
    v6=data(place)
    archived_file=ARCHIVE/"tiles/r02_c09.glb"
    assert digest(archived_file)==PROFILE["archived_tile_sha256"]
    scene=trimesh.load_scene(archived_file,process=False)
    archived={name:tri[intersects(tri,CORRIDOR)]
        for name,tri in archive_triangles(scene,np.asarray(PROFILE["transform"]["archived_tile_to_regional_xyz_m"]),TILES)}
    archive=np.concatenate(list(archived.values()))
    packed=np.concatenate(list(v6.values()))
    result=dict(source_sha256=digest(place),
                native_nodes={name:len(tri) for name,tri in v6.items()},
                archive_nodes={name:len(tri) for name,tri in archived.items() if len(tri)},
                native_interior=interior(packed), archive_interior=interior(archive),
                native_endpoints=endpoints(packed), archived_endpoints=endpoints(archive))
    (HERE/"v6-north-stairs-safety.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
