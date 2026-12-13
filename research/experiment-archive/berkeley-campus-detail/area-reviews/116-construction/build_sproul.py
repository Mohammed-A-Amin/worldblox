import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from benchmark_native import geometry_columns, once, virtual_blobs
from merge_checked_native import field, group_bytes, open_mapping, layout
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
DETAIL = HERE.parents[1]
BASE = once(DETAIL / "ground-photo-campus-v14-verified")
FEATURE = "w24025028"
TILE = "r04_c05"
ORIGIN = np.array([783.0683062573597, 57., 405.1282866519269])
START = np.array([708.6768171644047, 654.7428082548225])
AXIS = np.array([-.12926181809498044, -.9916104993306496])
OUT = np.array([-.9916104993306496, .12926181809498044])
SCALE = .28


def points(station, depth):
    return START + np.asarray(station)[..., None] * AXIS + np.asarray(depth)[..., None] * OUT


def decode(source, row):
    holder = ET.Element("Geometry")
    holder.append(ET.fromstring(group_bytes(source, "Geometry", row["key"])))
    return (geometry_columns(row, virtual_blobs(holder)[row["key"]])[0]
            + row["center"]) * SCALE + ORIGIN


def sample(triangles, xy):
    vertices = np.concatenate(triangles).reshape(-1, 3)
    return mesh_heights(trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3),
                                      process=False), xy)


def probe():
    with open_mapping(BASE) as source:
        meta = field(source, "manifest")[2]
        native = [row for row in meta["meshes"] if FEATURE in row["node"]]
        print([(row["node"], row["key"], row["walkable"]) for row in native])
        station = np.array([.5, 3, 7.55, 12, 14.6])
        depth = np.arange(-2, 11.1, .5)
        xy = points(station[None,:], depth[:,None]).reshape(-1, 2)
        ground = {}
        for row in meta["meshes"]:
            center = np.array(row["center"]) * SCALE + ORIGIN
            if (np.linalg.norm(center[[0,2]]-points(7.55, 4)) > 110 or
                    not row["walkable"] or "building" in row["node"]):
                continue
            tri = decode(source, row)
            if (np.any(tri[:,:, [0,2]].max(axis=(0,1)) < xy.min(axis=0)) or
                    np.any(tri[:,:, [0,2]].min(axis=(0,1)) > xy.max(axis=0))):
                continue
            ground[row["node"]] = tri
        print("surface", list(ground))
        heights = sample(list(ground.values()), xy).reshape(len(depth), -1)
        print(np.round(np.column_stack((depth, heights)), 3))
        for row in native:
            tri = decode(source, row)
            st = (tri[:, :, [0,2]] - START) @ AXIS
            dp = (tri[:, :, [0,2]] - START) @ OUT
            y = tri[:,:,1]
            keep = ((st.min(1) >= -.1) & (st.max(1) <= 15.21) &
                    (dp.min(1) >= -2.5))
            if np.any(keep):
                print(row["node"], np.round([[dp[keep].min(),dp[keep].max()], [y[keep].min(),y[keep].max()]],3))
        for name,(_,_,payload) in layout(source):
            rows = payload["modules"] if name=="LocalFacadePlacements" else payload
            found = [r for r in rows if r["feature"]==FEATURE]
            if found:
                print(name, len(found), sorted({row["wall"] for row in found}))
                for row in found:
                    if row["wall"] in {"w24025028-0-22","w24025028-0-21","w24025028-0-23"}:
                        print(row)

    manifest = json.loads((Path("build/campus-matched-terminal-risers")/"manifest.json").read_text())
    grid = Grid(manifest["bounds_wsen"])
    sys.path.insert(0, str(Path("research/transfer/return-roofs").resolve()))
    from returns_fit import extract
    polygon = shapely.Polygon(points([-5,20,20,-5], [-8,-8,9,9]))
    for flight in ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"):
        cloud = extract(grid, polygon, flight, classes=(0, 1, 2, 6))
        local = np.column_stack(((cloud[:,:2]-START)@AXIS, (cloud[:,:2]-START)@OUT, cloud[:,2]))
        np.save(HERE / (flight+".npy"),local)
        print(flight, len(cloud))
        for d in np.arange(-.5, 8.51, .5):
            mask = (abs(local[:,1]-d)<.25) & (local[:,0]>2) & (local[:,0]<13) & (local[:,2]<90)
            z = local[mask,2]
            if len(z):
                print(d,len(z),np.round(np.quantile(z,[0,.25,.5,.75,1]),3))


WIDTH = (1.65, 13.45)
EDGE = np.array([.205, .615, 1.025, 1.435, 1.845, 2.255, 2.665,
                 3.075, 3.485, 3.895, 4.305, 4.715, 5.125])
LEVEL = np.array([86.425, 86.300, 86.170, 86.045, 85.920, 85.790, 85.660,
                  85.540, 85.415, 85.285, 85.160, 85.030, 84.900])
YAW = .027
BOTTOM = 84.38
REAR = -.09
HOST = f"{TILE}_{FEATURE}_0_0_0_building"
NODE = f"{HOST}-west-entry-stairs"
SUPPORT = {"r04_c04_asphalt_0", "r04_c04_concrete_2", "r04_c04_ground",
           "r04_c04_pavers_7", "r04_c05_ground"}


def flight():
    profile = [(REAR, BOTTOM), (REAR, LEVEL[0])]
    for index, (edge, level) in enumerate(zip(EDGE, LEVEL)):
        profile.append((edge, level))
        profile.append((edge, LEVEL[index + 1] if index + 1 < len(LEVEL) else BOTTOM))
    stair = trimesh.creation.extrude_polygon(shapely.Polygon(profile), WIDTH[1] - WIDTH[0],
                                            engine="earcut")
    q, elevation, width = stair.vertices.T.copy()
    station = width + WIDTH[0]
    depth = np.where(q == REAR, REAR, q + YAW * (station - 7.55))
    stair.vertices[:, [0, 2]] = points(station, depth)
    stair.vertices[:, 1] = elevation
    # The local depth/up/station permutation reflects the extrusion coordinates.
    if stair.volume < 0:
        stair.invert()
    if not stair.is_volume or not np.isfinite(stair.vertices).all():
        raise ValueError("Stair is not a closed, positive-volume solid")
    stair.visual.vertex_colors = np.tile([143, 142, 137, 255], (len(stair.vertices), 1))
    return stair


def survey_check():
    reports = {}
    for flight_name in ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"):
        cloud = np.load(HERE / (flight_name + ".npy"))
        station, depth, elevation = cloud.T
        q = depth - YAW * (station - 7.55)
        index = np.searchsorted(EDGE, q)
        spacing = np.abs(q[:, None] - EDGE).min(axis=1)
        use = ((station >= WIDTH[0]) & (station <= WIDTH[1]) & (q > .30)
               & (index < len(LEVEL)) & (spacing >= .09) & (elevation < 88))
        error = elevation[use] - LEVEL[index[use]]
        reports[flight_name] = {
            "points": int(use.sum()),
            "median_signed_m": float(np.median(error)),
            "median_absolute_m": float(np.median(abs(error))),
            "p90_absolute_m": float(np.quantile(abs(error), .9)),
            "role": ("fit source" if flight_name.endswith("2021") else "cross-epoch check"),
        }
    if (reports["CA_AlamedaCo_3_2021"]["p90_absolute_m"] > .075 or
            reports["USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"]["p90_absolute_m"] > .21):
        raise ValueError(f"Stair profile fails surveyed tread-center checks: {reports}")
    return reports


def contacts(source, old, stair):
    shell = next(row for row in old["meshes"] if row["node"] == "Collision-" + HOST)
    tri = decode(source, shell)
    station = (tri[:, :, [0, 2]] - START) @ AXIS
    depth = (tri[:, :, [0, 2]] - START) @ OUT
    wall = (station.min(1) >= -.05) & (station.max(1) <= 15.16) & (abs(depth).max(1) < .05)
    if not any(wall) or tri[wall, :, 1].min() >= BOTTOM or tri[wall, :, 1].max() <= LEVEL[0]:
        raise ValueError("The native west wall cannot support the stair rear")
    surface = [decode(source, row) for row in old["meshes"] if row["node"] in SUPPORT and row["walkable"]]
    s, d = np.meshgrid(np.linspace(*WIDTH, 61), np.linspace(.01, 5.45, 281))
    xy = points(s, d).reshape(-1, 2)
    native = sample(surface, xy)
    authored = sample([stair.triangles], xy)
    inside = np.isfinite(authored)
    if not np.isfinite(native[inside]).all() or np.min(native[inside]) - BOTTOM <= .19:
        raise ValueError("The stair does not embed into continuous native grade")
    delta = authored[inside] - native[inside]
    if delta.max() > .21:
        raise ValueError(f"The stair rises too far above the native ramp: {delta.max()}")
    top = np.maximum(native, np.where(inside, authored, -np.inf)).reshape(s.shape)
    max_step_forward = float(np.nanmax(abs(np.diff(top, axis=0))))
    if max_step_forward > .21:
        raise ValueError(f"Unsafe sampled forward transition: {max_step_forward}")
    ends = np.linspace(*WIDTH, 61)
    toe = EDGE[-1] + YAW * (ends - 7.55)
    toe_grade = sample(surface, points(ends, toe + .01))
    toe_delta = np.maximum(0, LEVEL[-1] - toe_grade)
    if not np.isfinite(toe_delta).all() or toe_delta.max() > .16:
        raise ValueError("The terminal tread leaves an excessive jump to the plaza")
    return {
        "ground_nodes": sorted(SUPPORT),
        "base_collider": shell["node"],
        "rear_embed_past_wall_plane_m": -REAR,
        "minimum_lower_face_embed_under_existing_grade_m": float(np.min(native[inside]) - BOTTOM),
        "tread_minus_existing_grade_range_m": [float(delta.min()), float(delta.max())],
        "sampled_tread_area_above_existing_grade_fraction": float(np.mean(delta > .005)),
        "max_sampled_forward_transition_m": max_step_forward,
        "maximum_toe_transition_m": float(toe_delta.max()),
    }


def assert_unchanged(source, candidate, edits):
    source_start = candidate_start = 0
    for source_end, replaced_end, added in [*sorted(edits), (len(source), len(source), b"")]:
        length = source_end - source_start
        for start in range(0, length, 4 << 20):
            end = min(start + (4 << 20), length)
            if (source[source_start + start:source_start + end] !=
                    candidate[candidate_start + start:candidate_start + end]):
                raise ValueError("The candidate modified bytes outside the manifest and insert")
        written = candidate_start + length
        if candidate[written:written + len(added)] != added:
            raise ValueError("An expected replacement does not match")
        source_start = replaced_end
        candidate_start = written + len(added)
    if candidate_start != len(candidate):
        raise ValueError("Candidate has an unexpected trailing payload")


def build():
    from copy import deepcopy

    from merge_checked_native import additions, folder_body, index_layout, scoped_ids, serialized, write_with_edits
    from surveyed_crossings import checksum
    from worldblox.studio_preview import pack_node

    stair = flight()
    survey = survey_check()
    destination = HERE / "Sproul Hall - West Entry Stairs.rbxlx"
    with open_mapping(BASE) as source:
        start, end, old = field(source, "manifest")
        sidecar = json.loads(BASE.with_name("conversion.json").read_text())
        if sidecar != {"place": BASE.name, **old} or old["metersPerStud"] != SCALE:
            raise ValueError("The v14 place and its sidecar disagree")
        base_sha = checksum(BASE)
        contact = contacts(source, old, stair)
        print("Survey", survey, "Contact", contact, flush=True)
        new = deepcopy(old)
        arrays = ET.Element("Geometry")
        bounds = pack_node(np.eye(4), stair, {"vertex_colors": stair.visual.vertex_colors},
                           -ORIGIN, SCALE, arrays, ET.Element("Images"), new, NODE, TILE)
        row = new["meshes"][-1]
        if len(bounds) != 1 or any(other["key"] == row["key"] for other in old["meshes"]):
            raise ValueError("Expected one native mesh chunk with a unique key")
        minimum, maximum = np.asarray(old["bounds"])
        if np.any(bounds[0][0] < minimum) or np.any(bounds[0][1] > maximum):
            raise ValueError("The stair expands the campus bounds")
        row["walkable"] = True
        new["triangles"] += row["faces"]
        insert = folder_body(source, "Geometry")
        edits = [(start, end, serialized(new)), (insert, insert, ET.tostring(arrays[0]))]
        try:
            write_with_edits(source, destination, edits)
            with open_mapping(destination) as output:
                assert_unchanged(source, output, edits)
                readback = field(output, "manifest")[2]
                if readback != new:
                    raise ValueError("Native manifest readback differs from authored manifest")
                error = float(abs(decode(output, row) - stair.triangles).max())
                if error > .00003:
                    raise ValueError(f"Failed native mesh readback: {error}")
                if scoped_ids(index_layout(layout(source)), output, None):
                    raise ValueError("Unexpected placement delta")
                _, transfers, images, replay = additions(
                    deepcopy(old), old, readback, source, source, output,
                    {"key": "sproul-west-stairs", "nodes": "^" + NODE + "$"})
                if len(transfers) != 1 or images or len(replay) != 1:
                    raise ValueError("The merge path does not isolate one new mesh")
            receipt = {
                "status": "native_mesh_verified",
                "feature_id": FEATURE,
                "baseline": str(BASE),
                "baseline_sha256": base_sha,
                "patch": str(destination),
                "patch_sha256": checksum(destination),
                "candidate_path": str(destination),
                "candidate_sha256": checksum(destination),
                "affected_node_names": [NODE],
                "affected_geometry_keys": [row["key"]],
                "affected_recipe_keys": [],
                "merge": {"key": "sproul-west-stairs", "nodes": "^" + NODE + "$"},
                "faces": row["faces"],
                "walkable": row["walkable"],
                "geometry_observations": {
                    "wall_edge": FEATURE + "-e0022",
                    "wall_origin_east_south_m": START.tolist(),
                    "station_interval_m": list(WIDTH),
                    "nominal_tread_run_m": .410,
                    "riser_range_m": [float(min(-np.diff(LEVEL))), float(max(-np.diff(LEVEL)))],
                    "tread_elevations_m": LEVEL.tolist(),
                    "edge_depths_at_station_7_55_m": EDGE.tolist(),
                    "edge_depth_slope_per_station": YAW,
                    "survey": survey,
                },
                "physical_contact": contact,
                "sources": {
                    "primary_photo": {"local": "../33/sproul-odac.jpg",
                                      "page": "https://odac.berkeley.edu/wayfinding/campus-buildings/sproul-hall"},
                    "check_photo": {"local": "../33/sproul-campus-map.jpg",
                                    "page": "https://www.berkeley.edu/map/sproul-hall/"},
                    "wall_registration": "../33/review.json",
                    "archive": ".cache/worldblox/survey/raw/{CA_AlamedaCo_3_2021,USGS_LPC_CA_NoCAL_Wildfires_B5b_2018}",
                    "archived_profiles": [name + ".npy" for name in survey],
                },
                "verification": {
                    "native_readback_max_vertex_error_m": error,
                    "unmodified_xml_bytes_checked": True,
                    "merge_checked_native_additions_validated_without_writing_merge": replay,
                    "roblox_studio_run": False,
                },
                "held": [
                    "The 2021 survey places the upper landing near 86.56 m at negative depth, behind the current collision wall. The portico, pilasters, pediment and three doors require a coordinated shell recess and independently registered architectural controls.",
                    "Only the exposed core of the upper flight is reconstructed. The native ramp covers parts of the lowest north treads. Plaza terraces and stair wings remain as in v14.",
                    "The new mesh adds stair collision over the existing ground using the native walkable mesh path. Studio collision baking and avatar traversal were not run.",
                ],
            }
            (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    print(destination, row["faces"], error, flush=True)


if __name__ == "__main__":
    (probe if "--probe" in sys.argv else build)()
