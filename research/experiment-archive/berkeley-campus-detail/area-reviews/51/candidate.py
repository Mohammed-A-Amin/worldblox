"""Build and grade the Zellerbach plaza wall replacement against the pinned native payload.

Run from repository root with PYTHONPATH=research/berkeley/accuracy-pilot:.
The GLB is assembly-local metres. The native deltas index the frozen host's triangles.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import trimesh

from benchmark_native import geometry_columns
from host import OUT, WAY, packed_host, decode
from survey_screen import A, L, N, U
from worldblox.grid import METERS_PER_STUD
from worldblox.studio_preview import pack_corners

HOST_HASH = "0dbefd425e4055729cfe146a7baf211e34f7d677cd9a676c5aa179a4376dd955"
WALL = "r04_c03_w24025430_0_0_0_building-wall-finish"
GRADE, LANDING, EAVE = 79.78, 80.22, 90.79
SOFFIT, SILL, HEAD = 83.25, 84.20, 89.14
BALCONY = (18.68, 33.57, 2.08, 83.53)
COLORS = {
    "concrete": [157, 151, 137, 255],
    "entry_pier": [157, 151, 137, 255],
    "entry_landing": [135, 131, 123, 255],
    "collision_proxy": [255, 255, 255, 255],
    "shadow_concrete": [123, 117, 105, 255],
    "entry_glass": [49, 55, 54, 255],
    "upper_glass": [66, 85, 97, 255],
    "metal": [41, 46, 46, 255],
    "rail": [38, 52, 63, 255],
}


def local_xyz(xyz):
    delta = xyz[..., [0, 2]] - A
    return np.stack((delta @ U, xyz[..., 1], delta @ N), axis=-1)


def solid(lo, hi, color):
    lo, hi = np.asarray(lo), np.asarray(hi)
    assert np.all(hi > lo)
    mesh = trimesh.creation.box(extents=hi-lo)
    s, y, d = (mesh.vertices + (lo+hi)/2).T
    plan = A + s[:, None]*U + d[:, None]*N
    mesh.vertices = np.column_stack((plan[:, 0], y, plan[:, 1]))
    # The external local coordinates reverse handedness relative to the assembly.
    if mesh.volume < 0:
        mesh.invert()
    mesh.visual.vertex_colors = np.tile(COLORS[color], (len(mesh.vertices), 1))
    assert mesh.is_volume
    return mesh


def facade():
    parts = defaultdict(list)
    def add(color, s0, s1, y0, y1, d0, d1):
        parts[color].append(solid((s0,y0,d0),(s1,y1,d1),color))

    # The long head band closes against the original low roof at the original wall plane.
    add("concrete", 0, L, HEAD, EAVE, -1.55, .07)
    add("concrete", 0, L, SOFFIT, SILL, -1.55, .07)
    # The foundation skirt meets the exact end planes below the plaza.
    add("shadow_concrete", 0, L, 74.947, LANDING, -1.63, -1.48)
    # Opaque glazing/backing closes the exterior at the inset entry line.
    add("shadow_concrete", 0, L, LANDING, SOFFIT+.03, -1.64, -1.50)
    for s0,s1 in [(0,.64),(L-.62,L)]:
        add("concrete",s0,s1,LANDING,EAVE,-1.55,.07)
    bays = np.linspace(0,L,13)
    for i, (s0, s1) in enumerate(zip(bays, bays[1:])):
        if i:
            radius = .28 if i % 2 == 0 else .095
            add("concrete", s0-radius, s0+radius, SOFFIT+.01, HEAD+.015, -.42, .095)
            if i % 2 == 0:
                add("entry_pier", s0-radius-.025, s0+radius+.025, LANDING, SOFFIT+.015, -.50, .105)
        a = s0 + (.62 if i == 0 else (.28 if i % 2 == 0 else .095))
        b = s1 - (.62 if i == 11 else (.28 if i % 2 else .095))
        add("upper_glass", a, b, SILL, HEAD, -.48, -.34)
        for x0,x1 in [(a,a+.055),(b-.055,b)]:
            add("metal",x0,x1,SILL,HEAD,-.34,-.29)
        for y0,y1 in [(SILL,SILL+.06),(85.43,85.57),(HEAD-.055,HEAD)]:
            add("metal",a+.055,b-.055,y0,y1,-.34,-.29)
    # The photo shows a broad bank of doors and sidelights behind the columns.
    # Panel spacing is an approximation and the glass is represented as opaque.
    for s0,s1 in [(12.1,18.1),(18.6,25.65),(26.04,33.05),(33.55,39.2)]:
        add("entry_glass",s0,s1,LANDING+.02,SOFFIT-.12,-1.50,-1.39)
        for station in np.linspace(s0+.06,s1-.06,7):
            add("metal",station-.032,station+.032,LANDING+.02,SOFFIT-.12,-1.39,-1.34)
        add("metal",s0,s1,82.64,82.74,-1.39,-1.34)

    s0,s1,front,top = BALCONY
    add("concrete", s0, s1, top-.33, top, -1.52, front)
    add("concrete", s0, s1, top, top+.26, front-.24, front)
    add("rail",s0+.085,s1-.085,84.40,84.51,front-.085,front-.025)
    add("rail",s0+.085,s1-.085,83.94,83.985,front-.070,front-.030)
    for station in np.linspace(s0+.1,s1-.1,11):
        add("rail",station-.025,station+.025,top+.25,84.41,front-.07,front-.03)
    for s in (s0+.24,s1-.24):
        add("concrete",s-.24,s+.24,top-.002,84.47,-.45,front-.002)

    # Keep the unsurveyed ramps outside this candidate. The central short apron
    # closes the modeled threshold and uses estimated risers aligned to plaza grade.
    add("entry_landing",11.65,39.56,GRADE-.10,LANDING,-1.57,.13)
    add("entry_landing",11.65,39.56,GRADE-.09,GRADE+.147,.43,.73)
    add("entry_landing",11.65,39.56,GRADE-.09,GRADE+.294,.13,.43)
    return {role:trimesh.util.concatenate(meshes) for role,meshes in parts.items()}


def write_native(parts, origin):
    receipts = {}
    display = trimesh.Scene()
    for role, mesh in parts.items():
        triangles = mesh.triangles
        studs = (triangles-origin)/METERS_PER_STUD
        center = (studs.max(axis=(0,1))+studs.min(axis=(0,1)))/2
        attributes = [(studs-center,"<f4"),
                      (np.repeat(mesh.face_normals[:,None],3,axis=1),"<f4"),
                      (np.zeros((*studs.shape[:2],2)),"<f4"),
                      (mesh.visual.vertex_colors[mesh.faces],"u1")]
        packed, counts = pack_corners(attributes)
        name = f"r04_c03_{WAY}_east_{role}"
        info = {"node":name,"center":center.tolist(),"counts":counts,"faces":len(triangles),
                "doubleSided":False,"maps":{},
                "walkable":role in {"collision_proxy","entry_pier","entry_landing"}}
        if role == "collision_proxy":
            info["collisionProxy"] = True
        target = OUT/f"{role}.bin"
        target.write_bytes(packed)
        native, _, _, colors = geometry_columns(info,target.read_bytes())
        decoded = (native.astype(float)+center)*METERS_PER_STUD+origin
        assert np.all(colors == COLORS[role])
        error = float(np.max(abs(decoded-triangles)))
        assert error < 3e-6
        receipts[role] = {**info,"path":target.name,"sha256":hashlib.sha256(packed).hexdigest(),
                          "max_xyz_delta_m":error}
        if role == "collision_proxy":
            continue
        mesh = mesh.copy()
        mesh.apply_translation(-origin)
        display.add_geometry(mesh,node_name=name,geom_name=name)
    target = OUT/"zellerbach-east.glb"
    display.export(target)
    reopened = trimesh.load_scene(target,process=False)
    assert set(reopened.graph.nodes_geometry) == set(display.graph.nodes_geometry)
    for name in reopened.graph.nodes_geometry:
        tf,key = reopened.graph[name]
        _, original = display.graph[name]
        actual = trimesh.transform_points(reopened.geometry[key].vertices,tf)
        np.testing.assert_allclose(actual,display.geometry[original].vertices,atol=2e-5,rtol=0)
    return receipts


def collision_recess(xyz, origin):
    host = trimesh.Trimesh(xyz.reshape(-1,3), np.arange(xyz.size//3).reshape(-1,3))
    assert host.is_volume
    cutter = solid((.64,LANDING, -1.31),(L-.62,SOFFIT,.65),"collision_proxy")
    path = OUT/"collision-boolean.json"
    def payload(mesh):
        return [(mesh.vertices-origin).tolist(),mesh.faces.tolist()]
    path.write_text(json.dumps({"shell":payload(host),"cutter":payload(cutter)}))
    blender = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    subprocess.run([str(blender),"-b","--factory-startup","--disable-autoexec",
                    "--python-exit-code","1","--python",str(OUT/"cut_collision.py"),"--",str(path)],
                   check=True,stdout=subprocess.PIPE,text=True)
    vertices, faces = json.loads(path.read_bytes())["result"]
    result = trimesh.Trimesh(np.asarray(vertices)+origin,faces)
    assert result.is_volume and result.euler_number == host.euler_number
    result.visual.vertex_colors = np.tile(COLORS["collision_proxy"],(len(result.vertices),1))
    volume_removed = host.volume-result.volume
    assert 150 < volume_removed < 195
    return result,float(volume_removed)


def frontal_depth(triangles, station, elevation):
    """Intersect an inward orthogonal ray, returning outward-most hit depth."""
    p = np.asarray([station,elevation])
    v = triangles[:,:,:2]
    a,b = (v[:,1]-v[:,0]),(v[:,2]-v[:,0])
    offset = p-v[:,0]
    area = a[:,0]*b[:,1]-a[:,1]*b[:,0]
    possible = abs(area)>1e-9
    u = np.divide(offset[:,0]*b[:,1]-offset[:,1]*b[:,0],area,
                  out=np.full(len(area),np.nan),where=possible)
    w = np.divide(a[:,0]*offset[:,1]-a[:,1]*offset[:,0],area,
                  out=np.full(len(area),np.nan),where=possible)
    selected = possible&(u>=-1e-8)&(w>=-1e-8)&(u+w<=1+1e-8)
    d = triangles[:,:,2]
    depth = d[:,0]+u*(d[:,1]-d[:,0])+w*(d[:,2]-d[:,0])
    return float(depth[selected].max()) if selected.any() else None


def packed_readback(native,origin):
    decoded = {}
    for role, info in native.items():
        xyz = geometry_columns(info,(OUT/info["path"]).read_bytes())[0].astype(float)
        absolute = (xyz+info["center"])*METERS_PER_STUD+origin
        # Each authored box keeps separate indices until packing. Adjacent boxes
        # can share contact vertices after position deduplication.
        solids = [absolute] if role == "collision_proxy" else absolute.reshape(-1,12,3,3)
        for triangles in solids:
            weld = trimesh.Trimesh(triangles.reshape(-1,3),
                                  np.arange(triangles.size//3).reshape(-1,3))
            assert weld.is_volume, role
        decoded[role] = local_xyz(absolute)
    return decoded


def apron_grade(infos, raw, origin, physics):
    pavement_names = {"r04_c04_concrete_2","r04_c04_pavers_7","r04_c04_ground"}
    pavement = np.concatenate([local_xyz(decode(info,raw,origin)) for info in infos
                               if info["node"] in pavement_names])
    bases, risers = [], []
    for station in (13,20,27,34,38):
        plaza = frontal_depth(pavement[:,:,[0,2,1]],station,.74)
        assert plaza is not None
        treads = [frontal_depth(physics[:,:,[0,2,1]],station,depth)
                  for depth in (.60,.31,.0)]
        # Probe only the apron component to avoid hitting the underside of the
        # occupied mass above the covered entrance.
        if any(tread is None for tread in treads):
            raise ValueError(f"Missing apron coverage at station {station}")
        steps = np.diff([plaza,*treads])
        assert 0.075 < steps.min() and steps.max() < .155
        bases.append(plaza)
        risers.append(steps.tolist())
    return {"plaza_probe_depth_m":.74,"station_m":[13,20,27,34,38],
            "packed_plaza_heights_m":bases,"tread_probe_depths_m":[.60,.31,.0],
            "risers_m":risers,"max_riser_m":float(np.max(risers))}


def heldout():
    q = np.load(OUT/"survey-2018.npz")["points"]
    s,y,d = local_xyz(q[:,[0,2,1]]).T
    selections = {
        "plaza_grade": ((s>5)&(s<37)&(d>3)&(d<7)&(y>78)&(y<81),GRADE),
        "balcony_top": ((s>19)&(s<33)&(d>.45)&(d<2.4)&(y>83.0)&(y<84.15),BALCONY[3]),
        "rail_top_unfiltered": ((s>18)&(s<34)&(d>1.65)&(d<2.36)&(y>84.3)&(y<85.2),84.50),
        "low_roof": ((s>4)&(s<40)&(d>-.5)&(d<.6)&(y>90)&(y<91.5),EAVE),
    }
    return {key:{"count":int(mask.sum()),"median_holdout_m":float(np.median(y[mask])),
                 "candidate_m":level,"p90_absolute_difference_m":float(np.quantile(abs(y[mask]-level),.9))}
            for key,(mask,level) in selections.items()}


def main():
    digest, origin, infos, raw, modules = packed_host()
    assert digest == HOST_HASH
    info, = [row for row in infos if row["node"] == WALL]
    xyz = decode(info,raw,origin)
    s,y,d = local_xyz(xyz).transpose(2,0,1)
    remove = ((s.min(1)>-.008)&(s.max(1)<L+.008)&(abs(d).max(1)<.008)&
              (y.min(1)>74.94)&(y.max(1)<EAVE+.005))
    assert int(remove.sum()) == 100
    drops = [row["id"] for row in modules if row["feature"]==WAY and row["wall"]==f"{WAY}-0-0"]
    assert len(drops)==35
    source_collision, = [row for row in infos if row["node"] == "Collision-"+WALL.removesuffix("-wall-finish")]
    old_collision = decode(source_collision,raw,origin)
    parts = facade()
    parts["collision_proxy"], volume_removed = collision_recess(old_collision,origin)
    # Independent triangles in each material must remain closed after float32 readback.
    assert all(mesh.is_watertight and mesh.is_winding_consistent for mesh in parts.values())
    native = write_native(parts,origin)
    actual = packed_readback(native,origin)
    before = local_xyz(old_collision)
    visible = np.concatenate([local_xyz(xyz[~remove])] +
                             [tris for key,tris in actual.items() if key!="collision_proxy"])
    physics = np.concatenate([actual[key] for key in ("collision_proxy","entry_pier","entry_landing")])
    bays = np.arange(.5,12)*(L/12)
    glass_hits = [frontal_depth(visible,s,87.1) for s in bays]
    entry_stations = [14.45,16.8,20.25,24.35,28.4,31.65,36.1,38.5]
    entry_hits = [frontal_depth(visible,s,81.31) for s in entry_stations]
    old_hits = [frontal_depth(before,s,81.31) for s in entry_stations]
    new_hits = [frontal_depth(physics,s,81.31) for s in entry_stations]
    assert max(abs(np.array(glass_hits)+.34))<.005
    assert np.all(np.array(entry_hits)<-1.3) and max(abs(np.array(old_hits)))<.008
    assert max(abs(np.array(new_hits)+1.31))<.005
    for depth in (1.8,):
        assert frontal_depth(visible,25,83.4)>depth
    approach_grade = apron_grade(infos,raw,origin,actual["entry_landing"])
    packed_grade = heldout()
    assert packed_grade["balcony_top"]["count"] > 50
    assert packed_grade["balcony_top"]["p90_absolute_difference_m"] < .16
    assert packed_grade["low_roof"]["p90_absolute_difference_m"] < .16
    source = json.loads((OUT/"evidence.json").read_bytes())
    report = {
        "status":"offline native replacement candidate; ramp and runtime integration unverified",
        "feature": WAY,"tile":"r04_c03","source":source,"meters_per_stud":METERS_PER_STUD,
        "absolute_origin_east_up_south_m":origin.tolist(),"packed_host_sha256":digest,
        "native":native,"wall_node":WALL,"host_wall_mesh_key":info["key"],
        "host_wall_triangle_count_before":len(xyz),
        "suppress_zero_based_native_face_ids":np.flatnonzero(remove).tolist(),
        "preserved_wall_finish_triangles":int((~remove).sum()),
        "suppress_facade_module_ids":drops,
        "holdout_2018_lidar_raw_navd88":packed_grade,
        "packed_plaza_apron_grade":approach_grade,
        "collision_replaces":{"key":source_collision["key"],"node":source_collision["node"],
                              "removed_cubic_m":volume_removed},
        "packed_frontal_probes":{"upper_bay_glass_depths_m":glass_hits,
                                "entry_stations_m":entry_stations,"visual_entry_depths_m":entry_hits,
                                "original_collision_depths_m":old_hits,"proposed_collision_depths_m":new_hits},
        "extent_m":{"start_east_south":A.tolist(),"axis_south_to_north_east_south":U.tolist(),
                    "outward_east_south":N.tolist(),"length":L,"roof":EAVE,
                    "balcony_station_range":list(BALCONY[:2]),"balcony_depth":BALCONY[2]},
        "limits":["Central collision cut and replacement pier/landing proxies are tested offline. No runtime walking or ramp clearance pass.",
                  "The measured plan is an archival balcony level. Door depth, exact tread locations, glazing tint and mullion sizes are estimates.",
                  "Native node metadata and index list are inputs for a delta. This script leaves the host untouched."],
    }
    (OUT/"review.json").write_text(json.dumps(report,indent=2)+"\n")
    print(f"{len(parts)} materials, {sum(x['faces'] for x in native.values())} triangles, {remove.sum()} east wall triangles and {len(drops)} legacy modules selected")
    print(json.dumps(packed_grade,indent=2))

if __name__ == "__main__":
    main()
