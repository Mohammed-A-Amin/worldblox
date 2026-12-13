"""Run from the repo root with PYTHONPATH=.:research/berkeley/accuracy-pilot."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from shapely import box
from shapely.strtree import STRtree
import trimesh

from audit_native_walls import streamed_values
from benchmark_native import once
from facade_detail import cut_openings
from native_evans_photo_replay import clip_box
from worldblox.architectural_facade import WallFrame
from worldblox.studio_preview import pack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '44'))
from replay import decode, grade, outward_depth, placed_triangles, triangles_mesh

CAMPUS = HERE.parents[1]
SURVEY = CAMPUS.parent / 'wall-observability'
HOST = CAMPUS / 'ground-photo-campus'
OWNER = 'w24024499.0'
EDGE = 'w24024499-e0003'
NODE = 'r01_c06_w24024499.0_0_0_0_building'
STUD = .28
HOST_SHA = "0dbefd425e4055729cfe146a7baf211e34f7d677cd9a676c5aa179a4376dd955"


def read(path):
    return json.loads(path.read_text())


def fit(primary):
    station, depth, height = primary[:, :3].T
    band = (station > 3) & (station < 26.7) & (depth > .70) & (depth < 1.11)
    fascia = band & (height > 107.28) & (height < 108.63)
    slope, front = np.polyfit(station[fascia], depth[fascia], 1)
    piers = []
    for guess in np.arange(4.95, 26.4, 3.04):
        visible = (abs(station - guess) < .85) & band & (height > 104.35) & (height < 106.85)
        assert visible.sum() >= 15
        # The ends of each supported interval are more informative than its density peak.
        low, high = np.quantile(station[visible], [.05, .95])
        piers.append(float((low + high) / 2))
    pitch = np.diff(piers)
    assert len(piers) == 8 and np.max(abs(pitch - 3.08)) < .21
    return piers, float(front), float(slope), int(fascia.sum())


def volume(frame, station, height, depth, color, slope=0.):
    bounds = np.array([station, height, depth], dtype=float)
    mesh = trimesh.creation.box(extents=np.diff(bounds, axis=1).ravel())
    mesh.apply_translation(bounds.mean(axis=1))
    xy = mesh.vertices[:, :2].copy()
    mesh.vertices = frame.position(xy, mesh.vertices[:, 2] + slope * xy[:, 0])
    # The along/up/outward basis is left-handed.
    mesh.invert()
    mesh.visual.vertex_colors = color
    assert mesh.is_volume
    return mesh


def assemble(frame, piers, front, slope, grade_level, beam_bottom, beam_top):
    concrete = [162, 153, 139, 255]
    backing = [132, 125, 112, 255]
    steel = [164, 162, 153, 255]
    deep_glass = [45, 57, 64, 255]
    wood = [124, 85, 61, 255]
    parts = {}
    half = .53
    s0, s1 = piers[0] - half, piers[-1] + half
    floor = grade_level
    rear = -2.23
    left, right = piers[-3] + half, piers[-2] - half
    door = (left + right) / 2

    def add(name, x, y, d, color, angle=0.):
        parts[name] = volume(frame, x, y, d, color, angle)

    for i, center in enumerate(piers):
        add(f'pier_{i + 1}', (center-half, center+half), (floor-.06, beam_bottom),
            (front-.67, front), concrete, slope)
    # A pier at each cut end hides a tied return from the old plane to the recessed back wall.
    add('west_return', (s0, s0+.14), (floor, beam_bottom), (rear-.07, front-.27), backing)
    add('east_return', (s1-.14, s1), (floor, beam_bottom), (rear-.07, front-.27), backing)
    add('beam', (s0, s1), (beam_bottom, beam_top), (rear-.07, front), concrete, slope)
    # Narrow flooring bridges the interior to the existing forecourt surface.
    add('gallery_floor', (s0, s1), (floor-.16, floor), (rear-.07, front), concrete, slope)
    add('recess_backing', (s0, s1), (floor, beam_bottom), (rear-.12, rear-.07), backing)

    # The photographed door has two glazed leaves, sidelights and a transom.
    width = right-left
    unit = width / 2
    door_h = floor + 2.22
    transom = door_h + .58
    depth = (rear-.055, rear-.005)
    for i, sign in enumerate((-1, 1)):
        a, b = sorted([door, door + sign*.72*unit])
        stile = .095
        for j, x in enumerate([a, b-stile]):
            add(f'leaf_{i}_stile_{j}', (x,x+stile), (floor,door_h), depth, wood)
        for j, (lo,hi) in enumerate([(floor,floor+.13),(floor+.99,floor+1.14),(door_h-.11,door_h)]):
            add(f'leaf_{i}_rail_{j}', (a+stile,b-stile), (lo,hi), depth, wood)
        for j, (lo,hi) in enumerate([(floor+.13,floor+.99),(floor+1.14,door_h-.11)]):
            add(f'leaf_{i}_pane_{j}', (a+stile,b-stile), (lo,hi), (rear-.045,rear-.018), deep_glass)
        outer = a if sign < 0 else b
        side = sorted([outer, door+sign*unit])
        add(f'sidelight_{i}', side, (floor+.03,door_h), (rear-.045,rear-.018), deep_glass)
        add(f'sidelight_rail_{i}', side, (floor+1.04,floor+1.09), (rear-.018,rear+.009), steel)
        grip = door + sign*.06
        add(f'door_pull_{i}', (grip-.023,grip+.023), (floor+.83,floor+1.43),
            (rear-.005,rear+.035), steel)
    add('transom', (left,right), (door_h,transom), (rear-.045,rear-.018), deep_glass)
    for i, y in enumerate((door_h, transom)):
        add(f'entry_rail_{i}', (left,right), (y-.022,y+.022), (rear-.018,rear+.008), steel)
    for i, x in enumerate((left, door-.72*unit, door+.72*unit, right)):
        add(f'entry_jamb_{i}', (x-.022,x+.022), (floor,transom-.022), (rear-.018,rear+.008), steel)
    for i in (2,3):
        x = piers[i] + .61
        add(f'recess_glazing_{i}', (x,x+.42), (floor+.19,beam_bottom-.44),
            (rear-.06,rear-.025), deep_glass)
        for j, y in enumerate((floor+1.15, floor+2.67)):
            add(f'recess_mullion_{i}_{j}', (x,x+.42), (y-.018,y+.018),
                (rear-.025,rear+.006), steel)
    return parts, (s0,s1), (left,right), rear


def cut_wall(mesh, frame, bounds):
    opening = box(*bounds)
    return cut_openings(mesh, np.eye(4), [(frame, [opening], STRtree([opening]))])


def metrics(errors):
    return dict(points=len(errors), mae_m=float(np.mean(abs(errors))),
                p90_m=float(np.quantile(abs(errors), .9)))


def main():
    entry = read(SURVEY / 'edges.json')['features'][EDGE]
    start = np.array(entry['start'])
    frame = WallFrame.from_edge(start, start + np.array(entry['axis'])*entry['length_m'])
    origin = np.array(read(HOST / 'Rebuilt/geometry/manifest.json')['assembled_origin_east_up_south_m'])
    place = once(HOST)
    with place.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest() != HOST_SHA:
            raise ValueError(f'Unexpected packed campus host: {place}')
    primary = np.load(SURVEY / 'primary_lidar.npz')[EDGE]
    supported_piers, front, slope, fascia_n = fit(primary)
    # The packed forecourt has a gap around the westernmost bay. Bound the
    # replacement at the next measured pier so it meets the existing approach.
    piers = supported_piers[1:]
    photo_x = np.array([267,553,738,858,948,1015])
    station = np.array(supported_piers[5::-1])-.53
    control, held = [0,2,5], [1,3,4]
    a,b,c = np.linalg.solve(np.c_[station[control], np.ones(3), -station[control]*photo_x[control]],
                            photo_x[control])
    predicted = (a*station+b)/(1+c*station)
    photo = dict(control_pier_x_px=photo_x[control].tolist(),
                 withheld_pier_x_px=photo_x[held].tolist(),
                 predicted_pier_x_px=predicted[held].tolist(),
                 mae_px=float(np.mean(abs(predicted[held]-photo_x[held]))))
    assert photo['mae_px'] < 15
    floor = float(np.median(primary[(primary[:,1] > 1.1) & (primary[:,1] < 2.3)
                                   & (primary[:,2] < 103.40),2]))
    beam_bottom, beam_top = floor+3.95, floor+5.56
    parts, span, door_bay, rear = assemble(frame,piers,front,slope,floor,beam_bottom,beam_top)
    bounds = [span[0],floor,span[1],beam_top]
    placements = []
    for (kind,*_), payload in streamed_values(place, {'LocalFacadePlacements','FacadeBatches'}):
        rows = json.loads(payload)
        for row in rows['modules'] if kind == 'LocalFacadePlacements' else rows:
            if row['feature'].split('.')[0] == OWNER.split('.')[0] and np.dot(row['along'],frame.along) > .9999:
                placements.append(row)
    kits = {'Kit-' + row['kit'] for row in placements}
    native = decode(place,origin,lambda name: name in kits or name in
                    {NODE+'-wall-finish','Collision-'+NODE} or
                    name.startswith(('r01_c06_ground','r02_c06_ground','r01_c06_pavers','r02_c06_pavers',
                                     'r01_c06_concrete','r02_c06_concrete')))
    wall = triangles_mesh(native[NODE+'-wall-finish'])
    collision = triangles_mesh(native['Collision-'+NODE])
    visual_cut, visual_area = cut_wall(wall,frame,bounds)
    collision_cut, collision_area = cut_wall(collision,frame,bounds)
    # Remove shallow legacy sills and returns inside the same cutter, including faces
    # normal to the front. The compass-aligned outward-plane cut alone leaves these.
    local_visual = frame.project(visual_cut.triangles.reshape(-1,3)).reshape(-1,3,3)
    local_visual = clip_box(local_visual,
                            np.array([span[0],floor,-.45]),
                            np.array([span[1],beam_top,.15]), inside=False)
    keep = np.linalg.norm(np.cross(local_visual[:,1]-local_visual[:,0],
                                   local_visual[:,2]-local_visual[:,0]),axis=1)>1e-9
    local_visual = local_visual[keep].reshape(-1,3)
    clipped_visual = frame.position(local_visual[:,:2],local_visual[:,2]).reshape(-1,3,3)
    opening_area = box(*bounds).area
    print("cut areas", bounds, visual_area, collision_area, opening_area, flush=True)
    assert .70*opening_area < visual_area < 1.15*opening_area
    assert abs(collision_area-opening_area) < .02

    # Remove north modules only if they intersect the cut in both station and height.
    removed, retained, original = [], [], []
    for row in placements:
        template = native['Kit-'+row['kit']] - origin
        triangles = placed_triangles(row, template, origin)
        local = frame.project(triangles.reshape(-1,3))
        a,b = local.min(0),local.max(0)
        original.append(triangles)
        if a[2] < .35 and b[2] > -.5 and a[0] < span[1] and b[0] > span[0] and a[1] < beam_bottom and b[1] > floor:
            removed.append(dict(id=row['id'],wall=row['wall'],station_m=[a[0],b[0]],height_m=[a[1],b[1]],
                                extends_beyond_cut=bool(a[0]<span[0] or b[0]>span[1] or a[1]<floor or b[1]>beam_top)))
        else:
            retained.append(triangles)

    scene = trimesh.Scene()
    for name, mesh in parts.items():
        scene.add_geometry(mesh.copy().apply_translation(-origin), node_name=name, geom_name=name)
    model = HERE / 'campbell-north-patch.glb'
    model.write_bytes(scene.export(file_type='glb'))
    packed = HERE / 'campbell-north-patch.rbxlx'
    pack(model,packed,meters_per_stud=STUD)
    reopened = decode(packed,origin,lambda name: name in parts)
    assert set(reopened) == set(parts)
    error = max(float(np.max(abs(reopened[name]-mesh.triangles))) for name,mesh in parts.items())
    assert error < .0001
    candidate = np.concatenate((clipped_visual,*reopened.values(),*retained))
    before = np.concatenate((wall.triangles,*original))
    local = lambda tris: frame.project(tris.reshape(-1,3)).reshape(-1,3,3)
    bays = (np.array(piers[:-1])+piers[1:])/2
    openings = np.c_[bays,np.full(len(bays),floor+1.61)]
    old_depth = outward_depth(local(before),openings)
    new_depth = outward_depth(local(candidate),openings)
    collision_after = np.concatenate((collision_cut.triangles,*reopened.values()))
    new_collision_depth = outward_depth(local(collision_after),openings)
    assert np.isfinite(old_depth).all() and np.isfinite(new_depth).all()
    assert np.max(new_depth) < -1.8 and np.max(new_collision_depth) < -1.8
    feet = np.c_[piers,np.full(len(piers),floor+.3)]
    beam = np.c_[bays,np.full(len(bays),beam_top-.25)]
    contact = outward_depth(local(candidate),np.concatenate((feet,beam)))
    assert np.min(contact) > .75

    # This broader photo-supported section is a vertical near-face screen, not a
    # held-out camera registration. The beam-facing 2018 sample is intentionally paired.
    holdout = np.load(SURVEY / 'evaluation_only_lidar.npz')[EDGE]
    s,d,z,c,first,last = holdout.T
    surface = (s>=span[0]) & (s<=span[1]) & (d>.45) & (d<1.20)
    surface &= (c==6) | ((c==1) & (first==1) & (last==1))
    beam_holdout = surface & (z>beam_bottom+.10) & (z<beam_top-.02)
    pier_holdout = surface & (z>floor+.65) & (z<beam_bottom-.12)
    historical = {}
    for label, mask in [('beam_face',beam_holdout),('pier_height_band',pier_holdout)]:
        if not mask.any():
            historical[label] = dict(points=0)
            continue
        points = frame.position(np.c_[s[mask],z[mask]],d[mask])
        historical[label] = dict(before=grade(before,points),after=grade(candidate,points),
                                 data=holdout[mask,:3].tolist())
    assert historical['beam_face']['after']['mae_m'] < historical['beam_face']['before']['mae_m']

    hh = holdout[(s>=span[0]) & (s<=span[1]) & (d>=1.1) & (d<=2.3) & (z<103.4) & (c==2),2]
    ground_by_node = {key:local(value) for key,value in native.items()
                      if any(tag in key for tag in ('_ground','_pavers','_concrete'))}
    ground_local = np.concatenate(list(ground_by_node.values()))[...,[0,2,1]]
    probes = np.array([(station, depth) for station in bays for depth in (.10,.5,.82,1.05,1.25)])
    terrain = outward_depth(ground_local,probes)
    outer = probes[:,1] >= 1.05
    assert np.isfinite(terrain[outer]).all(), terrain.tolist()
    assert np.max(abs(floor-terrain[outer])) < .12
    terrain_delta = [float(floor-z) if np.isfinite(z) else None for z in terrain]
    inner_probes = np.array([(station,depth) for station in bays for depth in (-1.8, -.8, .2, .65)])
    # Keep the terrain cut inside the surveyed floor footprint so the slab masks its seam.
    terrain_low = np.array([span[0]+.01, floor-.14, rear+.02])
    terrain_high = np.array([span[1]-.01, floor+.32, .81])
    cut_ground = {}
    ground_trim = {}
    for key, triangles in ground_by_node.items():
        removed_patch = clip_box(triangles,terrain_low,terrain_high,inside=True)
        if len(removed_patch):
            ground_trim[key] = len(removed_patch)
            triangles = clip_box(triangles,terrain_low,terrain_high,inside=False)
        cut_ground[key] = triangles
    proposed_ground = np.concatenate((*cut_ground.values(),local(reopened['gallery_floor'])))[...,[0,2,1]]
    walking = outward_depth(proposed_ground,inner_probes)
    assert np.isfinite(walking).all() and np.max(abs(walking-floor)) < .07, np.c_[inner_probes,walking].tolist()
    assert ground_trim
    result = dict(terrain_trim=dict(local_axes=['station','elevation','outward_depth'],
                                    low=terrain_low.tolist(),high=terrain_high.tolist(),
                                    clipped_patch_faces_by_node=ground_trim),
                  shell_trim_depth_bounds_m=[-.45,.15],
                  walk_floor_probes=len(walking), walk_floor_max_abs_error_m=float(np.max(abs(walking-floor))),
                  checkpoints=dict(approach_probes=int(outer.sum()),
                                   approach_max_level_difference_m=float(np.max(abs(floor-terrain[outer])))),
                  span_m=list(span), host_cut_station_elevation_m=bounds,
                  visual_cut_m2=visual_area, collision_cut_m2=collision_area, host_slice_area_m2=opening_area,
                  floor_height_m=floor, beam_heights_m=[beam_bottom,beam_top],
                  primary_fascia_points=fascia_n, fascia_depth_intercept_and_slope=[front,slope],
                  pier_centers_m=piers, pier_width_m=1.06, entry_bay_m=door_bay, recessed_backing_depth_m=rear, primary_supported_piers_m=supported_piers, photo_station_check=photo,
                  removed_modules=removed, north_modules_sampled=len(placements),
                  ray_test=dict(old_bay_front_m=old_depth.tolist(),new_bay_front_m=new_depth.tolist(),
                                new_collision_bay_front_m=new_collision_depth.tolist(),
                                min_post_or_beam_front_m=float(contact.min())),
                  holdout_2018=historical,
                  holdout_2018_forecourt_level=metrics(hh-floor) if len(hh) else dict(points=0),
                  packed_forecourt_mesh_height_difference_m={
                      'station_depth_probes':probes.tolist(),'lidar_floor_minus_terrain':terrain_delta},
                  patch_parts=len(parts), patch_faces=sum(len(x.faces) for x in parts.values()),
                  native_readback_max_error_m=error, meters_per_stud=STUD,
                  native_host_sha256=HOST_SHA)
    (HERE/'grade.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in {'removed_modules','packed_forecourt_mesh_height_difference_m'}},indent=2))


if __name__ == '__main__':
    main()
