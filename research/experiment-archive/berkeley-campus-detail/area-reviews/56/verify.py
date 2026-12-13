"""Read back the delivered candidate, comparing exact v2 faces and both flights."""
import json
import numpy as np
import shapely
import trimesh

import prototype as p

SOURCE = p.PILOT / "matched-v2/Bancroft east.glb"
CANDIDATE = p.OUT / "matched/Bancroft east.glb"
old = trimesh.load_scene(SOURCE, process=False)
new = trimesh.load_scene(CANDIDATE, process=False)
patch = trimesh.load_scene(p.OUT / "bancroft-native-nodes.glb", process=False)
delta = p.read(p.OUT / "native-face-delta.json")
soup = np.load(p.OUT / "native-face-delta.npz")

def mesh_from(tris):
    return trimesh.Trimesh(tris.reshape(-1, 3), np.arange(tris.size//3).reshape(-1, 3), process=False)

def roof(scene):
    keys = [p.CLAY, p.MEMBRANE, "east_eave_granite", "east_eave_clay_tile"]
    return trimesh.util.concatenate([scene.geometry[k] for k in keys if k in scene.geometry])

def roof_polygon(mesh):
    return shapely.union_all(shapely.polygons(mesh.triangles[mesh.face_normals[:, 1] > .01][:, :, [0, 2]]))

def gap(mesh, points):
    return trimesh.proximity.closest_point(mesh, p.assembled(np.array(points)))[1]

def measure(y, ref, mask):
    err = np.abs(y[mask] - ref[mask])
    return dict(mae_m=float(err.mean()), p90_m=float(np.quantile(err, .9)))

old_roof, new_roof = roof(old), roof(new)
coverage_drift = roof_polygon(old_roof).symmetric_difference(roof_polygon(new_roof)).area
assert coverage_drift < .001, coverage_drift
stats = {"roof_footprint_symmetric_difference_m2": coverage_drift}
data = np.load(p.AREA / "w24024508-diagnostic.npz")
gx, gz = np.meshgrid(data["x"], data["z"])
xy = np.column_stack((gx.ravel(), gz.ravel())) - p.ORIGIN[[0, 2]]
s, d, _ = p.section(np.column_stack((xy[:, 0], np.zeros(len(xy)), xy[:, 1]))).T
y0, y1 = [p.mesh_heights(m, xy) + p.ORIGIN[1] for m in [old_roof, new_roof]]
area28_scene = trimesh.load_scene(p.AREA / "library-roof-replacements.glb", process=False)
pose, node = area28_scene.graph["w24024508"]
area28_roof = area28_scene.geometry[node].copy().apply_transform(pose)
area28_y = p.mesh_heights(area28_roof, xy) + p.ORIGIN[1]
outside = (d < p.TIE - .0001) & np.isfinite(y0) & np.isfinite(y1)
stats["outside_edit_max_height_change_m"] = float(np.abs(y1[outside]-y0[outside]).max())
assert stats["outside_edit_max_height_change_m"] < .0001
scores, profile = {}, {}
for k in ["primary", "older"]:
    ref = data[k].ravel()
    scores[k] = {}
    east = (s > 0) & (s < p.LENGTH) & (d <= 0) & (d >= p.TIE)
    for name, region in [("whole_roof", np.ones(len(s), bool)),
                         ("edited_strip", east),
                         ("central_7_to_48m", east & (s > 7) & (s < 48))]:
        eligible = np.isfinite(ref) & region
        both = eligible & np.isfinite(y0) & np.isfinite(y1)
        lost = eligible & np.isfinite(y0) & ~np.isfinite(y1)
        gained = eligible & ~np.isfinite(y0) & np.isfinite(y1)
        worse = np.abs(y1[both] - ref[both]) - np.abs(y0[both] - ref[both])
        scores[k][name] = dict(paired=int(both.sum()), lost=int(lost.sum()), gained=int(gained.sum()),
                              baseline=measure(y0, ref, both), candidate=measure(y1, ref, both),
                              worsened_over_1cm=int((worse > .01).sum()),
                              improved_over_1cm=int((worse < -.01).sum()))
        assert not lost.any()
        assert scores[k][name]["candidate"]["mae_m"] <= scores[k][name]["baseline"]["mae_m"], scores
        assert scores[k][name]["candidate"]["p90_m"] <= scores[k][name]["baseline"]["p90_m"] + 1e-5, scores
    disagreement = np.isfinite(area28_y) & np.isfinite(y0)
    stats["area28_vs_exact_v2_max_paired_m"] = float(np.abs(area28_y[disagreement] - y0[disagreement]).max())
    profile[k] = {}
    for station in [0, -1, -2, -3.5, -8.9]:
        m = (s > 7) & (s < 48) & (abs(d - station) < .25) & np.isfinite(ref)
        profile[k][station] = dict(finite=int(m.sum()), observed_m=float(np.median(ref[m])),
                                   library_roof_m=float(np.nanmedian(area28_y[m])),
                                   native_before_m=float(np.nanmedian(y0[m])),
                                   native_candidate_m=float(np.nanmedian(y1[m])))
stats["vertical_samples"] = scores
stats["profile_half_meter_bins"] = profile

keys = ["mesh_%05d" % i for i in range(2702, 2714)]
new_keys = keys + ["east_eave_granite", "east_eave_clay_tile"]
records = [row for row in p.read(p.V2 / "Generation evidence.json")["campus_refinement"]["ground_photo_facades"]
           if row["feature"] == "w24024508"]
opening_sdy, target_d = [], []
for row in records:
    for i, (a, b, c, e) in enumerate(row["opening_bounds_station_elevation_m"]):
        opening_sdy.append([a + .45*(c-a), 2, b + .37*(e-b)])
        target_d.append(row["wall_depth_m"] - (.28 if i >= row["window_count"] else .20))
origins = p.assembled(np.array(opening_sdy))
direction = np.broadcast_to([-p.OUTWARD[0], 0, -p.OUTWARD[1]], origins.shape).copy()
for label, scene, selected in [("baseline", old, keys), ("candidate", new, new_keys)]:
    visual = trimesh.util.concatenate([scene.geometry[k] for k in selected])
    hits, idx, _ = visual.ray.intersects_location(origins, direction, multiple_hits=False)
    assert len(idx) == 58
    errors = np.abs(p.section(hits)[:, 1] - np.array(target_d)[idx])
    assert errors.max() < .03
    stats[label + "_photo_opening_rays"] = dict(hits=len(idx), max_back_error_m=float(errors.max()))

stone = new.geometry["east_eave_granite"]
attic = new.geometry[p.GRANITE]
eave = new.geometry["east_eave_clay_tile"]
wall = new.geometry[p.WALL]
coll = patch.geometry[p.COLLISION]
streets = np.linspace(.01, p.LENGTH - .01, 221)
eave_high = [(s, p.ATTIC, p.EAVE) for s in streets]
eave_low = [(s, p.ATTIC, p.ATTIC_BASE) for s in streets]
front_line = [(s, -.0015, p.CORNICE) for s in streets]
# The east perimeter has a 3 mm mapping kink at station 27; this probe uses
# its midpoint offset. Other seams below use exact depth planes.
joins = {
    "roof_at_attic_top": gap(eave, eave_high),
    "attic_top_to_roof": gap(trimesh.util.concatenate([attic, stone]), eave_high),
    "attic_foot_to_shelf": gap(trimesh.util.concatenate([attic, stone]), eave_low),
    "front_wall_to_cornice_shelf": gap(wall, front_line),
    "collision_attic_top": gap(coll, eave_high),
}
# Check the two actual roof/end-wall boundaries across every shelf and tile band.
for label, length, depth, slope in [("north", 0, -32.435, .073), ("south", p.LENGTH, -32.024, .066)]:
    depths = np.linspace(p.TIE + .001, -.01, 101)
    ss = length + depths / depth * -slope
    yy = np.where(depths <= p.ATTIC, p.transition(depths, 111.07), p.shelf(depths))
    probes = np.column_stack((ss, depths, yy))
    joins[label + "_end_wall"] = gap(trimesh.util.concatenate([wall, stone]), probes)
    joins[label + "_end_roof"] = gap(trimesh.util.concatenate([stone, eave]), probes)
    joins[label + "_end_collision"] = gap(coll, probes)
seam_xy = p.assembled(np.column_stack((streets, np.full(len(streets), p.TIE), np.zeros(len(streets)))))[:, [0, 2]]
base_tie = p.mesh_heights(old_roof, seam_xy)
new_tie = p.mesh_heights(new_roof, seam_xy)
assert np.isfinite(base_tie).all() and np.isfinite(new_tie).all()
joins["tie_line_vertical_delta"] = np.abs(base_tie - new_tie)
removed_instances = set(delta["remove_module_instances"])
assert set(old.graph.nodes_geometry) - set(new.graph.nodes_geometry) == removed_instances
for node in set(old.graph.nodes_geometry) - removed_instances:
    matrix0, key0 = old.graph[node]
    matrix1, key1 = new.graph[node]
    assert key0 == key1
    np.testing.assert_array_equal(matrix0, matrix1)
stats["removed_obsolete_module_instances"] = len(removed_instances)
stats["seams"] = {k: dict(points=len(z), max_gap_m=float(z.max())) for k, z in joins.items()}
assert all(z.max() < .004 for z in joins.values()), stats["seams"]

for k in delta["nodes"]:
    m = patch.geometry[k]
    removed = delta["nodes"][k]["remove_faces_zero_based"]
    n = delta["nodes"][k]["source_faces"] - len(removed)
    np.testing.assert_allclose(m.triangles[n:], soup[k + "_positions_m"], atol=8e-6, rtol=0)
    if k in old.geometry:
        np.testing.assert_allclose(m.triangles[:n], np.delete(old.geometry[k].triangles, removed, 0),
                                   atol=8e-6, rtol=0)
        np.testing.assert_allclose(m.visual.uv[m.faces[:n]],
                                   np.delete(old.geometry[k].visual.uv[old.geometry[k].faces], removed, 0),
                                   atol=8e-6, rtol=0)
for k in ["east_eave_granite", "east_eave_clay_tile", "east_eave_south_cornice_tail"]:
    np.testing.assert_allclose(patch.geometry[k].triangles, soup[k + "_positions_m"], atol=8e-6, rtol=0)
(p.OUT / "verification.json").write_text(json.dumps(stats, indent=2) + "\n")
print(json.dumps(stats, indent=2))
