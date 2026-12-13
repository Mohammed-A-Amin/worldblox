"""Search exact packed north pads for a bounded connection to the photographed sill."""
from hashlib import file_digest
import json

import numpy as np
import trimesh

from native import HERE, ORIGIN, local, assembled, decode, raw
from benchmark_native import once, read
from worldblox.export import write_json

build=HERE.parents[1]/"ground-photo-campus-v2"
place=once(build)
metadata=read(place.with_name("conversion.json"))
scope_tiles={"r02_c05","r03_c05"}
levels=("_concrete_","_pavers_","_brick_","_asphalt_","_gravel_","_stairs_")
surface_nodes={row["node"] for row in metadata["meshes"]
           if row["walkable"] and row["node"][:7] in scope_tiles
           and (row["node"].endswith("_ground") or any(k in row["node"] for k in levels))}
shell="Collision-r03_c05_w24025424_0_0_0_building"
triangles=decode(place,lambda node:node in surface_nodes or node==shell)
terrain=[]
for node,tri in triangles.items():
    if node==shell: continue
    here=local(tri)
    narrow=(here[:,:,0].min(axis=1)<10)&(here[:,:,0].max(axis=1)>-10)&(
        here[:,:,2].min(axis=1)<12)&(here[:,:,2].max(axis=1)>-10)
    terrain.append(tri[narrow])
ground=raw(np.concatenate(terrain))
collider=raw(triangles[shell])


def hits(mesh, points, heading, multiple=False):
    start=assembled(points)
    scene_heading=assembled([heading])[0]-assembled([[0,0,0]])[0]
    return mesh.ray.intersects_location(start, np.broadcast_to(scene_heading,start.shape).copy(),
                                        multiple_hits=multiple)


def floor(q):
    path=np.c_[q[:,0],np.full(len(q),106.5),q[:,1]]
    returns,used,_=hits(ground,path,[0,-1,0])
    answer=np.full(len(path),np.nan)
    answer[used]=returns.reshape(-1,3)[:,1]+ORIGIN[1]
    return answer


s,d=np.meshgrid(np.arange(-8,8.01,.25),np.arange(-8,-.20,.25))
area=np.c_[s.ravel(),d.ravel()]
surface=floor(area)
expected_threshold=101.18
near_threshold=np.isfinite(surface)&(abs(surface-expected_threshold)<=.23)
slab=(abs(area[:,0]-.32)<2.25)&(area[:,1]>=-4.25)
packed_max=float(np.nanmax(surface[slab]))
assert not near_threshold[slab].any()

below_probe_depths=np.arange(.2,10.21,.25)
sides=np.linspace(-.38,.38,5)
d,t=np.meshgrid(below_probe_depths,sides)
profile=np.c_[d.ravel()*.0625+t.ravel(),d.ravel()]
existing=floor(profile)
inside=np.isfinite(existing)
from_floor=np.c_[profile[inside,0],existing[inside]+1.65,profile[inside,1]]
head,seen,_=hits(collider,from_floor,[0,1,0])
current_headroom=np.full(len(from_floor),np.nan)
current_headroom[seen]=head.reshape(-1,3)[:,1]+ORIGIN[1]-existing[inside][seen]
prospective=np.c_[profile[:,0],np.full(len(profile),expected_threshold+1.65),profile[:,1]]
# A body walking on the survey-supported upper level encounters the preserved
# ground-level native shell on the current path axis.
actual,blocked,_=hits(collider,prospective,[0,0,1])
can_reach=local(actual.reshape(-1,3))[:,2]-prospective[blocked,2]
with place.open("rb") as stream:
    digest=file_digest(stream,"sha256").hexdigest()
result={
    "native_place_sha256":digest,
    "north_apron_probe_count":len(area),
    "north_apron_finite_count":int(np.isfinite(surface).sum()),
    "north_apron_near_sill_matches_count":int(near_threshold.sum()),
    "within_4_25m_portal_footprint_packed_top_m":packed_max,
    "near_sill_in_portal_footprint_count":int(near_threshold[slab].sum()),
    "within_portal_footprint_max_gap_to_survey_sill_m":float(expected_threshold-np.nanmin(surface[slab])),
    "within_portal_footprint_min_gap_to_survey_sill_m":float(expected_threshold-packed_max),
    "current_lower_route_probe_count":len(existing),
    "current_lower_route_ground_range_m":[float(np.nanmin(existing)),float(np.nanmax(existing))],
    "current_lower_route_vertical_collider_hits":int(np.isfinite(current_headroom).sum()),
    "current_lower_route_median_headroom_m":float(np.nanmedian(current_headroom)),
    "existing_lower_route_room_to_upper_floor_min_m":float(expected_threshold-np.nanmax(existing)),
    "upper_route_probe_count":len(prospective),
    "upper_route_probes_with_forward_collider":len(blocked),
    "upper_route_probes_blocked_within_final_meter":int((can_reach<1).sum()),
    "decision":"Withhold the arch until the elevated north courtyard and full mapped breezeway can be reconstructed together.",
}
write_json(HERE/"compiler-tie-in-check.json",result)
print(json.dumps(result,indent=2))
