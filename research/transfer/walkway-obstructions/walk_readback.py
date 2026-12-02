"""Sample exported walking surfaces and overhead shell at the same three route lanes."""
import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh


def inspect(scene,origin,host,probes):
    lowest=np.array_split(probes,3)[0]
    predicted=lowest[:,1]-.35
    count=len(lowest)
    eyes=lowest.copy();eyes[:,1]=predicted+1.35
    down=np.tile([0,-1.,0],(count,1))
    floor=np.full(count,np.nan);roof=floor.copy()
    for target,directions in [(floor,down),(roof,-down)]:
        hits,ids,_=host.ray.intersects_location(eyes,directions,multiple_hits=False)
        if len(ids):target[ids]=hits[:,1]
    xy=eyes[:,[0,2]];lo=xy.min(axis=0);hi=xy.max(axis=0)
    for node in scene.graph.nodes_geometry:
        if node.rsplit('_',2)[-2] not in {'asphalt','stone','brick','pavers','gravel','concrete'} and not node.endswith('_ground'):continue
        tf,g=scene.graph[node]
        bounds=trimesh.transform_points(trimesh.bounds.corners(scene.geometry[g].bounds),tf)+origin
        if (bounds.max(axis=0)[[0,2]]<lo).any() or (bounds.min(axis=0)[[0,2]]>hi).any():continue
        mesh=_world_mesh(scene,[node],origin)
        hits,ids,_=mesh.ray.intersects_location(eyes,down,multiple_hits=False)
        if len(ids):floor[ids]=np.fmax(floor[ids],hits[:,1])
    ok=np.isfinite(floor)
    pairs=np.diff(floor.reshape(3,-1),axis=1)
    clearance=roof-floor
    body=[]
    for h in (.35,1.1,1.65):
        q=eyes[ok].copy();q[:,1]=floor[ok]+h
        body.append(int(host.contains(q).sum()))
    residual=host.contains(probes)
    jumps=[]
    for lane,station in np.argwhere(abs(pairs)>.2):
        k=lane*(count//3)+station
        jumps.append(dict(lane=int(lane),station_index=int(station),xy=xy[k:k+2].tolist(),floor=floor[k:k+2].tolist(),
                          predicted=predicted[k:k+2].tolist()))
    return dict(large_changes=jumps,samples=count,supported=int(ok.sum()),unresolved_floor_hits=int((~ok).sum()),
        measured_body_hits=body,prediction_conflicts=probes[residual].tolist(),
        headroom_under_2m=int(np.sum(clearance<2)),min_headroom_m=float(np.nanmin(clearance)) if np.isfinite(clearance).any() else None,
        height_changes_over_20cm=int(np.sum(abs(pairs)>.2)),max_adjacent_change_m=float(np.nanmax(abs(pairs))) if np.isfinite(pairs).any() else None)
