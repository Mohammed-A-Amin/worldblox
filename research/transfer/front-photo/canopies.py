"""Measure projecting canopy tops inside photo-registered search windows."""
import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.export import linear_colors


def sample_top(strip, center, predicted_height, wall):
    station, depth, z = (strip[k] for k in ("st","side","z"))
    keep = ((abs(station-center) < 1.95) & (abs(z-predicted_height) < .85)
            & (depth > wall+.12) & (depth < wall+2.0))
    return np.column_stack((station[keep],depth[keep],z[keep]))


def build_canopies(shell, primary, older, survey):
    bodies, reports = [], []
    for pixel in survey["canopy_center_pixels"]:
        center = survey["canopy_center_station_m"] + (pixel-430)*survey["x_m_per_pixel"]
        predicted = survey["canopy_prediction_m"]
        wall, = mesh_heights(shell, np.array([[center,predicted]]))
        observed, held = [sample_top(strip,center,predicted,wall) for strip in (primary,older)]
        if len(observed)<30 or len(held)<5:
            raise ValueError("Insufficient survey support for canopy")
        left, right = np.quantile(observed[:,0],[.01,.99])
        front = np.quantile(observed[:,1],.99)
        height = np.median(observed[:,2])
        # The survey resolves the top. The shallow fascia thickness is a rendering prior.
        bottom = height-.20
        back = wall-.08
        box = trimesh.creation.box(extents=[right-left,front-back,height-bottom])
        box.apply_translation([(left+right)/2,(front+back)/2,(height+bottom)/2])
        box.visual.vertex_colors = linear_colors([[72,66,64,255]])[0]
        bodies.append(box)
        on_top = (held[:,0]>=left)&(held[:,0]<=right)&(held[:,1]<=front)
        if not on_top.any():
            raise ValueError("No independent canopy returns inside modeled outline")
        reports.append(dict(station=[left,right],normal=[back,front],top_m=height,
                            shell_m=wall,primary_returns=len(observed),older_returns=len(held),
                            older_inside=int(on_top.sum()),older_median_abs_height_error_m=float(
                                np.median(abs(held[on_top,2]-height)))))
    return bodies,reports


def level_segments(elevation):
    # Piecewise constant least squares, with a 10 cm split penalty to suppress range noise.
    cost = np.full(len(elevation)+1,np.inf)
    parent = np.zeros(len(cost),dtype=int)
    cost[0]=0
    for end in range(2,len(cost)):
        for start in range(end-1):
            segment = elevation[start:end]
            value = cost[start]+np.sum((segment-segment.mean())**2)+.10**2
            if value<cost[end]:
                cost[end],parent[end]=value,start
    end=len(elevation)
    segments=[]
    while end:
        start=parent[end]
        segments.append((start,end))
        end=start
    segments.reverse()
    return segments


def build_stair_flights(profiles, center, wall, foundation):
    """Fit level treads to the central profile and measure their connected lateral span."""
    primary, older = [np.asarray(rows) for rows in profiles]
    mid = primary[abs(primary[:,0])<=3]
    normal = np.unique(mid[:,1])
    elevation = np.array([np.median(mid[mid[:,1]==n,2]) for n in normal])
    segments=level_segments(elevation)
    bodies,reports=[],[]
    foot = float(np.median(elevation[segments[-1][0]:]))
    for start,end in segments[:-1]:
        z = float(np.median(elevation[start:end]))
        back = wall-.08 if start==0 else (normal[start-1]+normal[start])/2
        front = (normal[end-1]+normal[end])/2
        members = primary[(primary[:,1]>=normal[start])&(primary[:,1]<=normal[end-1])]
        centers = np.unique(members[:,0])
        consistent = [x for x in centers if np.median(abs(members[members[:,0]==x,2]-z))<.13]
        sides=[]
        for sign in (-1,1):
            span=0.
            for offset in sorted(x*sign for x in consistent if x*sign>0):
                if offset-span>.51:
                    break
                span=offset
            sides.append(center+sign*span)
        left,right=sides
        if right-left<5 or z<=foot+.05:
            raise ValueError("Unresolved stair width or height")
        box=trimesh.creation.box(extents=[right-left,front-back,z-foundation])
        box.apply_translation([(left+right)/2,(front+back)/2,(z+foundation)/2])
        box.visual.vertex_colors=linear_colors([[163,150,133,255]])[0]
        bodies.append(box)
        check=older[(abs(older[:,0])<3)&(older[:,1]>=back)&(older[:,1]<front)]
        reports.append(dict(station=sides,normal=[back,front],top_m=z,older_profile_cells=len(check),
                            median_abs_height_error_m=float(np.median(abs(check[:,2]-z))) if len(check) else None))
    return bodies,reports
