"""Constrain a covered route's walking level near broad, observed horizontal patches."""
import numpy as np
import shapely
from scipy.spatial import cKDTree


def floor_field(cloud,terrain,ring=None,continuous=False):
    low=cloud[(cloud[:,3]==cloud[:,4]) & (abs(cloud[:,2]-terrain(cloud[:,:2]))<2.1)]
    if not len(low):return terrain
    tree=cKDTree(low[:,:2])
    centers=np.unique(np.floor(low[:,:2]/.5),axis=0)*.5+.25
    accepted=[]
    for center,ids in zip(centers,tree.query_ball_point(centers,.85)):
        if len(ids)<12:continue
        pts=low[ids];z=np.median(pts[:,2])
        keep=abs(pts[:,2]-z)<.09
        if keep.mean()<.8 or keep.sum()<10:continue
        if np.linalg.eigvalsh(np.cov(pts[keep,:2].T)).min()<.018:continue
        accepted.append([*center,np.median(pts[keep,2])])
    if not accepted:return terrain
    anchors=np.array(accepted)
    tree=cKDTree(anchors[:,:2])
    if ring is not None:
        near=shapely.distance(shapely.points(anchors[:,:2]),ring)<1.2
        raised=near & (anchors[:,2]>terrain(anchors[:,:2])+.15)
        anchors_s=shapely.line_locate_point(ring,shapely.points(anchors[raised,:2]))
        anchor_z=anchors[raised,2]
        if continuous:
            all_s=shapely.line_locate_point(ring,shapely.points(anchors[near,:2]))
            all_z=anchors[near,2]
    def fitted(xy):
        base=terrain(xy)
        dist,idx=tree.query(xy,k=min(3,len(anchors)))
        if dist.ndim==1:dist,idx=dist[:,None],idx[:,None]
        dist_to_anchor=dist[:,0]
        weights=1/np.maximum(dist,.2)**2
        level=(weights*anchors[idx,2]).sum(axis=1)/weights.sum(axis=1)
        confidence=np.clip((4.-dist[:,0])/2.25,0,1)
        local=base+confidence*(level-base)
        if ring is not None and len(anchor_z):
            positions=shapely.points(xy)
            s=shapely.line_locate_point(ring,positions)
            cross=shapely.distance(ring,positions)
            carried=np.full(len(xy),-np.inf)
            for station,z in zip(anchors_s,anchor_z):
                arc=abs(s-station)
                dist=np.minimum(arc,ring.length-arc)+cross
                carried=np.maximum(carried,z-.12*dist if continuous else np.where(dist<20,z-.12*dist,-np.inf))
            # Keep direct observations where they document a lower surface.
            if continuous:
                upper=np.full(len(xy),np.inf)
                for station,z in zip(all_s,all_z):
                    arc=abs(s-station)
                    upper=np.minimum(upper,z+.12*(np.minimum(arc,ring.length-arc)+cross))
                return np.maximum(local,np.minimum(carried,upper))
            supported=np.clip((dist_to_anchor-.65)/1.35,0,1)
            local+=supported*np.maximum(carried-local,0)
        return local
    return fitted


def terrace_level(cloud, terrain, ring):
    """Fit one deck elevation when independent XY cells span most of a closed route."""
    last = cloud[cloud[:, 3] == cloud[:, 4], :3]
    distance = shapely.distance(shapely.points(last[:, :2]), ring)
    points = last[distance < 1.3]
    ground = terrain(points[:, :2])
    points = points[(points[:, 2] > ground-2) & (points[:, 2] < ground+10)]
    _, ids, counts = np.unique(np.floor(points[:, :2]), axis=0, return_inverse=True, return_counts=True)
    cells = []
    for group in np.split(points[np.argsort(ids)], np.cumsum(counts)[:-1]):
        if len(group) < 3:
            continue
        ordered = group[np.argsort(group[:, 2])]
        for band in np.split(ordered, 1+np.flatnonzero(np.diff(ordered[:, 2]) > .13)):
            if len(band) < 3 or np.ptp(band[:, 2]) > .18:
                continue
            if np.linalg.eigvalsh(np.cov(band[:, :2].T)).min() >= .007:
                cells.append([*band[:, :2].mean(axis=0), np.median(band[:, 2])])
    if len(cells) < 12:
        return None
    cells = np.asarray(cells)
    z = np.sort(cells[:, 2])
    stops = np.searchsorted(z, z+.18, side='right')
    start = np.argmax(stops-np.arange(len(z)))
    inlier = cells[(cells[:, 2] >= z[start]) & (cells[:, 2] <= z[stops[start]-1])]
    station = shapely.line_locate_point(ring, shapely.points(inlier[:, :2]))
    covered = np.histogram(station, np.linspace(0, ring.length, 13))[0]
    if np.count_nonzero(covered) < 8 or len(inlier) < .65*len(cells):
        return None
    return dict(elevation_m=float(np.median(inlier[:, 2])), cells=len(cells), supporting_cells=len(inlier),
                sectors=covered.tolist(), range_m=[float(inlier[:, 2].min()), float(inlier[:, 2].max())])
