"""Shared tread boundaries for the P76 survey profile, its terrain cut and its rails."""
import numpy as np
import shapely
import trimesh
from shapely.ops import substring
from worldblox import mapdata


def boundaries(feature, profile):
    drops = profile['first_drop_m'] + np.arange(mapdata._stair_count(feature))*profile['tread_run_m']
    if not 0 < drops[0] <= drops[-1] < feature.centerline.length:
        raise ValueError("Measured drops outside mapped way")
    return np.r_[0., drops, feature.centerline.length]


def geometry(feature,tile,survey,profile,rails,join=False):
    line=feature.centerline
    edges=boundaries(feature,profile)
    heights=profile['upper_landing_height_m']+np.arange(len(edges)-1)*profile['rise_m']
    half=feature.geometry.area/(2*line.length)
    if not rails:
        for a,b,h in zip(edges[:-1],edges[1:],heights):
            polygon=substring(line,a,b).buffer(half,cap_style='flat',quad_segs=3).intersection(tile)
            if polygon.area>.0001:
                mesh=mapdata._draped(polygon,survey,0,lambda xy:np.full(len(xy),h))
                if mesh is not None:
                    yield mesh
        return
    for side in mapdata._handrail_sides(feature.tags):
        offset={'right':1,'left':-1,'center':0}[side]*max(0,half-.12)
        path=line.offset_curve(offset) if offset else line
        for part in shapely.get_parts(path):
            if part.length<.6:
                continue
            turn=shapely.line_interpolate_point(line,edges[[1,-2]])
            k=shapely.line_locate_point(part,turn)
            stations=np.unique(np.clip(np.r_[.08,k,np.arange(.08,part.length-.08,1.5),part.length-.08],.08,part.length-.08))
            xy=shapely.get_coordinates(shapely.line_interpolate_point(part,stations))
            at=shapely.line_locate_point(line,shapely.points(xy))
            # Ramp the top rail smoothly across the flight; post feet follow individual treads.
            top=np.interp(at,edges[[1,-2]],heights[[0,-1]])+.90
            foot=heights[np.searchsorted(edges[1:-1],at,side='right')]-.05
            if join:
                for reach in (-.04,.04):
                    foot=np.minimum(foot,heights[np.searchsorted(edges[1:-1],at+reach,side='right')]-.05)
            crown=np.column_stack((xy[:,0],top,xy[:,1]))
            feet=np.column_stack((xy[:,0],foot,xy[:,1]))
            for a,b in [*zip(feet,crown),*zip(crown,crown[1:])]:
                length=np.linalg.norm(b-a)
                if length<.02:
                    continue
                pad=.007*(b-a)/length
                tube=trimesh.creation.cylinder(radius=.032,sections=8,segment=[a-pad,b+pad])
                mesh=mapdata._clip_convex(tube,tile.bounds)
                if mesh is not None:
                    yield mesh


def landing_grid(original,grid,survey,features,profiles):
    """Adjust nearby ground posts to the measured landing height at each end."""
    from worldblox.terrain import TerrainFaces
    from scipy.optimize import lsq_linear
    centers, samples, goals = [], [], []
    for f in features:
        if f.kind!='steps' or f.id not in profiles:
            continue
        p=profiles[f.id]
        line=f.centerline
        for distance,end_height,direction in [(0,p['upper_landing_height_m'],-1),
                (line.length,p['upper_landing_height_m']+mapdata._stair_count(f)*p['rise_m'],1)]:
            end=np.array(line.interpolate(distance).coords[0])
            t=np.subtract(line.interpolate(min(line.length,distance+.1)).coords[0],
                          line.interpolate(max(0,distance-.1)).coords[0])
            t/=np.linalg.norm(t)
            normal=t[::-1]*[-1,1]
            center=end+.12*direction*t
            centers.append(center)
            for v in np.linspace(-.4,.4,5):
                samples.append(center+v*(f.geometry.area/line.length)*normal)
                goals.append(end_height-.014)
    centers=np.array(centers)
    samples=np.array(samples)
    def basis(x,z):
        return [np.exp(-((x-c[0])**2+(z-c[1])**2)/(2*2.6**2)) for c in centers]
    matrix=np.zeros((len(samples),len(centers)))
    residual=np.array(goals)
    for tile in grid.tiles():
        w,n,e,s=tile.bounds
        valid=(samples[:,0]>=w)&(samples[:,0]<e)&(samples[:,1]>=n)&(samples[:,1]<s)
        if not valid.any():continue
        x,z,y=original(tile.bounds,survey)
        residual[valid]-=TerrainFaces(tile.bounds,y).height(samples[valid])
        for i,b in enumerate(basis(x,z)):
            matrix[valid,i]=TerrainFaces(tile.bounds,b).height(samples[valid])
    coeff=lsq_linear(matrix,residual,bounds=(-.40,.40)).x
    def adjusted(bounds,survey,**kwargs):
        x,z,y=original(bounds,survey,**kwargs)
        correction=sum(v*b for v,b in zip(coeff,basis(x,z)))
        return x,z,y+np.where(abs(correction)>.001,correction,0)
    return adjusted
