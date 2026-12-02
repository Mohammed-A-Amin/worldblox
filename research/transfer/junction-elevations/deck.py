"""Trace a continuous walking level through competing terrain, deck and canopy returns."""
import numpy as np
import shapely
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def fit(line,pts,step=.25,anchors=None):
    xy=shapely.points(pts[:,:2])
    st=shapely.line_locate_point(line,xy)
    sel=shapely.distance(line,xy)<.68
    st,z=st[sel],pts[sel,2]
    stations=np.linspace(0,line.length,int(np.ceil(line.length/step))+1)
    edges=np.arange(np.floor(z.min())-.05,np.ceil(z.max())+.1,.05)
    heights=(edges[:-1]+edges[1:])/2
    emissions=[]
    for s in stations:
        q=z[abs(st-s)<.38]
        counts=gaussian_filter1d(np.histogram(q,edges)[0].astype(float),1.15)
        # Avoid letting a few canopy returns outweigh longer, well-supported runs.
        emissions.append(np.log1p(counts))
    emissions=np.array(emissions)
    previous=emissions[0].copy();path=[]
    if anchors is not None:previous[abs(heights-anchors[0])>.20]=-np.inf
    shifts=np.arange(-4,5)
    for row in emissions[1:]:
        scores=np.full((len(shifts),len(heights)),-np.inf)
        for i,k in enumerate(shifts):
            src=np.arange(max(0,-k),min(len(heights),len(heights)-k))
            scores[i,src+k]=previous[src]-.25*abs(k)
        best=scores.argmax(axis=0)
        path.append(np.arange(len(heights))-shifts[best])
        previous=row+scores.max(axis=0)
    if anchors is not None:
        previous[abs(heights-anchors[1])>.20]=-np.inf
        if not np.isfinite(previous).any():raise ValueError("No continuous deck between approach heights")
    idx=[previous.argmax()]
    for prev in reversed(path):idx.append(prev[idx[-1]])
    return stations,heights[np.array(idx[::-1])]


def stair_profile(line,pts,stations,levels):
    xy=shapely.points(pts[:,:2]);st=shapely.line_locate_point(line,xy)
    keep=(shapely.distance(line,xy)<.65)&(abs(pts[:,2]-np.interp(st,stations,levels))<.35)
    st,z=st[keep],pts[keep,2]
    bins=np.arange(np.floor(z.min())-.0125,np.ceil(z.max())+.05,.025)
    count=gaussian_filter1d(np.histogram(z,bins)[0].astype(float),.8)
    peaks=find_peaks(count,distance=4,prominence=1.4)[0]
    pairs=[]
    for i in peaks:
        h=bins[i]+.0125;valid=abs(z-h)<.055
        if valid.sum()>=6:pairs.append((np.median(st[valid]),np.median(z[valid])))
    pairs=np.array(sorted(pairs))
    if len(pairs)<4 or np.quantile(abs(np.diff(pairs[:,1])),.9)>.25:
        raise ValueError("Individual tread sequence is unresolved")
    return np.r_[0,(pairs[1:,0]+pairs[:-1,0])/2,line.length],pairs[:,1]


def ribbon(line,stations,heights,width,*,stairs=False,thickness=.18):
    # Duplicate the station at a riser to keep its two levels and a vertical face.
    coords=np.asarray(line.coords);dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(coords,axis=0),axis=1))]
    if stairs:
        if len(coords)!=2:raise ValueError("Straight step flights only")
        s=np.repeat(stations,2)[1:-1];h=np.repeat(heights,2)
        underside=np.interp(stations,(stations[1:]+stations[:-1])/2,heights)-thickness-.18
        section=shapely.Polygon(np.vstack([np.column_stack([s,h]),np.column_stack([stations,underside])[::-1]]))
        mesh=trimesh.creation.extrude_polygon(section,height=width)
        d=(coords[1]-coords[0])/dist[-1];v=d[::-1]*[-1,1]
        mesh.apply_transform([[d[0],0,v[0],coords[0,0]-v[0]*width/2],
                              [0,1,0,0],[d[1],0,v[1],coords[0,1]-v[1]*width/2],[0,0,0,1]])
        if not mesh.is_volume:raise ValueError("Invalid stair solid")
        return mesh
    else:
        s=np.unique(np.r_[stations,dist]);h=np.interp(s,stations,heights)
    d=np.diff(coords,axis=0)/np.diff(dist)[:,None]
    centers=shapely.get_coordinates(shapely.line_interpolate_point(line,s))
    a=d[np.clip(np.searchsorted(dist,s-.00001)-1,0,len(d)-1)]
    b=d[np.clip(np.searchsorted(dist,s+.00001)-1,0,len(d)-1)]
    tangent=(a+b)/np.linalg.norm(a+b,axis=1)[:,None]
    offset=tangent[:,::-1]*[-1,1]*width/2/np.maximum(.2,(tangent*a).sum(axis=1))[:,None]
    lo=h-thickness
    vertices=[]
    for xy,v in ((centers-offset,h),(centers+offset,h),(centers-offset,lo),(centers+offset,lo)):
        vertices.extend(np.column_stack([xy[:,0],v,xy[:,1]]))
    N=len(s);faces=[]
    def quad(a,b,c,d):faces.extend(([a,b,c],[a,c,d]))
    for i in range(N-1):
        quad(i,i+1,N+i+1,N+i)
        quad(2*N+i,3*N+i,3*N+i+1,2*N+i+1)
        quad(i,2*N+i,2*N+i+1,i+1)
        quad(N+i,N+i+1,3*N+i+1,3*N+i)
    quad(0,N,3*N,2*N);quad(N-1,3*N-1,4*N-1,2*N-1)
    mesh=trimesh.Trimesh(vertices,faces,process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if mesh.volume<0:mesh.invert()
    if not mesh.is_volume:raise ValueError("Invalid deck topology")
    return mesh


def clipped_deck(feature,stations,heights):
    """Keep the mapped footprint at tight bends, including the inside of switchbacks."""
    import manifold3d as md
    from worldblox.terrain import TerrainFaces
    from worldblox.mapdata import _draped
    shape=feature.geometry
    w,n,e,s=shape.bounds
    x,z=np.meshgrid(np.linspace(w,e,1+int(np.ceil((e-w)/.25))),
                    np.linspace(n,s,1+int(np.ceil((s-n)/.25))))
    along=shapely.line_locate_point(feature.centerline,shapely.points(x,z))
    surface=TerrainFaces(shape.bounds,np.interp(along,stations,heights))
    body=_draped(shape,None,0,thickness=.18,terrain=surface)
    reduced=md.Manifold(md.Mesh64(body.vertices.copy(),body.faces.astype("uint64"))).simplify(.008).to_mesh64()
    mesh=trimesh.Trimesh(reduced.vert_properties[:,:3],reduced.tri_verts,process=False)
    if not mesh.is_volume:raise ValueError("Invalid triangulated deck")
    return mesh
