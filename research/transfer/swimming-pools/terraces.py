"""Build nested roof terraces from construction-flight returns and a mapped footprint."""
import contourpy
import manifold3d as mf
import numpy as np
import shapely
import trimesh
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from shapely.geometry import Polygon


def terraces(baseline, survey, poly, native=None, grid=None, tile_origin=None, inset=.04, shallow=False):
    xy, h = survey.surface_observations(poly.bounds)
    keep = np.isfinite(h) & shapely.contains_xy(poly, *xy.T)
    xy, h = xy[keep], h[keep]
    # Greedily select separated modes, weighted by the area measured at that height.
    bins = np.arange(np.floor(h.min())-.1, np.ceil(h.max())+.3, .2)
    counts, _ = np.histogram(h,bins)
    centers = (bins[:-1]+bins[1:])/2
    scores = np.convolve(counts,[1,2,1],mode='same')
    levels=[]
    while len(levels)<12 and scores.max() >= max(12,len(h)*.01):
        peak=centers[np.argmax(scores)]
        levels.append(float(np.median(h[abs(h-peak)<.35])))
        scores[abs(centers-peak)<1.2]=0
    levels.sort()
    x0,z0,x1,z1 = poly.bounds
    xs=np.arange(np.floor(x0)-2,np.ceil(x1)+3,.5)
    zs=np.arange(np.floor(z0)-2,np.ceil(z1)+3,.5)
    q=np.stack(np.meshgrid(xs,zs),axis=-1)
    dist,ids=cKDTree(xy).query(q,k=5)
    weights=1/np.maximum(dist,.15)**2
    field=median_filter((weights*h[ids]).sum(axis=-1)/weights.sum(axis=-1),size=3)
    contours=contourpy.contour_generator(x=xs,y=zs,z=field,fill_type='OuterOffset')
    origin=np.array(poly.centroid.coords[0])
    def cross_section(region):
        rings=[]
        for part in shapely.get_parts(region):
            if part.geom_type=='Polygon':
                rings.extend(np.asarray(r.coords)[:-1]-origin for r in [part.exterior,*part.interiors])
        return mf.CrossSection(rings,mf.FillRule.EvenOdd)
    floor=baseline.bounds[0,1]-.01
    levels=[level for level in levels if level > floor+.05]
    layer=cross_section(poly)
    pieces=[layer.extrude(levels[0]-floor)]
    for lo,hi in zip(levels,levels[1:]):
        rings,offsets=contours.filled((lo+hi)/2,h.max()+1)
        polys=[]
        for pts,starts in zip(rings,offsets):
            paths=np.split(pts,starts[1:-1])
            patch=Polygon(paths[0],paths[1:]).buffer(0).simplify(.45)
            if patch.area>=2:
                polys.append(patch)
        layer=layer ^ cross_section(shapely.union_all(polys))
        if layer.is_empty():break
        pieces.append(layer.extrude(hi-lo).translate([0,0,lo-floor]))
    solid=mf.Manifold.batch_boolean(pieces,mf.OpType.Add).simplify(.005)
    if native is not None:
        from section_planes import fit_sections
        solid, sections = fit_sections(solid, native, grid, origin, floor, poly, xy, h, tile_origin, inset, shallow)
        levels = dict(levels=levels, **sections)
    data=solid.to_mesh64()
    pts=np.asarray(data.vert_properties)[:,:3]+[*origin,floor]
    return trimesh.Trimesh(pts[:,[0,2,1]],data.tri_verts[:,::-1],process=False),levels
