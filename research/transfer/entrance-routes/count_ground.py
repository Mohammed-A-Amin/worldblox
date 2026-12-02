"""Fit shared terrain posts to signed, count-derived stair profiles."""
import numpy as np
import shapely
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix, eye, vstack


def fit_posts(tiles, features, cap, buildings=()):
    points = {}
    rows, cols, weights, residuals = [], [], [], []
    for feature in features:
        count = feature.tags.get("step_count","")
        sign = {"up":1,"down":-1}.get(feature.tags.get("incline"))
        if feature.kind!="steps" or not sign or not count.isdecimal() or not 2<=int(count)<=160:
            continue
        n = int(count)
        line = feature.centerline
        centers = shapely.get_coordinates(shapely.line_interpolate_point(line,(np.arange(n)+.5)*line.length/n))
        support = []
        for xy in centers:
            for tile,terrain in tiles:
                w,z,e,s = tile.bounds
                if w<=xy[0]<=e and z<=xy[1]<=s:
                    uv = np.clip((xy-terrain.origin)/terrain.spacing,0,terrain.cells)
                    i,j = np.minimum(uv.astype(int),terrain.cells-1)
                    u,v = uv-[i,j]
                    corners = [(i+1,j,u),(i,j+1,v),(i,j,1-u-v)] if u+v<=1 else [(i+1,j,1-v),(i,j+1,1-u),(i+1,j+1,u+v-1)]
                    support.append((terrain,corners,terrain.height(xy[None,:])[0]))
                    break
        if len(support)!=n:
            continue
        baseline = np.array([entry[2] for entry in support])
        target = (baseline[0]+baseline[-1])/2 + sign*.15*(np.arange(n)-(n-1)/2)
        for (terrain,corners,_),error in zip(support,target-baseline):
            for i,j,weight in corners:
                key = tuple(np.round(terrain.origin+terrain.spacing*[i,j],5))
                cols.append(points.setdefault(key,len(points)))
                rows.append(len(residuals))
                weights.append(weight)
            residuals.append(error)
    if not points:
        return {}
    matrix = coo_matrix((weights,(rows,cols)),shape=(len(residuals),len(points))).tocsr()
    # Keep surrounding posts at their measured elevation and shrink local edits.
    active = np.ones(len(points),dtype=bool)
    if buildings:
        tree = shapely.STRtree([p for _,p,_ in buildings])
        xy = np.asarray(list(points))
        hx,hz = np.max([t.spacing for _,t in tiles],axis=0)
        # Every terrain facet incident to the post lies inside this support box.
        supports = shapely.box(xy[:,0]-hx,xy[:,1]-hz,xy[:,0]+hx,xy[:,1]+hz)
        hits,_ = tree.query(supports,predicate="intersects")
        active[hits] = False
    if not active.any():
        return {}
    solve = lsq_linear(vstack([matrix[:,active],.5*eye(active.sum())]), np.r_[residuals,np.zeros(active.sum())],
                       bounds=(-cap,cap),tol=1e-8)
    if not solve.success:
        raise ValueError(solve.message)
    return dict(zip((p for p,keep in zip(points,active) if keep),solve.x))


def post_offsets(x,z,adjustments):
    return np.array([adjustments.get(tuple(row),0.) for row in np.round(np.column_stack((x.ravel(),z.ravel())),5)]).reshape(x.shape)
