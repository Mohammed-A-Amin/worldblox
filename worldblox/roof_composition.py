"""Build coherent roof planes from a shared building composition and elevation samples."""

import numpy as np
from scipy.ndimage import binary_opening, label
import shapely
from shapely import LineString, box
from shapely.ops import split
import trimesh

from .buildings import _roof_rise
from .export import contract_edges
from .experiment import mesh_heights
from .roof_fit import roof_observation_mask
from .terrain_fit import raster_centers


PITCHED_FAMILIES = {"classical_masonry", "arched_masonry", "brick_residential", "wood_residential"}
SUPPORTED_SHAPES = {"flat", "gabled", "hipped", "skillion", "pyramidal"}


def roof_axes(polygon):
    corners = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:4]
    edges = np.diff(np.vstack((corners, corners[0])), axis=0)[:2]
    lengths = np.linalg.norm(edges, axis=1)
    return corners[0], edges/lengths[:,None], lengths


def roof_profile(polygon, tags, family, xy, elevation, fallback, *, streetscape=False):
    """Fit an eave and optional pitched rise. Return plane gradients in metric coordinates."""
    origin, axes, lengths = roof_axes(polygon)
    short = int(np.argmin(lengths))
    if tags.get("roof:orientation") == "across":
        short = 1-short
    other = 1-short
    shape = tags.get("roof:shape", "").lower()
    basis = "mapped roof shape" if shape else "shared facade family"
    if not shape:
        rectangular = polygon.area/(lengths[0]*lengths[1]) >= .82 and not polygon.interiors
        shape = "hipped" if family in PITCHED_FAMILIES and rectangular else "flat"
        house = tags.get("building") in {"house","detached","semidetached_house","terrace"}
        if (streetscape and not len(elevation) and house and rectangular
                and 4. <= min(lengths) <= 14. and max(lengths) >= 1.45*min(lengths)):
            shape, basis = "gabled", "inferred elongated residential footprint"
    if shape not in SUPPORTED_SHAPES:
        return None
    across = ((xy-origin)@axes[short]) / lengths[short]
    along = ((xy-origin)@axes[other]) / lengths[other]
    fractions = np.c_[2*across,2*(1-across)]
    gradients = [2*axes[short]/lengths[short], -2*axes[short]/lengths[short]]
    offsets = [0.,2.]
    if shape == "skillion":
        fractions = across[:,None]
        gradients = [axes[short]/lengths[short]]
        offsets = [0.]
    elif shape in {"hipped","pyramidal"}:
        hip = 1. if shape=="pyramidal" else lengths[other]/min(lengths)
        fractions = np.c_[fractions,2*along*hip,2*(1-along)*hip]
        gradients += [2*axes[other]*hip/lengths[other], -2*axes[other]*hip/lengths[other]]
        offsets += [0.,2.*hip]
    if shape=="flat":
        # The clipped central range limits the influence of rooftop equipment or vegetation.
        eave = float(np.quantile(elevation,.48)) if len(elevation) else fallback
        return shape,basis,eave,np.zeros((1,2)),np.zeros(1)

    width = lengths[short]
    explicit = _roof_rise(tags)
    rise = explicit if explicit is not None else min(3.8,max(1.15,width*.16))
    height_fraction = np.clip(fractions.min(axis=1),0,1)
    if explicit is None and len(elevation)>=45:
        low = elevation[height_fraction<.35]
        high = elevation[height_fraction>.72]
        if len(low)>=8 and len(high)>=8:
            measured = np.median(high)-np.median(low)
            common_level = np.median(elevation)
            supported_flat = np.mean(abs(elevation-common_level)<.57)>.69
            if not tags.get("roof:shape") and measured<.7 and supported_flat:
                return "flat","lidar supports a level roof",float(np.median(elevation)),np.zeros((1,2)),np.zeros(1)
            rise = float(np.clip(measured*.95,.9,min(5.,width*.26)))
    eave = float(np.median(elevation-height_fraction*rise)) if len(elevation) else fallback-rise
    g = np.asarray(gradients)*rise
    c = np.asarray(offsets)*rise - g @ origin
    return shape,basis,eave,g,c


def partition_planes(polygon, gradients, offsets):
    """Split exactly at every ridge and hip so triangles stay on their assigned plane."""
    center = np.asarray(polygon.centroid.coords[0])
    span = np.linalg.norm(np.ptp(np.asarray(polygon.exterior.coords),axis=0))*3
    regions = []
    for i,(gradient,offset) in enumerate(zip(gradients,offsets)):
        region = polygon
        for j,(other,constant) in enumerate(zip(gradients,offsets)):
            normal = gradient-other
            length = np.linalg.norm(normal)
            if i==j or length<1e-9 or region.is_empty:
                continue
            signed = center@normal + offset-constant
            on_line = center - signed*normal/length**2
            tangent = np.array([-normal[1],normal[0]])/length
            border = LineString([on_line-tangent*span,on_line+tangent*span])
            inside = []
            for piece in shapely.get_parts(region):
                for part in shapely.get_parts(split(piece,border)):
                    point = np.asarray(part.representative_point().coords[0])
                    if point@normal+offset-constant <= 1e-7:
                        inside.append(part)
            region = shapely.union_all(inside)
        snapped = shapely.set_precision(region,1e-6)
        regions.extend((part,gradient,offset) for part in shapely.get_parts(snapped) if part.area>1e-5)
    return regions


def split_wings(polygon):
    """Split an orthogonal courtyard or L-shaped footprint into substantial roof wings."""
    _,axes,_ = roof_axes(polygon)

    def box_fill(shape):
        return shape.area / shape.minimum_rotated_rectangle.area

    pieces = [polygon]
    for _ in range(3):
        best = None
        for index,piece in enumerate(pieces):
            before = box_fill(piece)
            if before >= .89 or piece.area<95:
                continue
            points = np.asarray(shapely.orient_polygons(piece).exterior.coords)[:-1]
            holes = [np.asarray(r.coords)[:-1] for r in piece.interiors]
            span = np.linalg.norm(np.ptp(points,axis=0))*2
            for location in np.vstack([points,*holes]):
                for axis in axes:
                    divider = LineString([location-span*axis,location+span*axis])
                    split_parts = list(shapely.get_parts(split(piece,divider)))
                    if len(split_parts)!=2 or min(p.area for p in split_parts)<36:
                        continue
                    after = sum(p.area*box_fill(p) for p in split_parts)/piece.area
                    gain = (after-before)*piece.area
                    if after>before+.035 and (best is None or gain>best[0]):
                        best = gain,index,split_parts
        if best is None:
            break
        _,index,split_parts = best
        pieces[index:index+1] = split_parts
    if len(pieces)<2 or min(box_fill(p) for p in pieces)<.79:
        return []
    return pieces


def conform_regions(regions):
    """Node every shared roof boundary before triangulation, including wing intersections."""
    geometry = [p for p,_,_ in regions]
    linework = shapely.union_all([p.boundary for p in geometry],grid_size=1e-6)
    cells = shapely.get_parts(shapely.polygonize(shapely.get_parts(linework)))
    tree = shapely.STRtree(geometry)
    for cell in cells:
        owners = tree.query(cell.representative_point(),predicate="within")
        if len(owners):
            _,gradient,height = regions[int(owners[0])]
            yield cell,gradient,height


def roof_terraces(polygon, xy, elevations, good, eave, cell):
    """Keep sizeable, level raised areas with a footprint supported by the lidar grid."""
    if polygon.area<260 or good.sum()<160:
        return []
    elevated = good & (elevations>eave+1.35)
    if elevated.sum() < 14:
        return []
    shape = (len(np.unique(xy[:,1])),len(np.unique(xy[:,0])))
    regions,n = label(binary_opening(elevated.reshape(shape),structure=np.ones((3,3))))
    terraces = []
    for index in range(1,n+1):
        active = regions.ravel()==index
        if active.sum() < 16 or active.sum()*cell*cell>.48*polygon.area:
            continue
        values = elevations[active]
        if np.ptp(np.quantile(values,[.12,.88]))>1.1:
            continue
        upper = float(np.median(values))
        if upper-eave > 5.2:
            continue
        bounds = shapely.union_all([box(x-cell/2,z-cell/2,x+cell/2,z+cell/2) for x,z in xy[active]])
        rectangle = bounds.minimum_rotated_rectangle
        inset = rectangle.intersection(polygon.buffer(-1.2))
        if inset.geom_type=="Polygon" and inset.area>=15 and bounds.intersection(inset).area>=.68*inset.area:
            terraces.append((inset,upper))
    terraces.sort(key=lambda item:-item[0].area)
    kept = []
    for shape,z in terraces:
        if all(other.distance(shape)>.35 for other,_ in kept):
            kept.append((shape,z))
    return kept[:4]


def level_wings(polygon, xy, heights, foundation, cell):
    """Fit a few broad roof levels where coherent returns extend to the perimeter."""
    center, axes, lengths = roof_axes(polygon)
    coordinates = (xy-center)@axes.T
    sections = [(polygon,np.arange(len(xy)),float(np.median(heights)))]
    for _ in range(5):
        best = None
        for index,(piece,ids,old) in enumerate(sections):
            if len(ids)<90:
                continue
            values = heights[ids]
            error = np.minimum(abs(values-old),5.).sum()
            for dimension,axis in enumerate(axes):
                positions = coordinates[ids,dimension]
                start,end = np.quantile(positions,[.18,.82])
                for cut in np.arange(start,end,max(2.,2*cell)):
                    lower = positions<cut
                    if min(lower.sum(),len(ids)-lower.sum())<35:
                        continue
                    levels = [float(np.median(values[side])) for side in (lower,~lower)]
                    if abs(levels[0]-levels[1])<1.25 or min(levels)<foundation+2.15:
                        continue
                    future = sum(np.minimum(abs(values[side]-level),5.).sum()
                                 for side,level in zip((lower,~lower),levels))
                    gain = error-future
                    if gain<max(15.,.16*error) or best is not None and gain<=best[0]:
                        continue
                    middle = center+axis*cut
                    across = axes[1-dimension]*max(lengths)*2
                    parts = list(shapely.get_parts(split(piece,LineString([middle-across,middle+across]))))
                    if len(parts)!=2 or min(p.area for p in parts)<28:
                        continue
                    parts.sort(key=lambda p: (np.asarray(p.representative_point().coords[0])-center)@axis)
                    best = gain,index,[(p,ids[side],level) for p,side,level in zip(parts,(lower,~lower),levels)]
        if best is None:
            break
        _,index,parts = best
        sections[index:index+1] = parts
    return [(piece,np.zeros(2),height) for piece,_,height in sections] if len(sections)>1 else []


def make_roof_shell(regions, foundation):
    """Close a planar tile arrangement with matching ground, perimeter and step walls."""
    vertices,vertex_columns,faces,edges = [],{},[],{}

    def vertex(x,z,y):
        key = tuple(np.round([x,z],6))
        column = vertex_columns.setdefault(key,[])
        # Two evaluations of a snapped ridge can differ in altitude by a few microns.
        # Weld them before creating vertical faces that would collapse in the float32 export.
        for index in column:
            if abs(vertices[index][1]-y)<.0002:
                return index
        index = len(vertices)
        column.append(index)
        vertices.append((key[0],float(y),key[1]))
        return index

    for polygon,gradient,offset in conform_regions(regions):
        for piece in shapely.get_parts(shapely.constrained_delaunay_triangles(polygon)):
            points = np.asarray(piece.exterior.coords)[:3]
            if shapely.is_ccw(piece.exterior):
                points = points[::-1]
            top = [vertex(x,z, y) for (x,z),y in zip(points,points@gradient+offset)]
            low = [vertex(x,z,foundation) for x,z in points]
            faces.extend([top,low[::-1]])
            for i,j in ((0,1),(1,2),(2,0)):
                key = tuple(sorted((low[i],low[j])))
                rim = (top[i],top[j]) if low[i]<low[j] else (top[j],top[i])
                edges.setdefault(key,[]).append(rim)
    for (a,b),rims in edges.items():
        if len(rims)==1:
            opposite = (a,b)
        elif len(rims)==2:
            opposite = rims[1]
        else:
            return None
        c,d = rims[0]
        e,f = opposite
        if c==e and d==f:
            continue

        def edge_column(base, start, end):
            height = [vertices[start][1],vertices[end][1]]
            column = vertex_columns[vertices[base][0],vertices[base][2]]
            points = [i for i in column if min(height)<=vertices[i][1]<=max(height)]
            return sorted(points,key=lambda i:vertices[i][1],reverse=height[0]>height[1])

        left = edge_column(a,c,e)
        right = edge_column(b,d,f)
        # Fan across each endpoint column so a neighboring wall can meet at any roof level.
        if len(left)>1 and len(right)>1:
            if (vertices[c][1]-vertices[e][1])*(vertices[d][1]-vertices[f][1])<0:
                return None
        faces.extend((i,d,j) for i,j in zip(left,left[1:]))
        faces.extend((e,i,j) for i,j in zip(right,right[1:]))
    if not faces:
        return None
    # Wing intersections can leave micron-long edges that collapse when Studio stores
    # tile coordinates as float32. Contract only connected slivers before coloring.
    result = trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    short_edges = result.edges_unique[result.edges_unique_length < .0001]
    if len(short_edges):
        vertices, faces = contract_edges(result.vertices, result.faces, short_edges)
        result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    result.fix_normals(multibody=True)
    if result.is_volume and result.nondegenerate_faces(height=1e-7).all():
        return result
    return None


def compose_roof(mesh, polygon, tags, survey, family, *, stale=False, streetscape=False):
    """Generate a roof from building style while locking the plan and foundation."""
    foundation = mesh.bounds[0,1]
    fallback = float(np.median(mesh.vertices[mesh.vertices[:,1]>foundation+1.4,1]))
    tower = tags.get("man_made")=="tower" or tags.get("building:part") in {"tower","spire"}
    if (tower or not np.isfinite(fallback) or polygon.area<22
            or tags.get("roof:shape", "") not in SUPPORTED_SHAPES|{""}):
        return mesh,{"status":"retained specialized roof"}
    cell = max(1.,np.sqrt(polygon.area/4500))
    xy = raster_centers(polygon.bounds,cell,(.5,.5))
    measured = survey.surface(*xy.T)
    support = roof_observation_mask(survey,xy)
    mask = shapely.contains_xy(polygon.buffer(-.6),*xy.T)
    mask = mask & np.isfinite(measured) & (measured>survey.ground(*xy.T)+2.)
    if support is not None:
        mask &= support
    if stale:
        mask = np.zeros(len(xy),dtype=bool)
    indices = np.arange(len(xy))
    held = mask & (indices%5==1) if mask.sum()>=110 else np.zeros(len(xy),dtype=bool)
    train = mask & ~held
    fit = roof_profile(polygon,tags,family,xy[train],measured[train],fallback,streetscape=streetscape)
    if fit is None:
        return mesh,{"status":"retained specialized roof"}
    shape,basis,eave,gradients,offsets = fit
    eave = max(foundation+2.15,eave)
    parts = partition_planes(polygon,gradients,offsets+eave)
    heights = []
    if (shape=="flat" and not stale and family in {"classical_masonry","arched_masonry"}
            and not tags.get("roof:shape")):
        wings = split_wings(polygon)
        if wings:
            wing_fits = []
            for wing in wings:
                local = train & shapely.contains_xy(wing,*xy.T)
                _,_,wing_eave,grad,off = roof_profile(wing,{**tags,"roof:shape":"hipped"},family,
                                                       xy[local],measured[local],eave+1.5)
                wing_fits.append((wing,wing_eave,grad,off))
            wing_eave = float(np.average([e for _,e,_,_ in wing_fits],weights=[w.area for w,_,_,_ in wing_fits]))
            wing_eave = max(foundation+2.15,wing_eave)
            wing_parts = [part for wing,_,grad,off in wing_fits for part in partition_planes(wing,grad,off+wing_eave)]
            wing_candidate = make_roof_shell(wing_parts,foundation)
            if wing_candidate is not None:
                parts,eave,shape,basis = wing_parts,wing_eave,"hipped wings","facade family and footprint wings"
    if shape=="flat" and not stale:
        terraces = roof_terraces(polygon,xy,measured,mask,eave,cell)
        if terraces:
            remaining = polygon.difference(shapely.union_all([p for p,_ in terraces]))
            parts = [(p,gradients[0],eave) for p in shapely.get_parts(remaining)]
            parts += [(p,gradients[0],z) for p,z in terraces]
            heights = [z for _,z in terraces]
    candidate = make_roof_shell(parts,foundation)
    if shape=="flat" and held.any() and not tags.get("roof:shape"):
        levels = level_wings(polygon,xy[train],measured[train],foundation,cell)
        stepped = make_roof_shell(levels,foundation) if levels else None
        if stepped is not None and candidate is not None:
            truth = measured[held]
            errors = [abs(mesh_heights(model,xy[held])-truth) for model in (candidate,stepped)]
            common = np.isfinite(errors).all(axis=0)
            if common.mean()>.99 and np.quantile(errors[1][common],.9)+.25<np.quantile(errors[0][common],.9):
                candidate,parts,shape,basis = stepped,levels,"stepped flat","lidar-supported roof levels"
                eave = min(z for _,_,z in levels)
                heights = sorted({round(float(z),3) for _,_,z in levels if z>eave+.5})
    if candidate is None:
        return mesh,{"status":"retained complex shell"}
    colors = mesh.visual.face_colors
    walls = np.flatnonzero(abs(mesh.face_normals[:,1])<.1)
    original = colors[walls[0]] if len(walls) else colors[0]
    peak = colors[np.argmax(mesh.face_normals[:,1])]
    candidate.visual.face_colors = np.where((candidate.face_normals[:,1]>1e-8)[:,None],peak,original)
    evidence = "pre-construction survey excluded" if stale else basis
    return candidate,dict(status="selected",shape=shape,eave_m=float(eave),roof_range_m=[float(eave),float(max(eave,candidate.bounds[1,1]))],
                          basis=evidence,facade_family=family,roof_planes=len(parts),terrace_elevations_m=heights,
                          supporting_lidar_cells=int(mask.sum()))
