"""Reconstruct open mapped football stadiums from plans and lidar elevations."""

from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d
from shapely import LineString, Point, Polygon, box
import trimesh

from worldblox.experiment import mesh_heights


CONCRETE = (164, 157, 144)
STONE = (191, 178, 152)
TRIM = (212, 198, 170)
SHADOW = (91, 83, 71)
STEEL = (97, 106, 111)
BENCH = (147, 157, 157)
TURF = (78, 122, 70)
PAINT = (228, 225, 204)
AISLE_ANGLE = .023


def ray_bounds(center, angles, footprint):
    """Intersect the mapped inner and outer edges, retaining actual corners."""
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    limit = 3 * np.linalg.norm(np.ptp(np.asarray(footprint.exterior.coords), axis=0))
    rings = []
    for ring in (footprint.interiors[0], footprint.exterior):
        points = shapely.intersection(
            shapely.linestrings(np.stack((np.broadcast_to(center, directions.shape),
                                          center + limit * directions), axis=1)),
            shapely.LineString(ring.coords),
        )
        branching = sum(p.geom_type=="MultiPoint" for p in points)
        if branching > max(3, len(angles)*.035) or any(
                p.geom_type not in {"Point","MultiPoint"} for p in points):
            return None
        nearest = [min(shapely.get_coordinates(p), key=lambda xy: np.linalg.norm(xy-center))
                   for p in points]
        rings.append(np.asarray(nearest))
    if np.min(np.linalg.norm(rings[1] - rings[0], axis=1)) < 6:
        return None
    return rings


@dataclass
class Bowl:
    center: np.ndarray
    angles: np.ndarray
    inner: np.ndarray
    outer: np.ndarray
    fractions: np.ndarray
    heights: np.ndarray
    base: float

    def plan(self, fractions):
        return self.inner[None, :, :] + np.asarray(fractions)[:, None, None] * (self.outer - self.inner)

    def surface(self, fractions):
        fields = np.array([np.interp(fractions, self.fractions, h) for h in self.heights.T])
        return fields.T

    def height_at(self, points):
        offsets = points - self.center
        azimuth = np.arctan2(offsets[:, 1], offsets[:, 0]) % (2 * np.pi)
        r1, r2 = [np.interp(azimuth, self.angles, np.linalg.norm(ring - self.center, axis=1),
                             period=2 * np.pi) for ring in (self.inner, self.outer)]
        fraction = np.clip((np.linalg.norm(offsets, axis=1) - r1) / (r2 - r1), 0, 1)
        levels = np.column_stack([np.interp(azimuth, self.angles, h, period=2 * np.pi)
                                  for h in self.heights])
        return np.array([np.interp(f, self.fractions, h) for f, h in zip(fraction, levels)])


def fit_bowl(footprint, field, survey):
    center = np.asarray(field.centroid.coords[0])
    if not Polygon(footprint.interiors[0]).covers(field) or not footprint.is_valid:
        return None
    angles = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    ray_hits = ray_bounds(center, angles, footprint)
    if ray_hits is None:
        return None
    inner, outer = ray_hits
    controls = np.array([.08, .23, .40, .57, .73, .85])
    deltas = outer - inner
    # Never fit the press volume sitting above the outermost part of the seating bowl.
    stations = inner[None, None, :, :] + (controls[:, None] + np.array([-.015, 0, .015]))[:, :, None, None] * deltas
    values = survey.surface(stations[..., 0], stations[..., 1])
    basepts = np.asarray(field.exterior.coords)
    field_lines = shapely.linestrings(np.stack((np.broadcast_to(center, basepts.shape), basepts), axis=1))
    sampled = shapely.get_coordinates(shapely.line_interpolate_point(field_lines, .58, normalized=True))
    base = float(np.nanmedian(survey.ground(*sampled.T)))
    if not np.isfinite(base):
        return None
    keep = np.isfinite(values) & (values >= base + .4) & (values <= base + 38)
    readings = np.where(keep, values, np.nan).transpose(0, 2, 1)
    neighborhoods = np.stack([np.roll(readings, n, axis=1) for n in (-2, -1, 0, 1, 2)])
    valid_angles = np.any(np.isfinite(neighborhoods), axis=(0, 3))
    if np.min(valid_angles.mean(axis=1)) < .7:
        return None
    envelope = np.empty((len(controls), len(angles)))
    for n, accepted in enumerate(valid_angles):
        med = np.nanmedian(neighborhoods[:, n, accepted], axis=(0, 2))
        envelope[n] = np.interp(angles, angles[accepted], med, period=2 * np.pi)
    envelope = gaussian_filter1d(envelope, sigma=.92, axis=1, mode="wrap")
    # Reject eddies from trees, the press box and openings. Limit each fitted rise by run.
    widths = np.linalg.norm(deltas, axis=1)
    for j in range(1, len(controls)):
        run = widths * (controls[j] - controls[j-1])
        envelope[j] = envelope[j-1] + np.clip(envelope[j] - envelope[j-1], .24 * run, .59 * run)
    gradient0 = (envelope[1] - envelope[0]) / (controls[1] - controls[0])
    gradient1 = (envelope[-1] - envelope[-2]) / (controls[-1] - controls[-2])
    envelope = np.vstack((np.maximum(base + .8, envelope[0] - controls[0] * gradient0),
                          envelope, envelope[-1] + (1 - controls[-1]) * gradient1))

    # Include exactly the angles of mapped plan vertices in the emitted boundary.
    corners = np.vstack((footprint.exterior.coords[:-1], footprint.interiors[0].coords[:-1])) - center
    corners = np.arctan2(corners[:, 1], corners[:, 0]) % (2 * np.pi)
    aisle_starts = np.arange(1,25)*np.pi/12-AISLE_ANGLE
    full = np.unique(np.around(np.r_[angles, corners, aisle_starts, (corners-.00002)%(2*np.pi),
                                    (corners+.00002)%(2*np.pi)], 12))
    outlines = ray_bounds(center, full, footprint)
    if outlines is None:
        return None
    heights = np.array([np.interp(full, angles, row, period=2 * np.pi) for row in envelope])
    return Bowl(center, full, *outlines, np.r_[0, controls, 1], heights, base)


def color_mesh(vertices, faces, color):
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual.vertex_colors = [*color, 255]
    return mesh


def quad_geometry(quads, color):
    quads = np.asarray(quads)
    if not len(quads):
        return None
    indices = np.arange(len(quads) * 4).reshape(-1, 4)
    return color_mesh(quads.reshape(-1, 3),
                      np.vstack((indices[:, [0, 1, 2]], indices[:, [0, 2, 3]])), color)


def coordinates(xy, height):
    return np.stack((xy[..., 0], np.broadcast_to(height, xy.shape[:-1]), xy[..., 1]), axis=-1)


def closed_section(nodes, color):
    """Connect radial sections and close their planar end caps."""
    count, width, _ = nodes.shape
    index = np.arange(count * width).reshape(count, width)
    strips = np.stack((index[:-1], index[1:], np.roll(index[1:], -1, axis=1),
                       np.roll(index[:-1], -1, axis=1)), axis=-1).reshape(-1, 4)
    faces = [strips[:, [0, 1, 2]], strips[:, [0, 2, 3]]]
    for end in (0, count-1):
        curve = nodes[end]
        end_points = curve[:, [0, 2]]
        delta = end_points[np.argmax(np.linalg.norm(end_points-end_points[0], axis=1))] - end_points[0]
        projection = np.column_stack(((end_points-end_points[0]) @ (delta/np.linalg.norm(delta)),
                                      curve[:, 1]))
        rounded = projection.round(9)
        cap = Polygon(rounded)
        lookup = {tuple(p): i for i, p in enumerate(rounded)}
        tri = [[index[end, lookup[tuple(p)]] for p in face.exterior.coords[:3]]
               for face in shapely.get_parts(shapely.constrained_delaunay_triangles(cap))]
        faces.append(np.asarray(tri))
    mesh = color_mesh(nodes.reshape(-1, 3), np.vstack(faces), color)
    mesh.fix_normals()
    if not mesh.is_watertight:
        raise ValueError("An inferred stadium seating sector is not a closed solid")
    return mesh


def bowl_meshes(bowl, survey):
    """Use short closed seating sectors so Studio collision can keep the field clear."""
    width = np.median(np.linalg.norm(bowl.outer - bowl.inner, axis=1))
    rows = int(np.clip(np.round(width / 1.03), 18, 54))
    bands = np.linspace(.021, .93, rows + 1)
    # Regular blocks with narrower stair aisles in between. Row/aisle placement is inferred.
    edges = np.r_[bowl.angles, np.round(2*np.pi,12)]
    endpoints = np.searchsorted(edges, np.round(np.arange(25)*np.pi/12,12))
    stair_starts = np.searchsorted(edges,np.round(np.arange(1,25)*np.pi/12-AISLE_ANGLE,12))
    fullxy = np.concatenate((bowl.inner, bowl.inner[:1]))
    rimxy = np.concatenate((bowl.outer, bowl.outer[:1]))
    grade = survey.ground(*rimxy.T) - .45
    bottom = np.minimum(grade, bowl.base - 1.0)
    heights = np.column_stack((bowl.heights, bowl.heights[:, 0]))
    stages, samples = [], []
    for j, (start, aisle, stop) in enumerate(zip(endpoints[:-1], stair_starts, endpoints[1:])):
        for is_aisle, sl in ((False, slice(start, aisle+1)), (True, slice(aisle, stop+1))):
            if len(fullxy[sl]) < 2:
                continue
            inner, outer = fullxy[sl], rimxy[sl]
            radii = bands if not is_aisle else np.linspace(bands[0], bands[-1], 2*rows+1)
            ends = np.r_[0., np.repeat(radii, 2)[1:-1], 1., 1., 0.]
            fractions = np.r_[0., np.repeat((radii[1:] + radii[:-1]) / 2, 2), 1.]
            eta = heights[:, sl]
            yy = np.column_stack([np.interp(fractions, bowl.fractions, h) for h in eta.T])
            widthwise = np.r_[ends[:-2]]
            # The first row begins on the inner retaining wall, leaving the entire mapped hole open.
            xyz = coordinates(inner[None, :, :] + widthwise[:, None, None]*(outer-inner), yy)
            xyz = np.concatenate((xyz, coordinates(outer, bottom[sl])[None,:,:],
                                  coordinates(inner, np.full(len(inner), bowl.base-1.0))[None,:,:]))
            mesh = closed_section(xyz.transpose(1, 0, 2), CONCRETE if not is_aisle else (153, 148, 139))
            stages.append((f"{'aisle' if is_aisle else 'seats'}-{j:02}", mesh))
            if is_aisle:
                continue
            for f0, f1 in zip(radii[:-1], radii[1:]):
                left = inner + (f0*.22+f1*.78)*(outer-inner)
                right = inner + (f0*.08+f1*.92)*(outer-inner)
                high = np.array([np.interp((f0+f1)/2, bowl.fractions, h) for h in eta.T]) + .22
                top_left, top_right = coordinates(left, high), coordinates(right, high)
                lower_left = top_left - [0, .105, 0]
                samples.extend(np.stack((top_left[:-1], top_left[1:], top_right[1:], top_right[:-1]), axis=1))
                samples.extend(np.stack((lower_left[:-1], lower_left[1:], top_left[1:], top_left[:-1]), axis=1))
    return stages, quad_geometry(samples, BENCH), rows


def slab(polygon, low, high, color):
    tri = shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
    xyz = np.array([np.asarray(p.exterior.coords)[:3] for p in tri])
    xy, lookup = np.unique(np.round(xyz.reshape(-1, 2), 10), axis=0, return_inverse=True)
    faces = lookup.reshape(-1, 3)
    edges = np.stack((faces, np.roll(faces, 1, axis=1)), axis=-1).reshape(-1, 2)
    _, index, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True,
                                 return_counts=True)
    a, b = edges[index[counts==1]].T
    n = len(xy)
    mesh = color_mesh(np.vstack((coordinates(xy, high), coordinates(xy, low))),
                      np.vstack((faces, faces[:, ::-1]+n, np.column_stack((a,b,b+n)),
                                 np.column_stack((a,b+n,a+n)))), color)
    mesh.fix_normals()
    return mesh


def field_meshes(field, bowl, terrain_top):
    """Fit unbranded American-football yard lines in the mapped pitch polygon."""
    vertices = np.asarray(field.minimum_rotated_rectangle.exterior.coords[:4])
    edges = np.roll(vertices, -1, axis=0) - vertices
    axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    length = np.linalg.norm(axis)
    axis = axis / length
    across = np.array([-axis[1], axis[0]])
    center = np.asarray(field.centroid.coords[0])
    limits = np.asarray(field.exterior.coords) - center
    width = np.ptp(limits @ across)
    # A minority of native pitch samples can include players or markings. Keep the turf at its surveyed grade.
    high = max(bowl.base, terrain_top) + .05
    groups = [("pitch", slab(field, high - .39, high, TURF))]
    stripe_length = min(length-.8, 109.728)
    playing = stripe_length * 5/6
    field_width = min(width-.36, 48.768)
    if not (88 < length < 138 and 38 < width < 62):
        return groups, 0
    basis = [[axis[0], across[0], axis[1], across[1], *center]]

    def stripe(stations):
        marks = []
        for raw in stations:
            polygon = shapely.affinity.affine_transform(box(*raw), basis[0]).intersection(field)
            if polygon.geom_type == "Polygon" and polygon.area>.008:
                marks.append(slab(polygon, high + .006, high + .016, PAINT))
        return marks

    spread = field_width / 2
    edge = stripe_length / 2
    yard = [(s-.055,-spread,s+.055,spread) for s in np.linspace(-playing/2, playing/2, 21)]
    bounds = [(-edge, -spread-.09, edge, -spread+.09), (-edge,spread-.09,edge,spread+.09),
              (-edge-.09,-spread,-edge+.09,spread), (edge-.09,-spread,edge+.09,spread)]
    marks = stripe(bounds + yard)
    for d in (-.145*field_width, .145*field_width):
        marks.extend(stripe([(s-.041,d-.30,s+.041,d+.30)
                             for s in np.linspace(-playing/2, playing/2, 101)[1:-1]]))
    groups.append(("yardlines", trimesh.util.concatenate(marks)))
    posts = []
    for end in (-1,1):
        pole = center+end*(edge-.40)*axis
        left,right = pole-2.82*across,pole+2.82*across
        beam = high+3.05
        for start,a,end_point,b in (
            (pole,high,pole,beam),(left,beam,right,beam),
            (left,beam,left,beam+5.4),(right,beam,right,beam+5.4)
        ):
            mesh = trimesh.creation.cylinder(radius=.067,segment=coordinates(np.array([start,end_point]),[a,b]),
                                              sections=8)
            mesh.visual.vertex_colors = (221,191,64,255)
            posts.append(mesh)
    groups.append(("goalposts",trimesh.util.concatenate(posts)))
    return groups, len(yard)


def facade_bands(footprint, bowl, survey):
    """Infer recessed arches and cornice rhythm on the exposed retaining wall."""
    exterior = np.asarray(footprint.exterior.coords)
    points = exposure = 0
    arch_quads, trim, glazing = [], [], []
    for a,b in zip(exterior[:-1], exterior[1:]):
        delta = b-a
        length = np.linalg.norm(delta)
        if length < 2.5:
            continue
        axis = delta / length
        normal = (a+b)/2-bowl.center
        outward = np.array([axis[1], -axis[0]])
        if outward @ normal < 0:
            outward *= -1
        bays = max(1, round(length/5.7))
        pitch = length/bays
        for mid in np.linspace(pitch/2, length-pitch/2, bays):
            span = min(.60*pitch, 3.6)
            pos = a + mid*axis
            grade = float(survey.ground(*(pos+.65*outward)))
            rim = bowl.height_at(pos.reshape(1,2))[0]
            arch_cap = min(grade+8.0, rim-1.3)
            clearance = arch_cap-grade
            if clearance < 2.7:
                continue
            radius = min(span/2, clearance*.31)
            foot = min(grade+1.06, arch_cap-radius-.8)
            spring = arch_cap-radius
            theta = np.linspace(0,np.pi,11)
            profile = np.vstack(([-radius,foot],[radius,foot],
                                 np.column_stack((radius*np.cos(theta),spring+radius*np.sin(theta)))))
            outer = np.vstack(([-radius-.19,foot-.19],[radius+.19,foot-.19],
                               np.column_stack(((radius+.19)*np.cos(theta),spring+(radius+.19)*np.sin(theta)))))

            def place(points, depth):
                return coordinates(pos + points[:, :1]*axis + depth*outward, points[:, 1])

            inside_front, inside_back = place(profile, .11), place(profile, .018)
            surround = place(outer,.11)
            for j in range(len(profile)):
                k=(j+1)%len(profile)
                arch_quads.append((inside_back[j],inside_back[k],inside_front[k],inside_front[j]))
                trim.append((inside_front[j],inside_front[k],surround[k],surround[j]))
            inside = Polygon(profile)
            for tt in shapely.get_parts(shapely.constrained_delaunay_triangles(inside)):
                v = place(np.asarray(tt.exterior.coords[:3]), .018)
                normal = np.cross(v[1]-v[0],v[2]-v[0])[[0,2]]
                glazing.append(v if normal@outward>0 else v[::-1])
            points+=1
        ar = np.linspace(0,length,max(2, int(np.ceil(length/3.0))+1))
        plan = a+ar[:,None]*axis
        h = bowl.height_at(plan)-.24
        base = coordinates(plan + .30*outward,h-.42)
        polished = coordinates(plan + .30*outward,h)
        lip = coordinates(plan - .14*outward,h)
        exposure += int(np.any(h-survey.ground(*plan.T)>.55))
        trim.extend(np.stack((base[:-1],base[1:],polished[1:],polished[:-1]),axis=1))
        trim.extend(np.stack((polished[:-1],polished[1:],lip[1:],lip[:-1]),axis=1))
    groups = []
    for name, quads, color in (("arch-returns",arch_quads,STONE),("masonry-bands",trim,TRIM)):
        mesh = quad_geometry(quads, color)
        if mesh is not None:
            groups.append((name,mesh))
    if glazing:
        xyz = np.asarray(glazing).reshape(-1,3)
        groups.append(("arch-recess", color_mesh(xyz, np.arange(len(xyz)).reshape(-1,3), SHADOW)))
    for _,mesh in groups:
        # Double-surface relief needs to read equally in the local mesh preview and in glTF.
        mesh.faces = np.vstack((mesh.faces, mesh.faces[:,::-1]))
        # Duplicating the reverse face with its own vertices avoids averaged zero normals in Studio.
        corners = mesh.triangles.reshape(-1,3)
        color = mesh.visual.vertex_colors[0]
        mesh.vertices = corners
        mesh.faces = np.arange(len(corners)).reshape(-1,3)
        mesh.visual.vertex_colors = color
    return groups,points,exposure


def press_box(footprint, raw_mesh, bowl, survey, surrounds):
    roof = float(raw_mesh.bounds[1,1])
    if roof - bowl.base < 11.0:
        return None
    terrace = float(np.max(bowl.height_at(np.asarray(footprint.exterior.coords))))
    under = min(roof - 4.5, max(roof - 6.5, terrace + 2.5))
    groups = [("press-roof",slab(footprint,roof-.49,roof, (167,167,151))),
              ("press-floor",slab(footprint,under,under+.36,STEEL))]
    corners = np.asarray(shapely.orient_polygons(footprint).exterior.coords)
    glass, structure = [], []
    for a,b in zip(corners[:-1],corners[1:]):
        edge=b-a
        length=np.linalg.norm(edge)
        if length<.17:
            continue
        axis=edge/length
        out=np.array([axis[1], -axis[0]])
        # On a CCW polygon in plan this winding faces out from the glass band.
        def face(x0,x1,y0,y1,d):
            xy=np.array([a+x0*axis+d*out,a+x1*axis+d*out])
            return np.array([*coordinates(xy,[y0,y0]),*coordinates(xy[::-1],[y1,y1])])

        glass.append(face(0,length,under+.37,roof-.48,-.020))
        structure.extend((face(0,length,under+.32,under+.71,.009),
                          face(0,length,roof-.76,roof-.44,.009),
                          face(0,length,(under+roof)/2-.08,(under+roof)/2+.10,.016)))
        bays=max(1,round(length/2.7))
        for pitch in np.linspace(0,length,bays,endpoint=False):
            structure.append(face(pitch,min(length,pitch+.073),under+.35,roof-.46,.026))
    for name, quads, color in (("press-glazing",glass,(61,83,91)),("press-mullions",structure,STEEL)):
        wall = quad_geometry(quads, color)
        if wall is not None:
            xn = wall.vertices.astype(float)
            out = np.stack((wall.faces,wall.faces[:,::-1])).reshape(-1,3)
            faces = xn[out].reshape(-1,3)
            groups.append((name,color_mesh(faces,np.arange(len(faces)).reshape(-1,3),color)))
    inset=footprint.buffer(-.52,join_style="mitre")
    if inset.geom_type != "Polygon" or inset.area<1:
        return groups
    rectangle=np.asarray(inset.minimum_rotated_rectangle.exterior.coords)
    differences=np.diff(rectangle,axis=0)
    direction=differences[np.argmax(np.linalg.norm(differences,axis=1))]
    direction/=np.linalg.norm(direction)
    cross=np.array([direction[1],-direction[0]])
    center=np.asarray(inset.centroid.coords[0])
    extent=(rectangle-center)@direction
    span=np.ptp(extent)
    width=np.ptp((rectangle-center)@cross)
    supports=[]
    count=max(3,round(span/9))
    for fraction in (np.arange(count)+.5)/count:
        at=center+(extent.min()+span*fraction)*direction
        section=inset.intersection(LineString([at-width*cross,at+width*cross]))
        if section.is_empty or section.length<1.2:
            continue
        segments=[part for part in shapely.get_parts(section) if part.geom_type=="LineString"]
        longest=max(segments,key=lambda part:part.length,default=None)
        if longest is None:
            continue
        for ratio in ((.35,.65) if longest.length>7 else (.5,)):
            p=np.asarray(longest.interpolate(ratio,normalized=True).coords[0])
            square=box(p[0]-.56,p[1]-.56,p[0]+.56,p[1]+.56).intersection(inset)
            if square.geom_type!="Polygon" or square.area<.25:
                continue
            low=(bowl.height_at(p.reshape(1,2))[0]-.35 if surrounds.covers(Point(p))
                 else float(survey.ground(*p))-.35)
            if low<under-.10:
                supports.append(slab(square,low,under+.05,STONE))
    if supports:
        groups.append(("press-supports",trimesh.util.concatenate(supports)))
    return groups


def _stadium_nodes(scene, fid):
    token = f"_{fid}_"
    return [node for node in scene.graph.nodes_geometry
            if token in node and node.endswith("_building")]


def _world_parts(scene, nodes, origin):
    out=[]
    for node in nodes:
        matrix,key=scene.graph[node]
        mesh=scene.geometry[key].copy()
        mesh.apply_transform(matrix)
        mesh.apply_translation(origin)
        out.append(mesh)
    return trimesh.util.concatenate(out)


def _lower_hidden_ground(scene, footprint, bowl, origin):
    changes = {}
    shape = Polygon(bowl.outer, [bowl.inner]).intersection(footprint).buffer(-.27)
    for node in list(scene.graph.nodes_geometry):
        if not node.endswith("_ground"):
            continue
        matrix,key=scene.graph[node]
        mesh=scene.geometry[key]
        world=trimesh.transform_points(mesh.vertices,matrix) + origin
        xy=world[:,[0,2]]
        # Sample with a millimetre of consistency across independently exported tile seams.
        rounded=np.round(xy,3)
        inside=np.flatnonzero(shapely.contains_xy(shape,*rounded.T))
        if not len(inside):
            continue
        cut=bowl.height_at(rounded[inside])-.41
        delta=np.maximum(0, world[inside,1]-cut)
        active=delta>.004
        if not np.any(active):
            continue
        revised=mesh.copy()
        world[inside[active],1]=cut[active]
        verts=trimesh.transform_points(world-origin,np.linalg.inv(matrix))
        revised.vertices = verts
        scene.geometry[key] = revised
        changes[node] = {"vertices":int(active.sum()), "max_lowered_m":float(delta.max())}
    return changes


def _grade_bowl(bowl, roof, before, survey):
    n=120
    test_angles=np.arange(n)*2*np.pi/n+np.pi/n
    a=np.column_stack([np.interp(test_angles,bowl.angles,q,period=2*np.pi) for q in bowl.inner.T])
    b=np.column_stack([np.interp(test_angles,bowl.angles,q,period=2*np.pi) for q in bowl.outer.T])
    fractions=np.array([.115,.185,.275,.365,.455,.545,.635,.725,.815])
    xy=(a[None,:,:]+fractions[:,None,None]*(b-a)).reshape(-1,2)
    z=survey.reference_surface(*xy.T)
    independent=np.isfinite(z)&(z>bowl.base+.35)
    if independent.sum() < 200:
        z=survey.surface(*xy.T)
        independent=np.isfinite(z)&(z>bowl.base+.35)
        source="withheld azimuths from fitting survey"
    else:
        source="independent earlier lidar surface; excludes unsupported field-level returns"
    # Missing earlier coverage underneath the newer press box should not mask seat errors elsewhere.
    independent &= z < bowl.base + 29.0
    error={}
    for name, mesh in (("previous",before),("refined",roof)):
        zi=mesh_heights(mesh,xy)
        ok=independent&np.isfinite(zi)
        errors=np.abs(zi[ok]-z[ok])
        error[name]={"hit_count":int(ok.sum()), "mae_m":float(errors.mean()),
                     "p90_m":float(np.percentile(errors,90))}
    return {"source":source,"eligible_samples":int(independent.sum()),**error}


def refine_stadiums(scene, features, scenery, survey, origin):
    """Replace only enclosed mapped stadium footprints enclosing a mapped football pitch."""
    output={"features":[],"walkable_nodes":[],"audit":[]}
    fields=[x for x in scenery.features if x.tags.get("leisure")=="pitch"
            and x.tags.get("sport")=="american_football" and x.geometry.geom_type=="Polygon"]
    for fid,footprint,tags in features:
        if tags.get("building")!="stadium" or footprint.geom_type!="Polygon" or len(footprint.interiors)!=1:
            continue
        hole=Polygon(footprint.interiors[0])
        field=next((x for x in fields if hole.covers(x.geometry)),None)
        original=_stadium_nodes(scene,fid)
        if field is None or not original:
            continue
        bowl=fit_bowl(footprint,field.geometry,survey)
        if bowl is None:
            continue
        before=_world_parts(scene,original,origin)
        seats, benches, row_count=bowl_meshes(bowl,survey)
        top=trimesh.util.concatenate([m for name,m in seats])
        audit=_grade_bowl(bowl,top,before,survey)
        # Leave the generic stadium untouched where the plans and survey do not support the bowl.
        old,new=audit["previous"],audit["refined"]
        if new["hit_count"]<old["hit_count"] or new["mae_m"]>old["mae_m"]*.95:
            continue
        children=[]
        for child_id,child,meta in features:
            if meta.get("building")!="stadium" or meta.get("building:part") in (None,"no"):
                continue
            shared = footprint.buffer(.35).intersection(child.boundary).length
            if (footprint.intersection(child).area < child.area*.25 and
                    shared < child.length*.19):
                continue
            child_original=_stadium_nodes(scene,child_id)
            if child_original and child.geom_type=="Polygon":
                result=press_box(child,_world_parts(scene,child_original,origin),bowl,survey,footprint)
                if result:
                    children.append((child_id,child_original,result))
        # Keep turf above the actual existing draped ground, without extending the OSM pitch line.
        bounds=np.asarray(field.geometry.bounds)
        lattice=np.array(np.meshgrid(np.linspace(bounds[0],bounds[2],25),
                                      np.linspace(bounds[1],bounds[3],25))).reshape(2,-1).T
        lattice=lattice[shapely.contains_xy(field.geometry,*lattice.T)]
        ground=survey.ground(*lattice.T)
        field_pieces,lines=field_meshes(field.geometry,bowl,float(np.nanpercentile(ground,96))+.10)
        details,arches,elevations=facade_bands(footprint,bowl,survey)
        allpieces=seats+[("bench-ribbons",benches)]+field_pieces+details
        for child_id,child_original,press in children:
            original.extend(child_original)
            output["features"].append(child_id)
            allpieces.extend(press)
        tile=original[0][:7]
        changes=_lower_hidden_ground(scene,footprint,bowl,origin)
        for node in original:
            matrix,key=scene.graph[node]
            scene.delete_geometry(key)
        for part,mesh in allpieces:
            if mesh is None or not len(mesh.faces):
                continue
            node=f"{tile}_{fid}_special-stadium-{part}"
            mesh.apply_translation(-np.asarray(origin))
            scene.add_geometry(mesh,node_name=node,geom_name=node)
            if part.startswith(("seats-", "aisle-")) or part in {"pitch", "press-roof", "press-supports"}:
                output["walkable_nodes"].append(node)
        output["features"].append(fid)
        output["audit"].append({"feature":fid,"pitch":field.id,"seating_rows_estimated":row_count,
                                "walkable_sectors":len(seats),"arches_estimated":arches,
                                "exposed_outline_sections":elevations,"five_yard_lines":lines,
                                "ground_adjustments_under_seating":changes,"bowl_height_grade":audit,
                                "press_boxes":[child[0] for child in children],
                                "sources":["mapped footprint and pitch", "airborne lidar elevations",
                                           "California Office of Historic Preservation architectural description"],
                                "inference":"seating, access stairs, arch spacing, structure and markings are procedural"})
    return output
