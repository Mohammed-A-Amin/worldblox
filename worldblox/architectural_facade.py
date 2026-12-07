"""Metric facade relief built from the visible wall, opening layout, and eaves."""

from dataclasses import dataclass

import numpy as np
import shapely
from shapely import box
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from .facade_support import level_eave


COLORS = {
    "stone": (188, 177, 154, 255), "brick": (149, 107, 87, 255),
    "concrete": (170, 168, 158, 255), "stucco": (199, 180, 153, 255),
    "glass": (55, 72, 78, 255), "metal": (71, 69, 62, 255),
    "wood": (103, 74, 48, 255),
    "cut_stone": (174, 164, 145, 255),
    "display_glass": (99, 123, 130, 255),
    "display_glass_warm": (126, 122, 109, 255),
    "granite": (180, 176, 163, 255), "russet_brick": (153, 83, 65, 255),
    "sand_brick": (180, 137, 105, 255), "cedar": (160, 111, 74, 255),
    "sage_siding": (143, 157, 133, 255), "cream_siding": (211, 195, 162, 255),
    "clay_tile": (147, 72, 51, 255), "slate_roof": (83, 86, 90, 255),
    "membrane_roof": (111, 110, 102, 255),
}


@dataclass(frozen=True)
class WallFrame:
    start: np.ndarray
    along: np.ndarray
    outward: np.ndarray
    length: float

    @classmethod
    def from_edge(cls, start, end):
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        length = float(np.linalg.norm(end - start))
        if length <= 0:
            raise ValueError("A wall needs a nonempty edge")
        axis = (end-start)/length
        return cls(start, axis, np.array([axis[1],-axis[0]]), length)

    def project(self, points):
        points = np.asarray(points, dtype=float)
        horizontal = points[:, [0,2]]-self.start
        return np.column_stack((horizontal @ self.along, points[:,1], horizontal @ self.outward))

    def position(self, points, depth):
        points = np.atleast_2d(points)
        if callable(depth):
            depth = depth(points)
        xz = self.start + points[:, 0, None]*self.along + np.asarray(depth)[..., None]*self.outward
        return np.column_stack((xz[:,0],points[:,1],xz[:,1]))


def material(role):
    return PBRMaterial(name=role, baseColorFactor=COLORS[role], roughnessFactor=.9,
                       metallicFactor=0, doubleSided=True)


def mesh_of(vertices, faces, role):
    mesh = trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=False)
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-7))
    mesh.remove_unreferenced_vertices()
    mesh.visual = TextureVisuals(material=material(role))
    return mesh


def panel(frame, polygon, depth, role):
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
    if not len(triangles):
        return None
    points = np.array([np.asarray(tri.exterior.coords)[:3] for tri in triangles])
    counterclockwise = np.linalg.det(points[:,1:]-points[:,:1]) > 0
    points[counterclockwise] = points[counterclockwise,::-1]
    points = points.reshape(-1,2)
    return mesh_of(frame.position(points,depth),np.arange(len(points)).reshape(-1,3),role)


def returns(frame, ring, front, back, role, *, rear_ring=None):
    points = np.asarray(ring)[:-1]
    upper = frame.position(points, front)
    rear = points if rear_ring is None else np.asarray(rear_ring)[:-1]
    if len(points) != len(rear):
        raise ValueError("Opening mouth and rear vertices must correspond")
    lower = frame.position(rear, back)
    start = np.arange(len(points))
    end = np.roll(start,-1)
    count = len(points)
    faces = np.concatenate((np.column_stack((start,end,start+count)),
                            np.column_stack((end,end+count,start+count))))
    return mesh_of(np.vstack((upper,lower)),faces,role)


def relief(frame, outline, openings, *, face_depth, back_depth, wall_role, reveal_role=None):
    """Make one masonry front, visible return surfaces, and sealed opening backs."""
    masks = [opening["mouth"] for opening in openings]
    if any(not outline.buffer(.005).covers(mask) for mask in masks):
        raise ValueError("A facade opening falls outside its wall envelope")
    parts = [(wall_role, panel(frame, outline.difference(shapely.union_all(masks)), face_depth, wall_role))]
    reveal_role = reveal_role or wall_role
    for boundary in shapely.get_parts(outline):
        if boundary.geom_type == "Polygon":
            parts.append((reveal_role, returns(frame,boundary.exterior.coords,face_depth,back_depth,reveal_role)))
    for opening in openings:
        ring = opening["mouth"]
        rear = opening.get("rear",ring)
        depth = opening.get("back_depth",back_depth)
        role = opening.get("finish", "wood" if opening["kind"]=="door" else "glass")
        parts.append((reveal_role,returns(frame,ring.exterior.coords,face_depth,depth,reveal_role,
                                         rear_ring=rear.exterior.coords)))
        parts.append((role,panel(frame,rear,depth,role)))
        lowx, lowy, highx, highy = rear.bounds
        if opening["kind"] != "door" and not callable(depth):
            x=(lowx+highx)/2
            divider=rear.intersection(box(x-.024,lowy,x+.024,highy))
            parts.append(("metal",panel(frame,divider,depth+.006,"metal")))
    grouped = {}
    for role,mesh in parts:
        if mesh is not None and len(mesh.faces):
            grouped.setdefault(role, []).append(mesh)
    result = {}
    for role, meshes in grouped.items():
        combined = trimesh.util.concatenate(meshes)
        combined.visual = TextureVisuals(material=material(role))
        result[role] = combined
    return result


def storefront(frame, support, grade, *, span=None, depth=.31, wall_role="brick", seed=None, streetscape=False):
    """Fit repeated shop groups to supported ground-floor spans, with an entrance per group."""
    start, end = span if span is not None else (.2, frame.length-.2)
    minimum_width = 4.4
    if end-start < minimum_width or support.is_empty:
        return None
    count = max(1,min(12,round((end-start)/6.3)))
    rng = None if seed is None else np.random.default_rng(seed)
    widths = np.ones(count) if rng is None else rng.uniform(.83, 1.17, count)
    limits = np.r_[start, start + (end-start) * np.cumsum(widths) / widths.sum()]
    output=[]
    for index, (left, right) in enumerate(zip(limits[:-1], limits[1:])):
        width = right-left
        kind = index % 2 if rng is None else int(rng.integers(3))
        door_width = 1.0 if rng is None else min(width*.25, 1.22 if kind==2 else .98)
        door_left = left + width*(.69, .17, .48)[kind]
        if callable(grade):
            samples=np.asarray(grade([left+.12,door_left+door_width/2,right-.12]),dtype=float)
            if not np.isfinite(samples).all() or np.ptp(samples)>.45:
                continue
            level=float(samples[1])
        else:
            level=grade
        low,high=level+.025,level+3.38
        envelope = box(left+.025,low,right-.025,high)
        if not support.buffer(.012).covers(envelope):
            continue
        door = box(door_left,low+.025,door_left+door_width,level+2.45)
        base = .51 if rng is None else (.39, .60, .49)[kind]
        windows = [(left+.29,level+base,door_left-.20,level+2.44),
                   (door_left+door_width+.22,level+base,right-.29,level+2.44),
                   (left+.29,level+2.52,right-.29,level+2.94)]
        # Retain only display windows with enough space for jambs and glazing.
        openings=[dict(mouth=door,kind="door")]
        for x0,y0,x1,y1 in windows:
            if x1-x0 >= .54:
                finish = "glass" if rng is None else ("display_glass_warm" if kind==1 else "display_glass")
                openings.append(dict(mouth=box(x0,y0,x1,y1),kind="window",finish=finish))
        relief_depth = depth if rng is None else depth + (.025, -.085, -.015)[kind]
        parts=relief(frame,envelope,openings,face_depth=relief_depth,back_depth=.055,wall_role=wall_role)
        sign = box(left+.26,level+3.,right-.26,level+(3.27 if rng is None else 3.08))
        sill = box(left+.25,level+.28,right-.25,level+.40)
        trim = "stone" if rng is not None and kind!=1 else "metal"
        additions = [(trim,panel(frame,sign,relief_depth+.025,trim)),
                     ("stone",panel(frame,sill,relief_depth+.055,"stone"))]
        if streetscape and kind == 1:
            # The upper edge attaches to the fitted sign band and clears the entry below.
            top = level + 3.03
            canopy = box(left+.29, top-.24, right-.29, top)
            slope = lambda points: relief_depth+.025+1.5*(top-points[:,1])
            additions.append(("metal",panel(frame,canopy,slope,"metal")))
            fascia = box(left+.29, top-.30, right-.29, top-.24)
            additions.append(("metal",panel(frame,fascia,relief_depth+.385,"metal")))
        if streetscape and kind == 2:
            # A deep header reads as part of a framed storefront at walking distance.
            header = box(left+.18, level+3.06, right-.18, level+3.28)
            additions.append(("wood",panel(frame,header,relief_depth+.07,"wood")))
        for role,piece in additions:
            parts[role] = trimesh.util.concatenate([parts[role],piece]) if role in parts else piece
            parts[role].visual = TextureVisuals(material=material(role))
        output.append(dict(start=left,end=right,bottom=low,top=high,modules=parts,openings=openings))
    return output


def upper_detail(frame, support, spans, grade, wall_role="stone"):
    """Use a shallow base and an eave band with relief only where the wall supports them."""
    base, trim = [], []
    coverage = support.buffer(.008)
    for left,right in spans:
        base_span=box(left,grade+.1,right,grade+.46)
        if coverage.covers(base_span):
            base.append(base_span)
        eave=level_eave(support,left,right)
        if eave is not None and eave-grade>=2.6:
            trim_span=box(left,eave-.38,right,eave-.09)
            if coverage.covers(trim_span):
                trim.append(trim_span)
    return [mesh for polys, depth in ((base,.075),(trim,.15))
            if polys and (mesh:=panel(frame,shapely.union_all(polys),depth,wall_role)) is not None]
