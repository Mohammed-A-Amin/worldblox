"""Build reusable recessed joinery and cut its openings into the visual wall skins."""

from collections import defaultdict
from pathlib import Path
import runpy

import numpy as np
import shapely
from shapely import Polygon, STRtree, box
from shapely.affinity import scale, translate
import trimesh

from worldblox.architectural_facade import WallFrame
from worldblox.facade_support import covers_module, wall_surface
from worldblox.grid import METERS_PER_STUD


# Module coordinates in metres. Each opening is (center, width, bottom, top).
WINDOWS = {
    "Sash": ([(0, 1.25, -.84, .82)], "stone", 2, 2),
    "Fanlight": ([(0, 1.25, -.84, 1.29)], "stone", 2, 2),
    "StoneTwin": ([(-.54, .77, -.86, .89), (.54, .77, -.86, .89)], "stone", 2, 2),
    "BrickTwin": ([(-.46, .65, -.89, .91), (.46, .65, -.89, .91)], "shadow", 1, 2),
    "TallSash": ([(0, .99, -.93, .96)], "stone", 2, 2),
    "GridWindow": ([(0, 2.10, -.77, .77)], "bronze", 3, 2),
    "ConcreteFin": ([(0, 2.12, -.80, .81)], "stone", 3, 1),
    "StudioBay": ([(0, 2.23, -.74, .88)], "bronze", 3, 2),
    "BayWindow": ([(0, 1.94, -.82, .86)], "wood", 3, 2),
    "Ribbon": ([(0, 1.98, -.44, .44)], "bronze", 3, 1),
    "Entry": ([(0, 1.82, -1.07, 1.01)], "stone", 2, 2),
    "GlassEntry": ([(0, 1.82, -1.07, 1.09)], "bronze", 2, 1),
    "HouseEntry": ([(0, 1.12, -1.07, 1.02)], "wood", 1, 1),
}
DETAIL_PREFIX = "Inset-"


def recessed_kits(kits):
    generator = runpy.run_path(str(Path(__file__).resolve().parents[1] / "native-sproul/facade_assets.py"))
    unit = METERS_PER_STUD
    mouths = {}
    plinth = generator["Mesh"]()
    plinth.box(0,-.08,-.10,4.,1.56,.29,"shadow")
    plinth.box(0,.79,-.17,4.,.17,.49,"stone")
    uv = np.asarray(plinth.uv)
    uv[:,1] = 1-uv[:,1]
    kits["BaseCourse"] = trimesh.Trimesh(vertices=np.asarray(plinth.vertices)*unit,faces=plinth.faces,
        vertex_normals=plinth.normals, visual=trimesh.visual.texture.TextureVisuals(
            uv=uv,material=kits["BaseCourse"].visual.material),process=False)
    for key, (openings, trim, columns, rows) in WINDOWS.items():
        source = "Entry" if key.endswith("Entry") else key
        if source not in kits:
            continue
        asset = generator["Mesh"]()
        door, arched = key.endswith("Entry"), key == "Fanlight"
        setback = .35 if door else .23
        lip = .10 if door else .068 if trim == "stone" else .039

        def block(x, y, z, width, height, depth, swatch):
            asset.box(*(np.array([x, y, z, width, height, depth])/unit), swatch)

        def quad(a, b, c, d, swatch):
            asset.quad(np.array([a,b,c,d])/unit, swatch)

        def ring(left, right, bottom, top):
            if not arched:
                return np.array([[left,bottom],[right,bottom],[right,top],[left,top]])
            radius = (right-left)/2
            curve = np.linspace(0,np.pi,17)
            return np.vstack(([[left,bottom],[right,bottom]],np.column_stack((
                (left+right)/2+radius*np.cos(curve),top-radius+radius*np.sin(curve)
            ))))

        shapes = []
        for center,width,bottom,top in openings:
            x0,x1 = center-width/2,center+width/2
            mouth = ring(x0,x1,bottom,top)
            surround = ring(x0-lip,x1+lip,bottom-lip,top+lip)
            shapes.append(Polygon(mouth))
            for i,(a,b) in enumerate(zip(mouth,np.roll(mouth,-1,axis=0))):
                da,db = surround[i],surround[(i+1)%len(mouth)]
                quad((*a,-.048),(*b,-.048),(*db,-.048),(*da,-.048),trim)
                quad((*da,-.048),(*db,-.048),(*db,.079),(*da,.079),trim)
                quad((*b,-.048),(*a,-.048),(*a,setback),(*b,setback),trim)

            head = top-width/2 if arched else top
            door_head = head-.38 if door else head
            if key=="GlassEntry":
                block(center,(bottom+top)/2,setback,width,top-bottom,.044,"glass")
                for x in (-.80,0,.80):
                    block(center+x,(bottom+top)/2,setback-.039,.064,top-bottom,.061,"bronze")
                for y in (bottom+.10,bottom+.99,top-.35):
                    block(center,y,setback-.04,width,.065,.078,"bronze")
                for x in (-.11,.11):
                    block(center+x,bottom+1.11,setback-.102,.022,.28,.042,"bronze")
                block(center,bottom+.01,-.022,width+.08,.047,.29,"stone")
            elif key=="HouseEntry":
                block(center,(bottom+top)/2,setback,width,top-bottom,.050,"wood")
                block(center,bottom+1.51,setback-.032,.64,.54,.038,"lightglass")
                for y in (bottom+.31,bottom+.76):
                    block(center,y,setback-.035,.72,.30,.048,"shadow")
                block(center+.38,bottom+1.08,setback-.063,.065,.072,.083,"copper")
                block(center,bottom+.01,-.022,width+.14,.043,.26,"stone")
            elif door:
                # Recessed paneled pair with a glazed transom and a projecting lintel.
                block(center,(bottom+door_head)/2,setback,width,door_head-bottom,.055,"wood")
                for off in (-.45,.45):
                    block(center+off,bottom+.50,setback-.035,.61,.62,.028,"shadow")
                    block(center+off,bottom+1.20,setback-.037,.58,.49,.035,"glass")
                    block(center+off*.30,bottom+.94,setback-.071,.028,.13,.062,"copper")
                block(center,(door_head+head)/2,setback,width,head-door_head,.037,"lightglass")
                block(center,top+.145,-.115,width+.35,.10,.15,"stone")
                block(center,bottom+.01,-.018,width+.12,.055,.29,"stone")
            else:
                block(center,(bottom+head)/2,setback,width,head-bottom,.024,"glass")
                for row in range(1,rows):
                    y=bottom+(head-bottom)*(.46 if rows==2 else row/rows)
                    block(center,y,setback-.03,width,.039,.045,"bronze")
                block(center,bottom-.039,-.069,width+.16,.062,.20,"stone")
                if key in {"Sash","TallSash","BrickTwin","StoneTwin"}:
                    block(center,top+.044,-.041,width+.17,.083,.11,trim)
            for col in range(1,columns):
                x=x0+width*col/columns
                block(x,(bottom+head)/2,setback-.035,.034,head-bottom,.050,"bronze")
                if key=="ConcreteFin":
                    block(x,(bottom+head)/2,-.065,.075,head-bottom+.12,.265,"stone")
            if arched:
                center_point = np.array([center,head])
                for a,b in zip(mouth[2:-1],mouth[3:]):
                    # Narrow quads with a shared hub keep the radial lights continuous.
                    hub_a = center_point+(a-center_point)*.016
                    hub_b = center_point+(b-center_point)*.016
                    quad((*hub_a,setback),(*a,setback),(*b,setback),(*hub_b,setback),"lightglass")
                for angle in np.linspace(np.pi/5,np.pi*4/5,4):
                    endpoint = center_point+(width/2)*np.array([np.cos(angle),np.sin(angle)])
                    cross = .011*np.array([-np.sin(angle),np.cos(angle)])
                    z=setback-.030
                    quad((*(center_point-cross),z),(*(endpoint-cross),z),
                         (*(endpoint+cross),z),(*(center_point+cross),z),"bronze")
                block(center,head,setback-.033,width,.047,.044,"bronze")
        name = DETAIL_PREFIX+key
        uv=np.asarray(asset.uv)
        uv[:,1]=1-uv[:,1]
        material = kits[source].visual.material
        if arched:
            # The thin radial fanlight panes are visible from both sides of the reveal.
            material = material.copy()
            material.doubleSided = True
        kits[name] = trimesh.Trimesh(vertices=np.asarray(asset.vertices)*unit, faces=asset.faces,
            vertex_normals=asset.normals, visual=trimesh.visual.texture.TextureVisuals(
                uv=uv,material=material),process=False)
        mouths[key] = tuple(shapes)
    return mouths


def plan_recesses(placements, walls, sections, kits, mouths):
    """Keep openings on supported, unobstructed wall spans and retain fallback kits elsewhere."""
    triangles = {(fid, piece, tile.key): verts for fid, piece, _, _, _, tile, verts in sections}
    supports, accepted = {}, defaultdict(list)
    door_envelopes, rejected = {}, set()
    for item in sorted(placements,key=lambda p:p["kit"]!="Entry"):
        kind = item["kit"]
        if kind not in mouths:
            continue
        wall = walls[item["wall"]]
        if kind=="Entry":
            if wall["profile"] in {"concrete_fins","modern_grid","street_retail","service"}:
                kind="GlassEntry"
            elif wall["profile"] in {"brick_residential","wood_residential","residential_bays"}:
                kind="HouseEntry"
        ident,piece,_ = wall["id"].rsplit("-",2)
        prefix = f"{wall['tile']}_{ident.replace(':','_')}_{piece}_"
        frame, support = supports.get(wall["id"], (None,None))
        if frame is None:
            start,end = np.array(wall["assembly_edge_m"])
            frame = WallFrame.from_edge(start,end)
            support = wall_surface(triangles[ident,int(piece),wall["tile"]],start,end)
            supports[wall["id"]] = frame,support
        station, elevation, _ = frame.project([item["xyz"]])[0]
        xs,ys = item.get("widthScale",1),item.get("heightScale",1)
        name = DETAIL_PREFIX+kind
        bounds = kits[name].bounds*[1,ys,1]
        x0,x1 = station+bounds[:,0]*xs
        y0,y1 = elevation+bounds[:,1]
        envelope = box(x0,y0,x1,y1)
        if wall["id"] in door_envelopes and envelope.intersects(door_envelopes[wall["id"]]):
            rejected.add(item["id"])
            continue
        if not covers_module(support.buffer(.005),station,elevation,bounds,xs):
            continue
        rings = [translate(scale(poly,xfact=xs,yfact=ys,origin=(0,0)),station,elevation)
                 for poly in mouths[kind]]
        if not all(support.covers(ring) for ring in rings):
            continue
        item["kit"] = name
        item["depthScale"] = max(.87,min(1.11,item.get("depthScale",1)))
        if kind.endswith("Entry"):
            door_envelopes[wall["id"]] = envelope.buffer(.05)
        accepted[prefix,wall["id"]].extend(rings)
    if rejected:
        placements[:] = [item for item in placements if item["id"] not in rejected]
    by_host = defaultdict(list)
    areas = []
    for (prefix,wall), rings in accepted.items():
        frame,_ = supports[wall]
        union = shapely.union_all(rings)
        if abs(union.area - sum(ring.area for ring in rings))>.0001:
            raise ValueError("Overlapping facade openings on " + wall)
        by_host[prefix].append((frame,rings,STRtree(rings)))
        areas.append(union.area)
    return by_host, len(areas), sum(areas), sum(len(rings) for rings in accepted.values()), len(rejected)


def cut_openings(mesh, transform, walls):
    """Cut only the outward visual triangles. Preserve the authored plane and winding."""
    source = trimesh.transform_points(mesh.vertices,transform)[mesh.faces]
    face_normals = np.cross(source[:,1]-source[:,0],source[:,2]-source[:,0])
    lengths = np.linalg.norm(face_normals,axis=1)
    replacements = {}
    area = 0.
    for frame, rings, tree in walls:
        projected = frame.project(source.reshape(-1,3)).reshape(-1,3,3)
        candidates = np.flatnonzero(
            (np.abs(projected[:,:,2]).max(axis=1)<.12)
            & (np.abs(face_normals[:,1])<.25*lengths)
            & (face_normals[:,[0,2]]@frame.outward>.75*lengths)
        )
        for i in candidates:
            triangle = projected[i,:,:2]
            shape = Polygon(triangle)
            if shape.area<=1e-9:
                continue
            hits = tree.query(shape,predicate="intersects")
            if not len(hits):
                continue
            face = shape.difference(shapely.union_all([rings[j] for j in hits]))
            removed = shape.area-face.area
            if removed<=1e-10:
                continue
            if i in replacements:
                raise ValueError("An outward wall triangle was assigned two opening planes")
            xy = np.array([np.asarray(t.exterior.coords)[:3]
                           for t in shapely.get_parts(shapely.constrained_delaunay_triangles(face))])
            if len(xy):
                original_winding = np.linalg.det(triangle[1:]-triangle[0])
                reverse = np.linalg.det(xy[:,1:]-xy[:,:1])*original_winding<0
                xy[reverse] = xy[reverse,::-1]
                coefficient = np.linalg.solve(np.column_stack((triangle,np.ones(3))),projected[i,:,2])
                depth = xy@coefficient[:2]+coefficient[2]
                world = frame.position(xy.reshape(-1,2),depth.ravel())
                replacements[i] = trimesh.transform_points(world,np.linalg.inv(transform)).reshape(-1,3,3)
            else:
                replacements[i] = np.empty((0,3,3))
            area += removed
    if not replacements:
        return mesh,area
    vertices = np.concatenate([mesh.triangles[[i for i in range(len(mesh.faces)) if i not in replacements]],
                               *replacements.values()]).reshape(-1,3)
    result = trimesh.Trimesh(vertices=vertices, faces=np.arange(len(vertices)).reshape(-1,3),process=False)
    return result,area
