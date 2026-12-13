"""Build and grade a local Doe entrance replacement in the current native campus frame."""
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from shapely.geometry import Polygon

from benchmark_native import children_by_name, geometry_columns, load_place, once, read, virtual_blobs
from inspect_host import AXIS, FEATURE, OUT, START, wall
from survey import DATASETS, HERE, NATIVE
from worldblox.studio_preview import pack_corners, pack_node, preview_document, write_preview

STONE = (182, 180, 169, 255)
TRIM = (195, 192, 178, 255)
GLASS = (47, 51, 48, 255)
BRONZE = (57, 70, 61, 255)
BAR = (120, 108, 83, 255)
HOST_KEYS = {"mesh_00117", "mesh_02690"}
SHOULDER_PX = (2416, 1940)
TOP_PX = 1375
CAP_PX = 1739
SILL_PX = 2210
SURVEY_URL = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{}/ept.json"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_controls(photo, flights):
    s, d, y, *_ = flights[0].T
    cap = (s > 32.70) & (s < 37.00) & (d > -1.81) & (d < -.79) & (y > 97.37) & (y < 97.62)
    fitting = flights[0][cap & (flights[0][:, 5] == 604)]
    assert len(fitting) > 30
    cap_y = float(np.median(fitting[:, 2]))
    base = (s > 32) & (s < 37) & (d > .4) & (d < 2) & (y > 89.7) & (y < 90.4)
    sill_y = float(np.median(y[base & (flights[0][:, 5] == 604)]))
    front = float(np.quantile(fitting[:, 1], .95) + .035)
    station_scale = photo["doe"]["metrics"]["source_scale_m_per_px"]
    center = 34.55
    yscale = (cap_y - sill_y) / (SILL_PX - CAP_PX)

    def xx(pixel):
        return center + (2177 - pixel)*station_scale

    def yy(pixel):
        return sill_y + (SILL_PX - pixel)*yscale

    return xx, yy, front, fitting


def box(bounds, color):
    mesh = trimesh.creation.box(bounds=np.array(bounds))
    mesh.visual.vertex_colors = color
    return mesh


def rings(sections, color, sides=32):
    """Closed turned masonry, with the radius and center defined at each section."""
    angle = np.arange(sides)*2*np.pi/sides
    vertices = np.concatenate([
        np.column_stack((x + r*np.cos(angle), np.full(sides,y), d + r*np.sin(angle)))
        for x,y,d,r in sections
    ])
    faces = []
    for a in range(0, len(vertices) - sides, sides):
        for i in range(sides):
            j = (i+1) % sides
            faces.extend([(a+i,a+j,a+j+sides),(a+i,a+j+sides,a+i+sides)])
    for i in range(1, sides-1):
        faces.extend([(0,i+1,i),(len(vertices)-sides,len(vertices)-sides+i,len(vertices)-sides+i+1)])
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    mesh.visual.vertex_colors = color
    return mesh


def corbel(x, yy, back, front):
    """Profile the visible taper of the stone console from the access photo."""
    vertices = []
    for pixel,width,projection in [(1903,.25,.025),(1894,.27,.13),(1884,.23,.067),
                                  (1854,.30,.096),(1821,.41,.16),(1793,.47,.18)]:
        y = yy(pixel)
        vertices.extend([(x-width,y,back),(x+width,y,back),
                         (x+width,y,front+projection),(x-width,y,front+projection)])
    faces = [(0,2,1),(0,3,2)]
    for base in range(0,len(vertices)-4,4):
        for i in range(4):
            j = (i+1)%4
            faces.extend([(base+i,base+j,base+j+4),(base+i,base+j+4,base+i+4)])
    n = len(vertices)-4
    faces.extend([(n,n+1,n+2),(n,n+2,n+3)])
    mesh = trimesh.Trimesh(vertices,faces,process=False)
    mesh.fix_normals()
    mesh.visual.vertex_colors = TRIM
    return mesh


def relief(x, y, surface, radius, color):
    mesh = rings([(0,-.014,0,radius*.94),(0,0,0,radius),(0,.027,0,radius*.83)],color,16)
    rotation = trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0])
    mesh.apply_transform(rotation)
    mesh.apply_translation((x,y,surface))
    return mesh


def layout(xx, yy, cap_front, host_depth):
    left, right = map(xx, SHOULDER_PX)
    floor, top = yy(SILL_PX), yy(TOP_PX)+.06
    cut = (left, right, floor-.12, top)
    back, masonry, portal, door = -2.68, -2.0, cap_front-.26, -2.37
    # The returns overlap the preserved shell behind its exposed cut edges.
    seam = max(host_depth(left), host_depth(right))+.008
    groups = {"Doe-North-Recess": [], "Doe-North-Portal": [], "Doe-North-Reading-Room": []}

    def add(group, x0, x1, y0, y1, d0, d1, color):
        groups[group].append(box(((min(x0,x1),min(y0,y1),d0),(max(x0,x1),max(y0,y1),d1)),color))

    shell, entry, upper = groups
    add(shell, left-.025, right+.025, floor-.23, top+.035, back-.10, back, STONE)
    for x0,x1 in [(left-.026,left+.13),(right-.13,right+.026)]:
        add(shell,x0,x1,floor-.19,top+.025,back,seam,STONE)
    add(shell,left-.025,right+.025,top-.10,top+.03,back,seam,STONE)
    add(shell,left-.02,right+.02,floor-.20,floor,back,max(host_depth(left),host_depth(right))+.04,STONE)

    # Lower stone surround has three apertures. The photograph supplies the edges.
    openings = [(xx(2383),xx(2329),yy(2176),yy(1952)),
                (xx(2272),xx(2082),floor,yy(1858)),
                (xx(2025),xx(1972),yy(2176),yy(1955))]
    edges = sorted({left+.10, right-.10, *(v for row in openings for v in row[:2])})
    for x0,x1 in zip(edges,edges[1:]):
        aperture = next((row for row in openings if row[0] < (x0+x1)/2 < row[1]), None)
        if aperture:
            _,_,y0,y1 = aperture
            if y0 > floor:
                add(entry,x0,x1,floor,y0,back,masonry,STONE)
            add(entry,x0,x1,y1,yy(1738),back,masonry,STONE)
        else:
            add(entry,x0,x1,floor,yy(1738),back,masonry,STONE)
    for px0,px1 in [(2035,2082),(2272,2319)]:
        add(entry,xx(px0),xx(px1),floor,yy(1793),masonry-.035,portal,TRIM)
        add(entry,xx(px0+9),xx(px1-10),yy(2180),yy(1907),portal-.01,portal+.034,STONE)
        x = (xx(px0)+xx(px1))/2
        groups[entry].append(corbel(x,yy,masonry-.026,portal))
        for py in (1921,1986,2052,2117,2179):
            groups[entry].append(relief(x,yy(py),portal+.030,.115,TRIM))
    x0,x1,y0,y1 = openings[1]
    panel_bottom = yy(1929)
    add(entry,x0,x1,y0,panel_bottom,back,door,GLASS)
    panel_surface = portal-.145
    add(entry,x0,x1,panel_bottom,y1,back,panel_surface,BRONZE)
    for px,radius in [(2108,.18),(2177,.27),(2246,.18)]:
        groups[entry].append(relief(xx(px),(panel_bottom+y1)/2,panel_surface,radius,BRONZE))
    add(entry,x0+.08,x1-.08,panel_bottom+.065,panel_bottom+.103,panel_surface-.02,panel_surface+.028,BAR)
    add(entry,xx(2319),xx(2035),y1,yy(1793),masonry-.03,portal+.055,TRIM)
    for x in (x0+.09,(x0+x1)/2,x1-.09):
        add(entry,x-.042,x+.042,y0,panel_bottom,door-.024,door+.08,BRONZE)
    for y in (y0+.09,y0+1.05,y0+2.15,panel_bottom-.06):
        add(entry,x0,x1,y-.033,y+.033,door-.024,door+.065,BRONZE)
    for x0,x1,y0,y1 in (openings[0],openings[2]):
        add(entry,x0,x1,y0,y1,back,masonry-.13,GLASS)
        for x in (x0+.052,x1-.052):
            add(entry,x-.033,x+.033,y0,y1,masonry-.14,masonry-.068,BRONZE)
        add(entry,x0,x1,y1-.08,y1,masonry-.14,masonry-.065,BRONZE)

    # Near-vertical bronze fascia and stepped stone under the measured cap surface.
    for px0,px1,py0,py1,face,color in [
        (2031,2327,1802,1781,cap_front-.15,TRIM),
        (2023,2330,1781,1768,cap_front-.065,TRIM),
        (2021,2330,1768,1759,cap_front-.015,STONE),
        (2027,2324,1759,1741,cap_front,BRONZE),
        (2022,2330,1741,1739,cap_front,TRIM),
    ]:
        add(entry,xx(px0),xx(px1),yy(py0),yy(py1),-2.12,face,color)
    for x in np.linspace(xx(2300),xx(2049),21):
        add(entry,x-.026,x+.026,yy(1813),yy(1799),portal-.035,cap_front-.155,TRIM)

    # Reading Room bay and the two smaller columns directly above the entrance.
    glass_left, glass_right = xx(2402),xx(1948)
    glass_floor, glass_top = yy(1732), yy(1378)
    add(upper,glass_left,glass_right,glass_floor,glass_top,back-.026,-2.30,GLASS)
    add(upper,left+.1,glass_left,glass_floor,top,back,masonry,STONE)
    add(upper,glass_right,right-.1,glass_floor,top,back,masonry,STONE)
    add(upper,glass_left,glass_right,glass_top,top,back,masonry,STONE)
    for px in (1993,2052,2115,2176,2239,2300,2363):
        x = xx(px)
        add(upper,x-.030,x+.030,glass_floor,glass_top,-2.32,-2.25,BAR)
    for py in (1495,1607,1725):
        y = yy(py)
        add(upper,glass_left,glass_right,y-.04,y+.04,-2.32,-2.24,BAR)
    for px in (2056,2295):
        x = xx(px)
        add(upper,x-.46,x+.46,yy(1739),yy(1714),cap_front-.98,cap_front+.015,TRIM)
        center_d = cap_front-.50
        groups[upper].append(rings([
            (x,yy(py),center_d,radius) for py,radius in
            [(1714,.43),(1703,.42),(1698,.37),(1690,.32),(1430,.28),(1412,.3),
             (1399,.37),(1388,.43),(1379,.40)]
        ],STONE))
        add(upper,x-.47,x+.47,yy(1390),yy(1377),center_d-.41,center_d+.41,TRIM)
    # Hidden backing between the roof/canopy strip and the upper glazing.
    add(upper,left+.10,right-.10,yy(1753),glass_floor,back,-1.95,STONE)
    return cut, groups, openings


def halfplane(vertices, axis, limit, sign):
    """Clip corner attributes together so edges retain the native UVs and shading."""
    output = []
    for a,b in zip(np.roll(vertices,1,axis=0),vertices):
        da,db = sign*(a[axis]-limit),sign*(b[axis]-limit)
        if (da >= 0) != (db >= 0):
            output.append(a + (b-a)*(da/(da-db)))
        if db >= 0:
            output.append(b)
    return np.asarray(output)


def clip(columns, wall_xyz, cut, depth_limit=.3):
    left,right,low,high = cut
    bounds = ((0,left,1),(0,right,-1),(1,low,1),(1,high,-1))
    lo,hi = wall_xyz.min(axis=1),wall_xyz.max(axis=1)
    candidates = (
        (np.abs(wall_xyz[:,:,2]).max(axis=1) < depth_limit)
        & (hi[:,0] > left) & (lo[:,0] < right) & (hi[:,1] > low) & (lo[:,1] < high)
    )
    edited = []
    deleted_area = 0.
    all_columns = np.concatenate((wall_xyz,*columns),axis=2)
    for polygon in all_columns[candidates]:
        for axis,limit,sign in bounds:
            outside = halfplane(polygon,axis,limit,-sign)
            for i in range(1,len(outside)-1):
                tri = outside[[0,i,i+1]]
                if np.linalg.norm(np.cross(tri[1,:3]-tri[0,:3],tri[2,:3]-tri[0,:3])) > 1e-9:
                    edited.append(tri)
            polygon = halfplane(polygon,axis,limit,sign)
            if not len(polygon):
                break
        if len(polygon) >= 3:
            deleted_area += Polygon(polygon[:,:2]).area
    merged = np.concatenate((all_columns[~candidates],np.asarray(edited).reshape(-1,3,all_columns.shape[2])))
    offsets = np.cumsum([3]+[column.shape[-1] for column in columns])
    attrs = np.split(merged[:,:,3:],offsets[1:-1]-3,axis=2)
    if len(attrs) == 4:
        attrs[-1] = np.rint(attrs[-1])
    return attrs, merged[:,:,:3], int(candidates.sum()),len(edited),float(deleted_area)


def depth(triangles, queries):
    xy = triangles[:,:,:2]
    a,b = (xy[:,1:] - xy[:,:1]).transpose(1,0,2)
    denom = a[:,0]*b[:,1] - a[:,1]*b[:,0]
    ok = np.abs(denom) > 1e-9
    xy,a,b,denom,tri = xy[ok],a[ok],b[ok],denom[ok],triangles[ok]
    out = []
    for p in queries:
        x,y = (p - xy[:,0]).T
        u = (x*b[:,1]-y*b[:,0])/denom
        v = (a[:,0]*y-a[:,1]*x)/denom
        k = (u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)
        z0,z1,z2 = tri[k,:,2].T
        out.append(np.max(z0 + u[k]*(z1-z0) + v[k]*(z2-z0),initial=-np.inf))
    return np.array(out)


def suppression(payload, placements, blobs, origin, cut):
    left,right,low,high = cut
    kit_names = {p["kit"] for p in placements}
    kits = {}
    scale = payload["metersPerStud"]
    for info in payload["meshes"]:
        name = info["node"]
        if name.startswith("Kit-") and name[4:] in kit_names:
            columns = [c.astype(float) for c in geometry_columns(info,blobs[info["key"]])]
            columns[0] = (columns[0]+info["center"])*scale
            kits.setdefault(name[4:],[]).append((info,columns))
    approved, crossing, additions = [], [], []
    for p in placements:
        dx,dz = p["along"]
        rotate = np.array([[dx,0,-dz],[0,1,0],[dz,0,dx]])
        scales = np.array([p.get(key,1) for key in ("widthScale","heightScale","depthScale")])
        named_columns = []
        for template, source in kits[p["kit"]]:
            positions = (source[0]*scales) @ rotate.T + p["xyz"]
            normals = (source[1]/scales) @ rotate.T
            normals /= np.linalg.norm(normals,axis=2,keepdims=True)
            named_columns.append((template,[positions/scale,normals,*source[2:]],wall(positions+origin)))
        triangles = np.concatenate([xyz for _,_,xyz in named_columns])
        lo = triangles.min(axis=(0,1))
        hi = triangles.max(axis=(0,1))
        if hi[0]<=left or lo[0]>=right or hi[1]<=low or lo[1]>=high or hi[2]<-.4:
            continue
        row = {"id":p["id"],"kit":p["kit"],"local_bounds_m":[lo.tolist(),hi.tolist()]}
        if lo[0]>=left and hi[0]<=right and lo[1]>=low and hi[1]<=high:
            approved.append(row)
            continue
        kept_faces, removed_area, part_keys = 0,0.,[]
        for template,columns,xyz in named_columns:
            attrs,edited,_,_,area = clip(columns,xyz,cut,depth_limit=np.inf)
            removed_area += area
            if not len(edited):
                continue
            points = attrs[0].reshape(-1,3)
            center = (points.min(axis=0)+points.max(axis=0))/2
            attrs[0] -= center
            attrs[1] /= np.linalg.norm(attrs[1],axis=2,keepdims=True)
            packed,counts = pack_corners(list(zip(attrs,["<f4","<f4","<f4","u1"])))
            key = "doe54-kept-"+p["id"]+"-"+str(template["chunk"])
            info = dict(template,key=key,node="Doe-North-Trim-"+p["id"],tile=None,
                        center=center.tolist(),counts=counts,faces=len(edited),walkable=False)
            filename = key+".bin"
            (HERE/filename).write_bytes(packed)
            decoded = geometry_columns(info,(HERE/filename).read_bytes())[0].astype(float)
            result = wall((decoded+center)*scale+origin)
            np.testing.assert_allclose(result,edited,atol=3e-6,rtol=0)
            centers = result[:,:,:2].mean(axis=1)
            assert not np.any((left+1e-5<centers[:,0])&(centers[:,0]<right-1e-5)
                              &(low+1e-5<centers[:,1])&(centers[:,1]<high-1e-5))
            kept_faces += len(result)
            part_keys.append(key)
            additions.append({"file":filename,"sha256":sha(HERE/filename),"manifest_mesh":info})
        assert kept_faces and removed_area > 0
        crossing.append(dict(row,retained_faces=kept_faces,removed_projected_triangle_area_m2=removed_area,
                             retained_mesh_keys=part_keys))
    return approved,crossing,additions


def candidate_pack(groups, transform, origin, scale):
    target = HERE / "Doe North Entrance.rbxlx"
    root,payload,arrays,images,manifest = preview_document(target.stem,scale)
    by_name, bounds = {}, []
    glb = trimesh.Scene()
    for name,bodies in groups.items():
        assert all(body.is_volume and np.min(body.area_faces) > 1e-8 for body in bodies)
        mesh = trimesh.util.concatenate(bodies)
        by_name[name] = mesh
        glb.add_geometry(mesh.copy().apply_transform(transform),node_name=name,geom_name=name)
        color = {"vertex_colors":mesh.visual.vertex_colors}
        bounds.extend(pack_node(transform,mesh,color,np.zeros(3),scale,arrays,images,manifest,name,None))
    write_preview(root,payload,manifest,bounds,target)
    glb_path = HERE / "doe-north-assembled.glb"
    glb_path.write_bytes(glb.export(file_type="glb"))
    reopened = trimesh.load_scene(glb_path,process=False)
    for name,mesh in by_name.items():
        matrix,node = reopened.graph[name]
        expected = mesh.copy().apply_transform(transform).triangles
        actual = reopened.geometry[node].copy().apply_transform(matrix).triangles
        np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-5)

    storage = children_by_name(ET.parse(target).getroot())["ReplicatedStorage"]
    package = children_by_name(children_by_name(storage)["WorldbloxPreview"])
    blobs = virtual_blobs(package["Geometry"])
    native = json.loads(package["manifest"].findtext('Properties/string[@name="Value"]'))
    assert native["metersPerStud"] == scale
    readback, max_error = [], 0.
    for info in native["meshes"]:
        corners = geometry_columns(info,blobs[info["key"]])[0].astype(float)
        assembled = (corners+info["center"])*scale
        expected = by_name[info["node"]].copy().apply_transform(transform).triangles
        max_error = max(max_error,float(np.max(np.abs(assembled-expected))))
        readback.append(wall(assembled+origin))
    assert max_error < 2e-5
    return target,glb_path,native["meshes"],np.concatenate(readback),max_error,blobs


def main():
    source = read(HERE.parent / "32/review.json")
    photos = [dict(photo, local_reference="../32/"+photo["file"]) for photo in source["photos"][:2]]
    photos += [{"file":"f68c996d1f3e40789c.jpg",
                "local_reference":"../../accessibility-photos/f68c996d1f3e40789c.jpg",
                "page":"https://odac.berkeley.edu/wayfinding/campus-buildings/doe-memorial-library",
                "credit":"UC Berkeley Disability Access & Compliance",
                "captured":None,"use":"independent front approach and entrance placement"}]
    for photo in photos[:2]:
        assert sha(HERE.parent/"32"/photo["file"]) == photo["sha256"]
    photo_match = next(p for p in read(HERE.parents[1]/"accessibility-photos/receipt.json")["photos"]
                       if p["file"]=="f68c996d1f3e40789c.jpg")
    photos[2].update({"image_url":photo_match["url"],"sha256":photo_match["replay_image_sha256"]})
    assert sha(HERE.parents[1]/"accessibility-photos"/photo_match["file"]) == photos[2]["sha256"]
    flights = [np.load(HERE/(dataset+".npy")) for dataset in DATASETS]
    xx,yy,cap_front,fitting = model_controls(source,flights)
    place = once(NATIVE)
    payload,modules,blobs,_,_ = load_place(place)
    geom = read(NATIVE / "Rebuilt/geometry/manifest.json")
    origin = np.array(geom["assembled_origin_east_up_south_m"])
    scale = payload["metersPerStud"]
    assert geom["meters_per_stud"] == scale == .28
    frame = np.array([[AXIS[0],0,OUT[0],START[0]-origin[0]],
                      [0,1,0,-origin[1]],
                      [AXIS[1],0,OUT[1],START[1]-origin[2]],[0,0,0,1]])
    targets = [info for info in payload["meshes"] if info["key"] in HOST_KEYS]
    assert len(targets) == len(HOST_KEYS) and all(FEATURE in t["node"] for t in targets)
    proxy = next(info for info in targets if info.get("collisionProxy"))
    proxy_tri = wall((geometry_columns(proxy,blobs[proxy["key"]])[0].astype(float)+proxy["center"])*scale+origin)
    cut,groups,openings = layout(xx,yy,cap_front,lambda x:float(depth(proxy_tri,[(x,94.)])[0]))
    left,right,low,high = cut
    grid = np.array([(x,y) for x in np.linspace(left+.022,right-.022,43)
                     for y in np.linspace(low+.022,high-.022,57)])
    controls = np.array([(x,y) for x in (left-.12,right+.12) for y in np.linspace(low+.05,high-.05,30)]
                         + [(x,y) for x in np.linspace(left+.06,right-.06,35) for y in (low-.12,high+.12)])
    placements = [p for p in modules["modules"] if p.get("feature")==FEATURE and p["wall"]=="r21101411-0-3"]
    removes,crossing,kept_parts = suppression(payload,placements,blobs,origin,cut)

    replacements, native_host = [], {}
    for info in targets:
        key = info["key"]
        columns = [c.astype(float) for c in geometry_columns(info,blobs[key])]
        world = wall((columns[0]+info["center"])*scale+origin)
        attrs,edited,source_faces,split_faces,area = clip(columns,world,cut)
        dtype = ["<f4","<f4","<f4","u1"]
        packed,counts = pack_corners(list(zip(attrs,dtype)))
        new_info = dict(info,counts=counts,faces=len(edited))
        filename = "replace-"+key+".bin"
        (HERE/filename).write_bytes(packed)
        result = wall((geometry_columns(new_info,(HERE/filename).read_bytes())[0].astype(float)
                       + info["center"])*scale+origin)
        assert np.max(np.abs(edited-result)) < 3e-6
        old_depth = depth(world,controls)
        new_depth = depth(result,controls)
        np.testing.assert_array_equal(np.isfinite(old_depth),np.isfinite(new_depth))
        np.testing.assert_allclose(old_depth,new_depth,rtol=0,atol=3e-6)
        assert (depth(result,grid) < -.30).all()
        replacements.append({"old_geometry_sha256":hashlib.sha256(blobs[key]).hexdigest(),
                             "replacement_file":filename,"replacement_geometry_sha256":sha(HERE/filename),
                             "manifest_mesh":new_info,"source_faces_clipped":source_faces,
                             "outside_fragments":split_faces,"cut_projected_area_m2":area,
                             "exterior_control_count":len(controls)})
        native_host[key] = result

    target,glb,parts,candidate,roundtrip,addition_blobs = candidate_pack(groups,frame,origin,scale)
    add_prefix = "doe54-"
    additions = list(kept_parts)
    for part in parts:
        native_key = add_prefix + part["key"]
        filename = native_key + ".bin"
        (HERE/filename).write_bytes(addition_blobs[part["key"]])
        additions.append({"file":filename,"sha256":sha(HERE/filename),"manifest_mesh":
                          dict(part,key=native_key,walkable=part["node"]=="Doe-North-Recess")})
    start_depth = depth(proxy_tri,grid)
    candidate_depth = depth(candidate,grid)
    assert np.isfinite(candidate_depth).all()
    core = ((grid[:,0] > left+.16) & (grid[:,0] < right-.16)
            & (grid[:,1] > yy(SILL_PX)+.01) & (grid[:,1] < high-.12))
    assert np.min((start_depth-candidate_depth)[core]) > .06
    for actual in native_host.values():
        np.testing.assert_allclose(depth(np.concatenate((actual,candidate)),grid),candidate_depth,atol=1e-8)
    opening_queries = [[(a+b)/2,(c+d)/2] for a,b,c,d in openings]
    open_depth = depth(candidate,opening_queries)
    assert (open_depth < -2.0).all()
    assert min(start_depth) > .07
    assert len(removes)>0
    assert len(crossing)>0

    # Grade the cap in the actual packed triangles using a horizontal-up ray.
    held = flights[0][(flights[0][:,5]==612)&(flights[0][:,0]>32.8)&(flights[0][:,0]<36.8)
                      &(flights[0][:,1]>-1.79)&(flights[0][:,1]<-.86)
                      &(flights[0][:,2]>97.37)&(flights[0][:,2]<97.62)]
    cap_faces = candidate[(candidate[:,:,1].max(axis=1)<yy(1739)+.004)
                          &(candidate[:,:,1].min(axis=1)>yy(1741)-.035)]
    cap_height = depth(cap_faces[:,:,[0,2,1]],held[:,:2])
    cap_hits = np.isfinite(cap_height)
    cap_errors = np.abs(held[cap_hits,2]-cap_height[cap_hits])
    assert cap_hits.mean()>.85 and np.quantile(cap_errors,.9)<.14

    s,d,y,*_ = flights[1].T
    landing = (s>32)&(s<37)&(d>.4)&(d<2)&(y>89.7)&(y<90.4)
    older_sill = float(np.median(y[landing]))
    assert landing.sum()>=15 and abs(yy(SILL_PX)-older_sill)<.15
    older_cap = (s>32.70)&(s<37)&(d>-1.81)&(d<-.79)&(y>97.37)&(y<97.62)
    assert not older_cap.any()
    old_photo_ratio = source["doe"]["metrics"]["holdouts"]["sidelight_center_spacing_over_portal_width"]
    ratio = (opening_queries[2][0]-opening_queries[0][0])/(openings[1][1]-openings[1][0])
    assert abs(ratio-old_photo_ratio["uc_close_view"])<.01

    plan_pixel_scale = 30.48/(693-451)
    plan_span = (697-145)*plan_pixel_scale
    plan_station = (423-145)*plan_pixel_scale
    assert abs(plan_span-source["doe"]["metrics"]["source_scale_m_per_px"]*4060)<1.0
    assert abs(plan_station-xx(2177)) < .65
    bundle={"host_place":str(place),"host_place_sha256":sha(place),"meters_per_stud":scale,
            "feature":FEATURE,"tile":"r02_c04","replacement_meshes":replacements,
            "addition_meshes":additions,"suppress_placement_ids":[r["id"] for r in removes+crossing]}
    write_json(HERE/"native-delta.json",bundle)
    write_json(HERE/"review.json",{
        "area_id":54,"covered_ids":[FEATURE],"tile_ids":["r02_c04"],
        "status":"verified_offline_local_replacement","host":bundle["host_place"],
        "native_delta":"native-delta.json","assembled_meters_glb":glb.name,"standalone_patch":target.name,
        "scope":"Central north entrance, recessed portal with sidelights and cap, two upper columns and reading-room bay",
        "sources":{"photos":photos,
                   "archive":{"url":"https://digicoll.lib.berkeley.edu/record/265186/files/berkeley_space_plan_v3_1-4.pdf#page=127",
                              "title":"UC Berkeley Space Plan, volume 3, Doe first floor second tier",
                              "archive_date":"1980s report. Page 11 references the 1980 Space Utilization Report.",
                              "pdf_sha256":sha(HERE/"ucb-space-plan.pdf"),
                              "archive_note":"The graphic bar supplies independent widths and centerline. Jamb depth is too fine for this reproduction.",
                              "render_px":[1300,1158],"scale_control_px":[451,693],"scale_control_ft":100,
                              "overall_x_picks_px":[145,697],"entrance_center_px":423,
                              "arc_limits_px":[367,480],"archived_overall_width_m":plan_span,
                              "archived_approach_width_m":113*plan_pixel_scale,
                              "archived_center_station_m":plan_station,
                              "archive_minus_candidate_center_m":plan_station-xx(2177)},
                   "survey":[{"dataset":ds,"year":year,"url":SURVEY_URL.format(ds),
                              "local_returns":len(f)} for ds,year,f in zip(DATASETS,(2021,2018),flights)]},
        "placement":{"frame":"station eastward from the north edge start, source elevation, outward depth",
                     "wall_to_native_assembled_m":frame.tolist(),"native_origin_east_up_south_m":origin.tolist(),
                     "tile_translation_in_assembled_m":
                         next(t["translation_in_assembled_m"] for t in geom["tiles"] if t["id"]=="r02_c04"),
                     "cut_station_and_elevation_m":cut,"center_station_m":xx(2177),
                     "outer_casing_pick_px":[2035,2319],"wall_shoulder_picks_px":SHOULDER_PX,
                     "top_cap_sill_y_px":[TOP_PX,CAP_PX,SILL_PX],
                     "station_and_vertical_m_per_pixel":[xx(2176)-xx(2177),yy(2209)-yy(2210)],
                     "projected_portal_width_m":openings[1][1]-openings[1][0],
                     "floor_m":yy(SILL_PX),"cap_top_m":yy(CAP_PX),"cap_front_depth_m":cap_front},
        "observed":["Two small columns over entrance with capitals and bases, rectangular sidelights, layered cap, central head panel and sheltered glazed door bank, central upper glazing",
                    "2021 flight strip 604 measures crest surface and near-threshold pad. Older flight resolves the approach.",
                    "Historic plan gives the entrance centerline and front wing width."],
        "assumed":["Single-photo near-frontal horizontal transfer. 2021 landing is a threshold proxy.",
                   "Door-bank setback, side-return thickness, upper glazing setback, stone and bronze colors, carving and moulding simplifications.",
                   "The shell is sealed behind opaque infill. Interior, stair flights, adjacent engaged columns, inscription and fine carving are excluded. Shallow, simplified rosettes and medallions indicate the visible pattern."],
        "unobserved_sides":["Rear face and internal vestibule dimensions","Underside and end profiles of the canopy beyond visible photo cues","Occluded joints behind column and glass"],
        "suppressed_placements":removes,"boundary_crossing_placements":crossing,
        "native_checks":{"cut_chunks_verified":len(replacements),"inside_rays":len(grid),
                         "uncovered_rays":0,"outside_rays_per_chunk":len(controls),
                         "minimum_recess_vs_native_wall_m":float(np.min((start_depth-candidate_depth)[core])),
                         "opening_first_hit_outward_depth_m":open_depth.tolist(),
                         "candidate_solids":sum(map(len,groups.values())),"candidate_triangles":len(candidate),
                         "native_roundtrip_max_error_m":roundtrip},
        "independent_holdouts":{"2021_fit_strip":604,"2021_fit_cap_count":len(fitting),
                                "2021_independent_strip":612,"2021_cap_trials":len(held),
                                "2021_cap_hits":int(cap_hits.sum()),"2021_cap_p90_absolute_error_m":float(np.quantile(cap_errors,.9)),
                                "2018_landing_returns":int(landing.sum()),"2018_landing_median_m":older_sill,
                                "candidate_floor_minus_2018_landing_median_m":yy(SILL_PX)-older_sill,
                                "2018_cap_returns":int(older_cap.sum()),
                                "close_photo_ratio":old_photo_ratio["uc_close_view"],
                                "candidate_sidelight_spacing_over_portal_width":ratio,
                                "absolute_ratio_error":abs(ratio-old_photo_ratio["uc_close_view"])},
    })
    print("Offline native checks passed",len(grid),"interior and",len(controls),"outside rays per chunk;",len(removes),"removed modules and",len(crossing),"trimmed modules")


if __name__ == "__main__":
    main()
