"""Compare equal-cost broadleaf surfaces with the current production foliage lobes."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from worldblox.export import write_json
from worldblox.studio_preview import pack_compiled_region


ROOT = Path(__file__).resolve().parent
PINNED = ROOT.parent / "48"
SOURCE = PINNED / "esplanade-after.glb"
SOURCE_SHA = "e0f20b3b42b4d4422d4c76409ff3b6e6db67dc8d2e6a72a609ea29d5104072c4"
PHOTO = "https://storage.googleapis.com/campaign-identity/documents/L15641_Campaign-Volunteer-Handbook-v4.pdf#page=4"
TREES = ("n2440326499", "n2440326525", "n2440326565")
LEAF = np.array([(0,-.52),(-.33,-.34),(-.53,-.06),(-.22,.11),
                 (0,.62),(.22,.11),(.53,-.06),(.33,-.34)])
MAT = trimesh.visual.material.PBRMaterial(name="shared leaf green", baseColorFactor=[105,142,63,255],
                                          roughnessFactor=.82, metallicFactor=0., doubleSided=True)


def material(mesh):
    mesh.visual = trimesh.visual.texture.TextureVisuals(material=MAT)
    return mesh


def fan(points):
    disk = np.column_stack((np.zeros(len(LEAF), dtype=int), np.arange(1,9), [*range(2,9),1]))
    faces = np.concatenate([disk+k*(len(LEAF)+1) for k in range(len(points))])
    return trimesh.Trimesh(vertices=np.concatenate(points), faces=faces, process=False)


def leaf_blade(center, rng, size):
    normal = rng.normal(size=3)
    normal[1] = abs(normal[1]) + .25
    normal /= np.linalg.norm(normal)
    reference = np.array([1,0,0]) if abs(normal[0]) < .8 else np.array([0,0,1])
    a = np.cross(normal, reference)
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    angle = rng.uniform(0, 2*np.pi)
    x = np.cos(angle)*a + np.sin(angle)*b
    z = np.cross(normal, x)
    shape = LEAF * rng.uniform(.90, 1.12, (len(LEAF), 2))
    bend = rng.uniform(-.04,.06)*size
    edge = center + shape[:,0,None]*(size*x) + shape[:,1,None]*(size*1.21*z)
    edge += (2*shape[:,0]**2 - .6*shape[:,1])[:,None]*bend*normal
    return np.vstack([center, edge])


def leaf_canopy(old, ident, *, with_cores=False):
    rng = np.random.default_rng(int.from_bytes(sha256(ident.encode()).digest()[:8], "big"))
    lobes = sorted(old.split(only_watertight=False), key=lambda item: tuple(item.bounds[0]))
    if len(lobes) != 18 or len(old.faces) != 1440:
        raise ValueError("The production tree crown no longer uses the measured 18 lobes")
    leaf_triangles = len(LEAF)
    blades_per_lobe = len(old.faces) // (len(lobes)*leaf_triangles)
    points, cores = [], []
    for index, lobe in enumerate(lobes):
        low, high = lobe.bounds
        patch_center = (low+high)/2
        width, height, depth = high-low
        if with_cores and index % 3 != 2:
            core = trimesh.creation.icosphere(subdivisions=0)
            core.apply_scale((width*.40, height*.33, depth*.40))
            core.apply_translation(patch_center)
            cores.append(core)
        n = ((8 if index % 3 != 2 else 9) if with_cores else blades_per_lobe)
        for _ in range(n):
            ray = rng.normal(size=3)
            ray /= np.linalg.norm(ray)
            offset = ray*rng.uniform(.28,.60)*[width*1.24,height*.54,depth*1.24]
            boost = 1.15 if with_cores else 1.
            blade_size = np.clip(boost*rng.uniform(.37,.63)*np.sqrt(width*depth), .13,.44)
            points.append(leaf_blade(patch_center+offset, rng, blade_size))

    blades = fan(points)
    result = trimesh.util.concatenate([blades, *cores])
    old_low, old_high = old.bounds
    low, high = result.bounds
    result.vertices = (result.vertices-low)*(old_high-old_low)/(high-low)+old_low
    return material(result)


def tapered_shoot(start, end, radius):
    axis = end-start
    length = np.linalg.norm(axis)
    if length < .001:
        raise ValueError("An authored shoot has no length")
    theta = np.arange(3)*2*np.pi/3
    vertices = np.vstack([np.c_[radius*np.cos(theta), radius*np.sin(theta), np.zeros(3)], [0,0,length]])
    faces = [(2,1,0), (0,1,3), (1,2,3), (2,0,3)]
    shoot = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    shoot.apply_transform(trimesh.geometry.align_vectors([0,0,1], axis / length))
    shoot.apply_translation(start)
    return shoot


def sprig_canopy(old, branches, ident):
    rng = np.random.default_rng(int.from_bytes(sha256(ident.encode()).digest()[:8], "big"))
    knots = np.array([part.bounds.mean(axis=0) for part in branches.split(only_watertight=False)
                     if len(part.faces) == 80])
    lobes = sorted(old.split(only_watertight=False), key=lambda item: tuple(item.bounds[0]))
    if len(knots) != 6 or len(lobes) != 18:
        raise ValueError("The trial requires the original modeled branch heads and lobes")
    points, shoots = [], []
    for lobe in lobes:
        low, high = lobe.bounds
        width, height, depth = high-low
        c = (low+high)*.5
        nearest = int(np.argmin(np.linalg.norm((knots-c)*[1,.35,1], axis=1)))
        root = knots[nearest]
        stem = c + rng.uniform([-.24*width,-.30*height,-.24*depth],[.24*width,-.19*height,.24*depth])
        tip = c + rng.uniform([-.33*width,.18*height,-.33*depth],[.33*width,.32*height,.33*depth])
        shoots.append((root, stem, tip))
        for t in np.linspace(.04,.98,9):
            anchor = stem + (tip-stem)*float(t)
            size = np.clip(rng.uniform(.54,.77)*np.sqrt(width*depth),.15,.47)
            blade = leaf_blade(anchor,rng,size)
            points.append(blade-blade[1]+anchor)
    blades = fan(points)
    lo, hi = blades.bounds
    low, high = old.bounds
    fit = lambda vertices: (vertices-lo)*(high-low)/(hi-lo)+low
    blades.vertices = fit(blades.vertices)
    wood = []
    for root, stem, tip in shoots:
        stem, tip = fit(np.array([stem,tip]))
        wood.extend((tapered_shoot(root,stem,.024), tapered_shoot(stem,tip,.016)))
    shoots_mesh = trimesh.util.concatenate(wood)
    shoots_mesh.vertices = np.clip(shoots_mesh.vertices, low, high)
    return material(trimesh.util.concatenate([blades, shoots_mesh]))


def silhouette(mesh, azimuth):
    left = np.array([np.cos(azimuth), 0, np.sin(azimuth)])
    triangles = mesh.triangles
    polygons = shapely.polygons(np.stack((triangles @ left, triangles[:,:,1]), axis=-1))
    image = shapely.union_all(polygons[shapely.area(polygons) > 1e-8], grid_size=.00025)
    envelope = shapely.box(*image.bounds)
    return dict(area_m2=float(image.area), coverage=float(image.area/envelope.area),
                edge_m_per_square_m=float(image.length/image.area),
                holes=sum(len(part.interiors) for part in shapely.get_parts(image)))


def named_mesh(scene, node):
    transform, key = scene.graph[node]
    return scene.geometry[key].copy().apply_transform(transform)


def run():
    if sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("The source matched crown mesh changed")
    scene = trimesh.load_scene(SOURCE, process=False)
    world = trimesh.load_scene(PINNED / "esplanade-context-after.glb", process=False)
    outputs = {name:trimesh.Scene() for name in ("lobes", "leaves", "leaves-and-cores", "sprigs")}
    for node in world.graph.nodes_geometry:
        if node.split("_")[2] in {"ground", "grass", "brick", "asphalt", "concrete", "pavers", "w1013163515"}:
            surface = named_mesh(world, node)
            for output in outputs.values():
                output.add_geometry(surface.copy(), node_name=node)
    candidates = {name:trimesh.Scene() for name in outputs if name != "lobes"}
    results = []
    for ident in TREES:
        for role in ("bark", "branches"):
            node = f"r02_c05_{role}_{ident}"
            bark = named_mesh(scene, node)
            for output in outputs.values():
                output.add_geometry(bark.copy(), node_name=node)
        name = f"r02_c05_foliage_{ident}"
        crown = material(named_mesh(scene, name))
        branch = named_mesh(scene, f"r02_c05_branches_{ident}")
        variants = {"lobes":crown, "leaves":leaf_canopy(crown, ident),
                    "leaves-and-cores":leaf_canopy(crown, ident, with_cores=True),
                    "sprigs":sprig_canopy(crown, branch, ident)}
        for variant, mesh in variants.items():
            miss = float(np.max(np.abs(crown.bounds-mesh.bounds)))
            if miss > 1e-7 or len(crown.faces) != len(mesh.faces):
                raise ValueError(f"Leaf variant escaped the bounds or budget for {ident}")
            outputs[variant].add_geometry(mesh, node_name=name)
            if variant in candidates:
                candidates[variant].add_geometry(mesh.copy(), node_name=name)
        projections = {kind:{variant:silhouette(mesh, angle) for variant, mesh in variants.items()}
                       for kind,angle in [("frontal",0),("diagonal",np.pi/3)]}
        results.append(dict(tree=ident, faces={variant:len(mesh.faces) for variant, mesh in variants.items()},
                            envelope_m=crown.bounds.tolist(), projections=projections))
    for name, model in outputs.items():
        model.export(ROOT / f"{name}.glb")
    native = {}
    for name, candidate in candidates.items():
        place = ROOT / f"Trial {name}.rbxlx"
        emitted = pack_compiled_region(candidate, place, SOURCE_SHA)
        if sum(row["faces"] for row in emitted["meshes"]) != 4320 or not all(row["doubleSided"] for row in emitted["meshes"]):
            raise ValueError("The native test changed the measured triangle count or leaf-sidedness")
        native[name] = dict(faces=4320, chunks=len(emitted["meshes"]), path=place.name)
    write_json(ROOT/"leaf-trial.json", dict(photo_reference=PHOTO, source_sha256=SOURCE_SHA, results=results,
               native=native,
               notes="The three production branch and stem meshes are identical. Foliage shares one material in the visual comparison. Blade placements and current leaf density are procedural."))


if __name__ == "__main__":
    run()
