"""Double leaf count on the same shoots while preserving the foliage triangle budget."""

from pathlib import Path
import sys

import numpy as np
import trimesh

from leaf_experiment import ROOT, SOURCE, SOURCE_SHA, TREES, material, named_mesh, silhouette, sprig_canopy
from native_esplanade_trees import MEASURED_FRAME, route_clearance
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.studio_preview import pack_compiled_region

sys.path.append(str(ROOT.parent / "48"))
from prototype import decode


OUTLINE = [1, 3, 4, 5, 6, 7]
LEAF_FACES = np.asarray([(0,1,2), (0,2,4), (2,3,4), (0,4,5)])
LEAVES = 162
FAN_POINTS = 9
FAN_TRIANGLES = 8


def limit_to_envelope(vertices, origin, low, high):
    delta = vertices-origin
    room = np.where(delta > 0, high-origin, low-origin)
    ratios = np.divide(room, delta, out=np.full_like(delta, np.inf), where=abs(delta)>1e-12)
    return origin + delta*min(1., float(ratios.min()))


def twice_as_many_blades(previous):
    low, high = previous.bounds
    leaves = previous.vertices[:LEAVES*FAN_POINTS].reshape(18, 9, FAN_POINTS, 3)
    outlines = leaves[:, :, OUTLINE]
    turn = trimesh.transformations.rotation_matrix(np.deg2rad(137.5), [0, 1, 0])[:3, :3]
    additional = []
    for group in outlines:
        for i, leaf in enumerate(group):
            neighbor = group[i+1,0] if i+1 < len(group) else group[i-1,0]
            attachment = .55*leaf[0] + .45*neighbor
            extra = (leaf-leaf[0]) @ turn.T*.91 + attachment
            additional.append(limit_to_envelope(extra, attachment, low, high))
    vertices = np.concatenate([outlines.reshape(-1,6,3), additional]).reshape(-1,3)
    # Keep the exact established canopy extrema if a removed corner held one.
    for axis in range(3):
        indices = [np.argmin(vertices[:,axis]), np.argmax(vertices[:,axis])]
        for index, bound in zip(indices, [low[axis],high[axis]], strict=True):
            if abs(vertices[index,axis]-bound) > .12:
                raise ValueError("Leaf simplification moved a previously established bound")
            vertices[index,axis] = bound
    faces = np.concatenate([LEAF_FACES+i*6 for i in range(LEAVES*2)])
    leaves = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    stems = trimesh.Trimesh(previous.vertices[LEAVES*FAN_POINTS:],
                           previous.faces[LEAVES*FAN_TRIANGLES:]-LEAVES*FAN_POINTS, process=False)
    candidate = material(trimesh.util.concatenate([leaves,stems]))
    if candidate.area_faces.min() < 1e-10 or len(candidate.faces) != len(previous.faces):
        raise ValueError("Density trial produced degenerate blades or changed mesh cost")
    if not np.allclose(candidate.bounds, previous.bounds, atol=1e-9, rtol=0):
        raise ValueError("Density trial changed the canopy envelope")
    return candidate


def run():
    source = trimesh.load_scene(SOURCE, process=False)
    context = trimesh.load_scene(ROOT / "sprigs.glb", process=False)
    render_scene = context.copy()
    candidate = trimesh.Scene()
    old, measures = [], []
    for ident in TREES:
        foliage = f"r02_c05_foliage_{ident}"
        branches = named_mesh(source,f"r02_c05_branches_{ident}")
        original = sprig_canopy(named_mesh(source,foliage), branches, ident)
        dense = twice_as_many_blades(original)
        old.extend([original,branches])
        node_transform, node_key = render_scene.graph[foliage]
        render_scene.delete_geometry([node_key])
        render_scene.add_geometry(dense.copy(), node_name=foliage, geom_name=foliage, transform=node_transform)
        candidate.add_geometry(dense.copy(), node_name=foliage)
        measures.append(dict(tree=ident, faces=[len(original.faces),len(dense.faces)], projections={
            key:[silhouette(original, angle),silhouette(dense, angle)]
            for key,angle in [("frontal",0),("diagonal",np.pi/3)]}))
    render_scene.export(ROOT / "dense-sprigs.glb")
    place = ROOT / "Trial dense sprigs.rbxlx"
    packed = pack_compiled_region(candidate, place, SOURCE_SHA)
    if not all(row["doubleSided"] for row in packed["meshes"]):
        raise ValueError("Native trial lost two-sided leaf surfaces")
    readback = decode(place, np.zeros(3), lambda row: row["doubleSided"])
    new = []
    for index, result in enumerate(measures):
        ident = result["tree"]
        mesh = readback[f"r02_c05_foliage_{ident}"]
        result["readback_bounds_drift_m"] = float(abs(mesh.bounds-old[2*index].bounds).max())
        if result["readback_bounds_drift_m"] > 1e-5 or len(mesh.faces) != len(old[2*index].faces):
            raise ValueError("Native readback changed the canopy envelope or triangle budget")
        reverse = mesh.copy()
        reverse.invert()
        new.extend([mesh,reverse,old[2*index+1]])
    before_two_sided = []
    for mesh in old[::2]:
        reversed_mesh = mesh.copy()
        reversed_mesh.invert()
        before_two_sided.append(reversed_mesh)
    _, scenery, _ = load_map(Grid(), Path(".cache/osm"), building_passages=True)
    clearance = route_clearance(context, scenery, np.asarray(MEASURED_FRAME), [*old,*before_two_sided], new)
    write_json(ROOT / "leaf-density-trial.json", dict(
        input="sprigs", leaf_blades_per_tree=[162,324], faces_per_blade=[8,4],
        triangles_per_tree=2480, results=measures, native=place.name, route=clearance))


if __name__ == "__main__":
    run()
