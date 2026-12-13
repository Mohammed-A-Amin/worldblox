"""Replay the North Gate Hall courtyard entry assembly into a packed Roblox place."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name as children, geometry_columns
from worldblox.studio_preview import pack_corners, put_bytes

FEATURE = "w24025048"
TILE = "r00_c04"
HOST = f"{TILE}_{FEATURE}_0_0_0_building-wall-finish"
APPROACH = f"{TILE}_concrete_2"
NODE = f"{TILE}_{FEATURE}_courtyard_entry_joinery"
SCALE = 0.28
# Building outline node 12646825320 and the run toward 12646825327.
ORIGIN = np.array([-129.91895068, -357.34534764])
AXIS = np.array([-0.98762189, 0.15685347])
OUT = np.array([AXIS[1], -AXIS[0]])
SILL = 44.219
SUPPRESS = {
    "facade-w24025048-0-4-0-0",
    "facade-w24025048-0-4-1-0",
    "trim-w24025048-0-4-base-0-0",
    "trim-w24025048-0-4-base-0-1",
}
VALUE = 'Properties/string[@name="Value"]'
WINDOWS = [(-2.02, -.69, 6), (.69, 4.45, 9)]
PHOTO = "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-2/buildings-2/North-Gate-Entrance-Courtyard.jpg?itok=f4xKtZhS"


def load(place):
    tree = ET.parse(place)
    storage = children(tree.getroot())["ReplicatedStorage"]
    payload = children(children(storage)["WorldbloxPreview"])
    manifest = payload["manifest"].find(VALUE)
    return tree, payload, manifest, json.loads(manifest.text), children(payload["Geometry"])


def blob(folder):
    return base64.b64decode("".join(x.findtext(VALUE) for _, x in sorted(children(folder).items())),
                            validate=True)


def positions(info, data):
    return (geometry_columns(info, data)[0].astype(float) + info["center"]) * SCALE


def world(offsets):
    offsets = np.asarray(offsets)
    return offsets[..., :1] * AXIS + offsets[..., 1:] * OUT + ORIGIN


def inspect_host(meta, arrays):
    host, = (r for r in meta["meshes"] if r["node"] == HOST)
    path, = (r for r in meta["meshes"] if r["node"] == APPROACH)
    wall = positions(host, blob(arrays[host["key"]]))
    concrete = positions(path, blob(arrays[path["key"]]))
    local = (wall[..., [0, 2]] - ORIGIN) @ np.array([AXIS, OUT]).T
    wall_plane = (np.max(abs(local[..., 1]), axis=1) < .03)
    nearby = wall[wall_plane]
    if not len(nearby) or nearby[..., 1].max() < SILL + 3.15:
        raise ValueError("Courtyard wall support changed")
    lateral = local[wall_plane, :, 0]
    if lateral.min() > -2.03 or lateral.max() < 4.46:
        raise ValueError("Courtyard wall no longer covers the modeled entry bay")
    near = world([0, .12])
    normal = np.cross(concrete[:, 1] - concrete[:, 0], concrete[:, 2] - concrete[:, 0])
    flat = concrete[normal[:, 1] > 1e-8]
    p = flat[..., [0, 2]]
    if len(p) == 0:
        raise ValueError("Missing approach top faces")
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    q = near - p[:, 0]
    den = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    u = (q[:, 0]*b[:, 1] - q[:, 1]*b[:, 0])/den
    v = (a[:, 0]*q[:, 1] - a[:, 1]*q[:, 0])/den
    match = (u >= 0) & (v >= 0) & (u+v <= 1)
    y = flat[:, 0, 1] + u*(flat[:, 1, 1] - flat[:, 0, 1]) + v*(flat[:, 2, 1] - flat[:, 0, 1])
    if not match.any() or abs(y[match].max() - SILL) > .015:
        raise ValueError("Courtyard entry sill no longer meets the mapped concrete approach")
    return float(y[match].max())


def make_geometry():
    frame, shadow, wood, cap = (138, 104, 85), (43, 48, 47), (104, 73, 59), (167, 149, 131)
    triangles, colors = [], []

    def box(x0, x1, y0, y1, z0, z1, color):
        dimensions = np.array([x1-x0, y1-y0, z1-z0])
        vertices = trimesh.creation.box(extents=dimensions)
        vertices.apply_translation([(x0+x1)/2, (y0+y1)/2, (z0+z1)/2])
        local = vertices.vertices
        xy = world(local[:, [0, 2]])
        points = np.c_[xy[:, 0], local[:, 1]+SILL, xy[:, 1]]
        # The facade basis reverses handedness.
        triangles.extend(points[vertices.faces[:, ::-1]])
        colors.extend([(*color, 255)] * len(vertices.faces))

    for start, end, count in WINDOWS:
        bottom, top = .54, 2.83
        box(start, end, bottom, top, -.035, .031, shadow)
        for x in np.linspace(start, end, count+1):
            bar = .04 if x in (start, end) else .022
            box(x-bar, x+bar, bottom-.06, top+.07, -.025, .085, frame)
        for y in np.linspace(bottom, top, 7):
            box(start-.03, end+.03, y-.025, y+.025, .029, .079, frame)
        box(start-.09, end+.09, bottom-.10, bottom-.035, -.03, .13, wood)
    box(-.63, .63, -.018, 2.2, -.04, .045, wood)
    box(-.51, .51, .57, 2.04, .045, .054, shadow)
    box(-.53, .53, 2.23, 2.79, -.03, .04, shadow)
    for x in [-.57, 0, .57]:
        box(x-.024, x+.024, .58, 2.05, .053, .087, frame)
        box(x-.023, x+.023, 2.23, 2.79, .037, .087, frame)
    for y in [.57, .94, 1.30, 1.67, 2.04, 2.2, 2.79]:
        box(-.57, .57, y-.022, y+.022, .04, .092, frame)
    for x in [-.64, .64]:
        box(x-.053, x+.053, -.018, 2.87, -.028, .15, frame)
    box(.45, .49, .87, 1.05, .08, .117, cap)
    box(-.64, .64, -.026, .018, -.05, .18, cap)
    box(-2.1, 4.54, 2.85, 3.02, -.08, .22, wood)
    for x in np.linspace(-1.97, 4.42, 10):
        box(x-.061, x+.061, 3.00, 3.14, -.065, .74, wood)

    points = np.asarray(triangles) / SCALE
    flat = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
    flat /= np.linalg.norm(flat, axis=1)[:, None]
    bounds = points.min(axis=(0, 1)), points.max(axis=(0, 1))
    center = np.mean(bounds, axis=0)
    packed, counts = pack_corners([
        (points-center, "<f4"),
        (np.repeat(flat[:, None], 3, axis=1), "<f4"),
        (np.zeros((len(points), 3, 2)), "<f4"),
        (np.repeat(np.asarray(colors)[:, None], 3, axis=1), "u1"),
    ])
    return packed, dict(node=NODE, tile=None, chunk=1, center=center.tolist(), counts=counts,
                        faces=len(points), maps={}, doubleSided=False, walkable=False), bounds


def replay_north_gate_hall(source, destination):
    """Write a verified local copy, or update an integration target by passing it twice."""
    source, destination = Path(source), Path(destination)
    tree, payload, manifest, meta, arrays = load(source)
    source_conversion = source.with_name("conversion.json")
    if json.loads(source_conversion.read_text()) != {"place": source.name, **meta}:
        raise ValueError("Input conversion sidecar differs from the packed manifest")
    if meta["metersPerStud"] != SCALE or any(r["node"] == NODE for r in meta["meshes"]):
        raise ValueError("Unexpected scale or North Gate Hall assembly already present")
    path_y = inspect_host(meta, arrays)
    packed, info, (low, high) = make_geometry()
    if np.any(low < meta["bounds"][0]) or np.any(high > meta["bounds"][1]):
        raise ValueError("New joinery lies outside the existing package bounds")
    layouts = [payload["LocalFacadePlacements"], *children(payload["FacadeBatches"]).values()]
    found = set()
    for item in layouts:
        field = item.find(VALUE)
        if field is None or not any(ident in field.text for ident in SUPPRESS):
            continue
        data = json.loads(field.text)
        rows = data["modules"] if isinstance(data, dict) else data
        keep = []
        for row in rows:
            ident = row["id"]
            if ident not in SUPPRESS:
                keep.append(row)
                continue
            if ident in found or row["feature"] != FEATURE or row["wall"] != FEATURE+"-0-4":
                raise ValueError(f"Stock courtyard child changed: {ident}")
            found.add(ident)
        rows[:] = keep
        field.text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    if found != SUPPRESS:
        raise ValueError(f"Missing stock courtyard children: {sorted(SUPPRESS-found)}")
    info["key"] = f"mesh_{len(meta['meshes']):05}"
    if info["key"] in arrays:
        raise ValueError("Native mesh key already in use")
    put_bytes(payload["Geometry"], info["key"], packed)
    meta["meshes"].append(info)
    meta["triangles"] += info["faces"]
    manifest.text = json.dumps(meta, separators=(",", ":"), allow_nan=False)
    with TemporaryDirectory(prefix=".north-gate-", dir=destination.parent) as tmp:
        staged = Path(tmp) / destination.name
        sidecar = Path(tmp) / "conversion.json"
        tree.write(staged, encoding="utf-8", xml_declaration=True)
        sidecar.write_text(json.dumps({"place": destination.name, **meta}, indent=2)+"\n")
        del tree, payload, manifest, arrays
        _, read_payload, _, read_meta, read_arrays = load(staged)
        observed = blob(read_arrays[info["key"]])
        geometries = geometry_columns(info, observed)
        if (read_meta != meta or observed != packed or
                not all(np.isfinite(values).all() for values in geometries)):
            raise ValueError("The packed copy failed native geometry readback")
        # Existing geometry arrays, including unrelated collision, were never modified.
        if any(ident in item.findtext(VALUE, "") for ident in SUPPRESS
               for item in [read_payload["LocalFacadePlacements"],
                            *children(read_payload["FacadeBatches"]).values()]):
            raise ValueError("A replaced facade placement survived native readback")
        conversion = destination.with_name("conversion.json")
        # Publish the place last and restore the previous sidecar if that rename fails.
        prior = conversion.read_bytes() if conversion.exists() else None
        sidecar.replace(conversion)
        try:
            staged.replace(destination)
        except OSError:
            if prior is None:
                conversion.unlink()
            else:
                sidecar.write_bytes(prior)
                sidecar.replace(conversion)
            raise
    return dict(feature=FEATURE, owner=TILE, native_node=NODE, triangles=info["faces"],
                suppressed_ids=sorted(found), native_geometry_sha256=sha256(packed).hexdigest(),
                anchor_osm_node=12646825320, approach_osm_way=1365662133,
                scale_m_per_stud=SCALE, anchor_assembled_xz_m=ORIGIN.tolist(),
                sill_assembled_y_m=SILL, packed_approach_top_assembled_y_m=path_y,
                dimensions_m=dict(door_width=1.26, door_height=2.2, trellis_depth=.74,
                                  window_widths=[round(b-a, 2) for a,b,_ in WINDOWS]),
                photos=[PHOTO, "https://www.berkeley.edu/wp-content/uploads/2024/04/northgatehall.jpg"],
                scope="Map-anchored courtyard door surround, divided-light glazing and timber trellis",
                limitations="Photo-derived proportions are approximate. The existing mapped concrete stairs and collision are retained. The west entrance and roof are outside this patch. Studio was not opened.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error("Use a separate destination for CLI verification.")
    result = replay_north_gate_hall(args.source, args.destination)
    print(json.dumps(result, indent=2))
