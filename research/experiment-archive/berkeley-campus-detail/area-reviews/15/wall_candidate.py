"""Build a one-segment retaining-wall trial and grade native vs augmented section hits."""
import hashlib
import json
from math import hypot
from pathlib import Path

from inspect_native import META, PLACE, stream_native, triangles
from probe import OSM, hits, line_samples, mapper, read

WAY = 1323968565
TILE = "r03_c07"
HERE = Path(__file__).parent


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def main():
    meta = read(META)
    origin = meta["assembled_origin_east_up_south_m"]
    elements = read(OSM)["elements"]
    way = next(e for e in elements if e["type"] == "way" and e["id"] == WAY)
    assert way["tags"]["barrier"] == "retaining_wall"
    project = mapper(meta["bounds_wsen"], meta["height_m"])
    node_ids = way["nodes"][:2]
    nodes = {e["id"]: e for e in elements if e["type"] == "node" and e["id"] in node_ids}
    a, b = [project(nodes[n]["lon"], nodes[n]["lat"]) for n in node_ids]
    dx, dz = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dz)
    nx, nz = -dz / length, dx / length

    native, _ = stream_native(PLACE, set())
    entries = [e for e in native["meshes"] if e["node"].startswith(TILE + "_") and
               e["node"].split("_")[2] in {"ground", "concrete", "pavers", "asphalt", "brick", "metal", "wood"}]
    _, blobs = stream_native(PLACE, {e["key"] for e in entries})
    ground, hardscape = [], []
    for entry in entries:
        mesh = triangles(entry, blobs[entry["key"]], native["metersPerStud"], origin)
        (ground if entry["node"].endswith("_ground") else hardscape).extend(mesh)

    thickness = .24
    all_nodes = {e["id"]: e for e in elements if e["type"] == "node"}
    nearby_routes = {}
    for element in elements:
        if element["type"] != "way" or element.get("tags", {}).get("highway") not in {
            "footway", "path", "pedestrian", "steps", "service"
        }:
            continue
        polyline = [project(all_nodes[n]["lon"], all_nodes[n]["lat"])
                    for n in element["nodes"] if n in all_nodes]
        if not polyline:
            continue
        distance = float("inf")
        for x, z in line_samples(polyline, .1):
            t = max(0, min(1, ((x-a[0])*dx + (z-a[1])*dz) / length**2))
            distance = min(distance, hypot(x-a[0]-t*dx, z-a[1]-t*dz))
        if distance < 10:
            nearby_routes[str(element["id"])] = distance
    print("Nearby mapped route centerline distances", nearby_routes)

    sections = []
    vertices, faces = [], []
    for i in range(15):
        fraction = i / 14
        x, z = a[0] + fraction * dx, a[1] + fraction * dz
        side_hits = [
            max(hits(ground, x + distance * nx, z + distance * nz))
            for distance in (-1.5, 1.5)
        ]
        center = max(hits(ground, x, z))
        baseline = max(hits(hardscape, x, z), default=None)
        top = max(center, *side_hits) + .12
        bottom = min(center, *side_hits) - .15
        sections.append(dict(east_south_m=[x, z], terrain_m=center, terrain_sides_m=side_hits,
                             native_hardscape_m=baseline, trial_top_m=top,
                             exposed_trial_at_center_m=top-center))
        for elevation in (bottom, top):
            for side in (-.5, .5):
                vertices.append((x + side * thickness * nx, elevation, z + side * thickness * nz))
        if i:
            previous, current = (i - 1) * 4, i * 4
            for u, v in ((0, 1), (1, 3), (3, 2), (2, 0)):
                faces.extend(((previous+u, current+u, current+v), (previous+u, current+v, previous+v)))
    faces += [(0, 1, 3), (0, 3, 2), (56, 59, 57), (56, 58, 59)]
    trial = [tuple(vertices[i] for i in face) for face in faces]
    for section in sections:
        x, z = section["east_south_m"]
        levels = list(hits(trial, x, z))
        section["trial_mesh_top_hit_m"] = max(levels) if levels else None
    paired = [s for s in sections if s["trial_mesh_top_hit_m"] is not None]
    print("segment length", length, "paired", len(paired))
    for s in sections:
        print(round(s["terrain_sides_m"][1]-s["terrain_sides_m"][0], 3),
              s["native_hardscape_m"], round(s["exposed_trial_at_center_m"],3))
    assert len(paired) == len(sections)
    assert all(abs(s["trial_mesh_top_hit_m"] - s["trial_top_m"]) < 1e-6 for s in paired)
    receipt = dict(id=f"w{WAY}-segment-01", tile=TILE, osm_node_ids=node_ids,
                   source_links=[f"https://www.openstreetmap.org/way/{WAY}"],
                   source_sha256={str(path): digest(path) for path in (OSM,META,PLACE)},
                   source_tags=way["tags"], length_m=length, trial_thickness_m=thickness,
                   transform=dict(frame="absolute local east/up/south meters", assembled_origin_m=origin,
                                  scale_m_per_stud=native["metersPerStud"],
                                  place_studs="(vertex_m - assembled_origin_m) / scale_m_per_stud"),
                   sections=sections,
                   nearby_route_centerline_distance_m_sample_step_0_1_m=nearby_routes,
                   native_hardscape_mesh_keys=[e["key"] for e in entries if not e["node"].endswith("_ground")],
                   status="trial only; thickness and cap offset are approximations; current wall appearance unverified")
    (HERE / "wall-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (HERE / "hertz-east-retaining-wall.obj").write_text(
        "# Absolute east/up/south meters\n" +
        "".join("v %.9f %.9f %.9f\n" % v for v in vertices) +
        "".join("f %d %d %d\n" % tuple(i+1 for i in f) for f in faces))


if __name__ == "__main__":
    main()
