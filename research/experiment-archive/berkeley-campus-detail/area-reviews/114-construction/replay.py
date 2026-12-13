"""Add a single Café Think louver bank to the packed native campus."""
import base64
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.parsers import expat

import numpy as np
import trimesh

from benchmark_native import geometry_columns
from merge_checked_native import (
    FOLDER, STRING, NAME_END, VALUE, END, additions, field, folder_body,
    group_bytes, node_rows, once, open_mapping, serialized, write_with_edits,
)

ROOT = Path("build/berkeley-campus-detail").resolve()
OUT = Path(__file__).resolve().parent
SURVEY = ROOT.parent / "wall-observability"
FEATURE = "w431329214"
EDGE = FEATURE + "-e0001"
HOST = f"r02_c07_{FEATURE}_0_0_0_building"
NODE = HOST + "-cafe-think-south-louvers"
KEY = "chou_cafe_think_louvers_001"
SCALE = .28
WALL = json.loads((ROOT / "area-reviews/63/review.json").read_text())
ORIGIN = np.array(WALL["assembled_origin_east_up_south_m"])
EDGE_DATA = WALL["candidate_edges"][EDGE]
AXIS = np.array(EDGE_DATA["axis"])
OUTWARD = np.array(EDGE_DATA["outward"])
START = np.array(EDGE_DATA["start"])
# East and west corners on the second-floor plan, with intermediate pier
# faces tightened inward to avoid covering the photographed concrete piers.
PLAN_X = (1932, 1714)
PLAN_BANK_X = (1902, 1846)
LEFT, RIGHT = [
    (PLAN_X[0] - x) / (PLAN_X[0] - PLAN_X[1]) * EDGE_DATA["length_m"]
    for x in PLAN_BANK_X
]
BOTTOM, TOP = 112.78, 113.60


def decode(mapping, row):
    group = group_bytes(mapping, "Geometry", row["key"])
    encoded = re.findall(rb'<string name="Value">([^<]+)', group)
    return geometry_columns(row, base64.b64decode(b"".join(encoded), validate=True))


def local_triangles(mapping, row):
    world = (decode(mapping, row)[0] + row["center"]) * SCALE + ORIGIN
    offsets = world[..., [0, 2]] - START
    return np.stack((offsets @ AXIS, world[..., 1], offsets @ OUTWARD), axis=-1)


def supports(host_triangles, *, require_all):
    wall = host_triangles[(abs(host_triangles[..., 2]) < .012).all(axis=1)]
    contacts = []
    for x in (LEFT + .055, LEFT + (RIGHT - LEFT) * .40, RIGHT - .055):
        for y in (BOTTOM + .05, (BOTTOM + TOP) / 2, TOP - .05):
            hits = []
            for tri in wall:
                ab, ac = tri[1, :2] - tri[0, :2], tri[2, :2] - tri[0, :2]
                matrix = np.column_stack((ab, ac))
                if abs(np.linalg.det(matrix)) < 1e-9:
                    continue
                b, c = np.linalg.solve(matrix, np.array([x, y]) - tri[0, :2])
                if min(b, c, 1 - b - c) >= -1e-7:
                    hits.append(float(tri[:, 2] @ [1 - b - c, b, c]))
            assert (hits or not require_all) and all(-.035 < d < .29 for d in hits)
            contacts.append([x, y, max(hits) if hits else None])
    assert all(depth is not None for _, y, depth in contacts if y < TOP - .06)
    return contacts


def create_mesh():
    pieces = []

    def block(lo, hi, color, slope=0):
        lo, hi = np.array(lo), np.array(hi)
        box = trimesh.creation.box(extents=hi - lo)
        box.vertices += (lo + hi) / 2
        box.vertices[:, 1] -= slope * (box.vertices[:, 2] - lo[2])
        xyz = box.vertices.copy()
        xyz[:, [0, 2]] = START + box.vertices[:, :1] * AXIS + box.vertices[:, 2:] * OUTWARD
        # station-up-outward is left-handed relative to native east-up-south.
        pieces.append((xyz[box.faces[:, ::-1]], color))

    shadow = (10, 13, 14, 255)
    frame = (75, 81, 81, 255)
    aluminum = (132, 142, 144, 255)
    block((LEFT, BOTTOM, -.035), (RIGHT, TOP, .29), shadow)
    for x in (LEFT + .055, LEFT + (RIGHT - LEFT) * .40, RIGHT - .055):
        block((x - .026, BOTTOM, .27), (x + .026, TOP, .405), frame)
    for y in (BOTTOM, TOP - .037):
        block((LEFT, y, .27), (RIGHT, y + .037, .445), frame)
    for y in np.linspace(BOTTOM + .089, TOP - .10, 7):
        block((LEFT + .014, y, .28), (RIGHT - .014, y + .038, .45), aluminum, .20)
    world = np.concatenate([triangles for triangles, _ in pieces])
    points = (world - ORIGIN) / SCALE
    center = (points.min(axis=(0, 1)) + points.max(axis=(0, 1))) / 2
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    areas = np.linalg.norm(normals, axis=1)
    assert np.isfinite(points).all() and (areas > 1e-8).all()
    rgba = np.concatenate([np.tile(color, (len(triangles), 3, 1))
                           for triangles, color in pieces]).astype("u1")
    columns = ((points - center).astype("<f4"),
               np.repeat((normals / areas[:, None])[:, None], 3, axis=1).astype("<f4"),
               np.zeros((*points.shape[:2], 2), dtype="<f4"), rgba)
    tables, indices = [], []
    for column in columns:
        table, index = np.unique(column.reshape(-1, column.shape[-1]), axis=0, return_inverse=True)
        tables.append(table)
        indices.append(index.reshape(-1, 3))
    blob = b"".join(table.tobytes() for table in tables)
    blob += np.stack(indices, axis=2).astype("<u2").tobytes()
    row = dict(node=NODE, key=KEY, tile=None, chunk=1, center=center.tolist(),
               counts=[len(table) for table in tables], faces=len(points), maps={},
               doubleSided=False, walkable=False)
    encoded = base64.b64encode(blob)
    assert len(encoded) <= 65536
    group = (FOLDER + KEY.encode() + NAME_END + b"</Properties>" +
             STRING + b"00000" + NAME_END + VALUE + encoded +
             NAME_END + b"</Properties>" + END + END)
    return row, group, world, rgba


def compare_preserved_bytes(base, candidate, edits):
    src_pos = dst_pos = 0
    for start, end, patch in sorted(edits):
        next_pos = dst_pos + start - src_pos
        for i in range(0, start - src_pos, 4 << 20):
            size = min(4 << 20, start - src_pos - i)
            assert base[src_pos + i:src_pos + i + size] == candidate[dst_pos + i:dst_pos + i + size]
        assert candidate[next_pos:next_pos + len(patch)] == patch
        src_pos, dst_pos = end, next_pos + len(patch)
    assert len(base) - src_pos == len(candidate) - dst_pos
    for i in range(0, len(base) - src_pos, 4 << 20):
        size = min(4 << 20, len(base) - src_pos - i)
        assert base[src_pos + i:src_pos + i + size] == candidate[dst_pos + i:dst_pos + i + size]


def main():
    base = once(ROOT / "ground-photo-campus-v14-verified")
    candidate = OUT / "Berkeley Campus - Chou Hall Courtyard Louvers.rbxlx"
    work = candidate.with_suffix(".partial")
    assert not candidate.exists() and not work.exists()
    spec = {"key": "114-chou", "nodes": rf"^{NODE}$", "placements": rf"^{FEATURE}$"}
    evidence = {}
    for flight in ("primary_lidar", "evaluation_only_lidar"):
        path = SURVEY / f"{flight}.npz"
        with np.load(path, allow_pickle=False) as data:
            p = data[EDGE]
        run = (p[:, 0] >= LEFT) & (p[:, 0] <= RIGHT)
        ground = p[run & (p[:, 1] > 0) & (p[:, 1] < 2.9) & (p[:, 3] == 2)]
        ledge = p[run & (p[:, 1] > .35) & (p[:, 1] < .90)
                  & (abs(p[:, 2] - 113.92) <= .05) & (p[:, 3] != 2)]
        evidence[flight] = {"ground_count": len(ground),
                            "ground_elevation_m_q10_q50_q90": np.quantile(ground[:, 2], [.1, .5, .9]).tolist(),
                            "overhang_returns_station_depth_navd88_m": ledge[:, :3].tolist()}
    assert len(evidence["evaluation_only_lidar"]["overhang_returns_station_depth_navd88_m"]) >= 4
    for photo in WALL["photos"]:
        assert sha256(Path(photo["path"]).read_bytes()).hexdigest() == photo["replay_image_sha256"]
    row, group, world, rgba = create_mesh()
    try:
        with open_mapping(base) as original:
            start, end, meta = field(original, "manifest")
            assert meta["metersPerStud"] == SCALE
            assert json.loads(base.with_name("conversion.json").read_text()) == {"place": base.name, **meta}
            by_node = node_rows(meta)
            wall = by_node[HOST + "-wall-finish", 1]
            collision = by_node["Collision-" + HOST, 1]
            contacts = supports(local_triangles(original, wall), require_all=False)
            collision_contacts = supports(local_triangles(original, collision), require_all=True)
            assert (NODE, 1) not in by_node and KEY not in {r["key"] for r in meta["meshes"]}
            updated = {**meta, "meshes": [*meta["meshes"], row], "triangles": meta["triangles"] + row["faces"]}
            assert updated["triangles"] == sum(r["faces"] for r in updated["meshes"])
            insert = folder_body(original, "Geometry")
            edits = [(start, end, serialized(updated)), (insert, insert, group)]
            write_with_edits(original, work, edits)
            with open_mapping(work) as after:
                compare_preserved_bytes(original, after, edits)
                digest = sha256()
                parser = expat.ParserCreate()
                for pos in range(0, len(after), 4 << 20):
                    block = after[pos:pos + (4 << 20)]
                    parser.Parse(block, False)
                    digest.update(block)
                parser.Parse(b"", True)
                packed = field(after, "manifest")[2]
                assert packed == updated
                columns = decode(after, row)
                error = float(abs((columns[0] + row["center"]) * SCALE + ORIGIN - world).max())
                assert error < 1e-5 and np.array_equal(columns[3], rgba)
                edits_test, inserted, images, audit = additions(
                    deepcopy(meta), meta, packed, original, original, after, spec
                )
                assert not edits_test and not images and len(inserted) == len(audit) == 1
                assert audit[0]["node"] == NODE and audit[0]["faces_after"] == row["faces"]
            base_hash = sha256(original).hexdigest()
            collision_hash = sha256(group_bytes(original, "Geometry", collision["key"])).hexdigest()
            wall_hash = sha256(group_bytes(original, "Geometry", wall["key"])).hexdigest()
        receipt = {
            "status": "native_mesh_verified", "feature_id": FEATURE, "survey_edge": EDGE,
            "baseline": str(base), "baseline_sha256": base_hash, "base_sha256": base_hash,
            "candidate_path": str(candidate), "place_sha256": digest.hexdigest(),
            "candidate_sha256": digest.hexdigest(), "native_node": NODE,
            "affected_node_names": [NODE], "recipe_keys": [KEY], "retired_procedural_child_ids": [],
            "faces_added": row["faces"], "merge_spec": {**spec, "baseline": str(base),
                "patch": str(candidate), "patch_sha256": digest.hexdigest()},
            "merge_dry_run": audit, "sources": {
                "plan": {"url": "https://newbuilding.haas.berkeley.edu/ChouHall-DonorBrochure_FINAL.pdf#page=4",
                         "page": 4, "render_width_px": 2000, "plan_east_west_x_px": list(PLAN_X),
                         "bank_east_west_x_px": list(PLAN_BANK_X),
                         "pdf_sha256": sha256((OUT / "chou-brochure.pdf").read_bytes()).hexdigest()},
                "photos": [{k: photo[k] for k in ("url", "path", "replay_image_sha256", "view")}
                           for photo in WALL["photos"]],
                "survey": WALL["survey_metadata_urls"], "local_survey": str(SURVEY),
                "prior_wall_registration": str(ROOT / "area-reviews/63/review.json")
            },
            "geometry": {
                "station_m": [LEFT, RIGHT], "width_m": RIGHT - LEFT,
                "navd88_elevation_m": [BOTTOM, TOP], "outward_depth_m": [-.035, .45],
                "slat_count": 7, "slat_depth_m": .17, "modeled_assembly_height_m": TOP - BOTTOM,
                "observations": [
                    "Berkeley Haas plan marks Café Think on the east end of the courtyard-facing second floor. The drawn façade spans about 218 px between the mapped corners; the chosen bay spans 56 px.",
                    "The two south-facing photos show aluminum horizontal blades in front of a dark glazed transom, directly below the overhang. The close-up shows a thin intermediate upright and blade reveals.",
                    "The independent 2018 returns form a band near 113.92 m NAVD88 around 0.43–0.79 m outward. Interpreted as the overhang line, it controls the photo-proportioned screen below it. Primary survey provides ground context."
                ],
            },
            "physical_contact": {"wall_finish_mesh_key": wall["key"], "wall_finish_packed_sha256": wall_hash,
                "collision_mesh_key": collision["key"], "collision_packed_sha256": collision_hash,
                "wall_finish_contacts_station_elevation_depth_m": contacts,
                "collision_contacts_station_elevation_depth_m": collision_contacts,
                "assembly_walkable": False, "assembly_collision_proxy": False,
                "attachment": "The backing crosses the closed native collision shell at all nine checked points. The wall finish provides contact at the two lower elevations of each support. Upper samples with a visual opening are recorded as null. All blades overlap the backing and uprights."},
            "survey_readback": evidence,
            "verification": {"command": "/private/tmp/worldblox-rohit-test-env-ublrKx/bin/python " + str(Path(__file__).resolve()),
                "max_vertex_readback_error_m": error,
                "passed": ["base manifest matches v14 conversion sidecar", "all unchanged XML ranges byte-identical",
                           "full candidate is well-formed XML", "mesh index/attribute decode and color readback",
                           "station/elevation wall and collision contact checks", "merge_checked_native.additions dry run",
                           "base and candidate SHA-256 computed"],
                "limitations": "Offline verification. Roblox Studio was not run."},
            "held_details": [
                "Doorway thresholds, storefront glaze and surrounding planted terraces need more control and were not reconstructed.",
                "The louver envelope is plan- and photo-proportioned. The overhang interpretation, louver setback, blade profile and paint values are approximations. The backing renders as a dark opaque transom."
            ],
        }
        work.replace(candidate)
        (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"candidate": str(candidate), "sha256": digest.hexdigest(),
                          "faces": row["faces"], "error_m": error, "merge": audit}))
    finally:
        work.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
