"""Write the area 20 handoff from the reproduced local observations."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

out = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())

detail = out.parents[1]
assignment = next(row for row in read(out.parent/"assignments.json") if row["id"]=="20")
inventory = read(out/"inventory.json")
patch = read(out/"bancroft-terrain-cut.json")
buildings = inventory["buildings"]
assert [b["id"] for b in buildings] == assignment["building_ids"]
assert list(inventory["grounds"]) == assignment["tiles"]
assert all(b["exported_visual_nodes"] for b in buildings)
assert patch["probes"]["candidate_buried"]==0
catalog = read(detail/"campus-photo-catalogue-expanded.json")["buildings"]
groups = {}
for b in buildings:
    f = catalog[b["id"]]
    parent = f["parent"]
    tags = b["osm_tags"]
    address = " ".join(tags[k] for k in ("addr:housenumber","addr:street") if k in tags)
    group = groups.setdefault(parent, dict(parent_id=parent, label=b["name"] or address or b["id"],
                                          identity_evidence="Mapped name or address" if b["name"] or address else "Unnamed mapped footprint",
                                          parts=[]))
    group["parts"].append(dict(id=b["id"], role=tags.get("building:part") or ("building outline" if b["id"].startswith("r") else "mapped building footprint"),
        commons_candidates=f.get("candidate_files", []), visual_nodes=b["exported_visual_nodes"],
        tile_id=b["tile"], roof_probes=b["historic_roof_comparison"]))
assert [g["parent_id"] for g in groups.values() if len(g["parts"])>1] == ["r945393"]
receipt = read(detail/"photo-reference/download-receipt.json")["records"]
ihouse = next(r for r in receipt if "r945393.0" in r["features"])
assert sha256((detail/"photo-reference"/ihouse["file"]).read_bytes()).hexdigest()==ihouse["image_sha256"]
ground = []
for tile, row in inventory["grounds"].items():
    ground.append(dict(tile_id=tile, native_ground_elevation_range_m=row["ground_elevation_range_m"],
        mapped_route_types=dict(Counter(r["road_type"] for r in row["mapped_routes"])),
        entrance_nodes_in_catalogue_map=len(row["mapped_entrances"]), osm_tree_points=len(row["osm_tree_points"]),
        native_foliage_triangles=sum(n for k,n in row["surface_triangle_counts"].items() if "_foliage_" in k)))
candidate_manifest = read(detail/"complete/Rebuilt/geometry/manifest.json")
assert {row["id"] for row in candidate_manifest["features"]}.issuperset(assignment["building_ids"])
review = dict(
    area_id="20", area_name="Southeast and Piedmont",
    covered_ids=assignment["building_ids"], tile_ids=assignment["tiles"],
    building_groups=list(groups.values()),
    verified_observations=[
        dict(scope="All assigned mapped IDs", detail="Every assigned ID has a P516 visual node and a frozen audit record. The catalogue groups the International House multiring building and dome under r945393. Its other assigned parents have one mapped ID apiece. Unnamed footprints retain their source identity.", baseline_independent_facade_face_count=sum(b["independent_facade_faces"] for b in buildings)),
        dict(scope="International House", detail="The checked official UC Berkeley photograph shows a round dome above paired tall arches. P516's specialization receipt records preservation of the surveyed dome skin and 114 inferred seam segments. The access project and route guide establish distinct Piedmont frontage and Bancroft access. No sampled map entrance tags occur within the assignment tiles, so the access evidence does not by itself locate doors on the exported wall.",
             sources=[ihouse["url"],"https://capitalstrategies.berkeley.edu/international-house",
                      "https://opt-cdn.berkeley.edu/app/uploads/2022/09/International-House-Temp-Access-Instructions.pdf"],
             photo_sha256=ihouse["image_sha256"]),
        dict(scope="Four-tile grounds", detail="Route counts describe map ways intersecting each tile. Ground elevations and explicit foliage triangle counts come from streamed P516 native meshes. A zero foliage count refers to the named mesh layer. Neither those counts nor the two tagged trees establish real canopy extent.", per_tile=ground),
        dict(scope="Bancroft Steps", detail="Concrete is present on both mapped flights. The western 13-tread flight is fused into the tile concrete batch and has terrain intrusion. The refined 11-tread eastern flight has its own concrete node; all 33 checked tread center and offset probes hit above ground. The campus venue map confirms the named public route.", east_id="w311861382", east_node="r04_c10_concrete_900",
             sources=["https://www.openstreetmap.org/way/311861382","https://storage.googleapis.com/ucb-commencement/documents/Full_Stadium_Commencement_2023.pdf"]),
        dict(scope="Integrated candidate", detail="All 51 IDs occur in the integrated candidate manifest at review time. Its packaged geometry was unavailable during review, so the numeric findings apply to P516.")
    ],
    proposed_changes=[dict(id=patch["feature"], tile_id=patch["tile_id"], change="Locally clear terrain over the existing west Bancroft Steps treads.",
        exact_scope=patch["scope"], numeric_check=patch["probes"], status=patch["status"], artifact="bancroft-terrain-cut.json",
        source_links=["https://www.openstreetmap.org/way/311861380",
                      "https://storage.googleapis.com/ucb-commencement/documents/Full_Stadium_Commencement_2023.pdf"],
        prior_repo_evidence=["research/TRIALS.md#stairs", "research/transfer/stair-surfaces/spacing-transfer.json"],
        source_limit="The 17 older survey cells in the spacing trial test tread profiles. The candidate has no independently surveyed terrain-cut depth. Its heights are relative to the existing P516 concrete.")],
    unresolved_gaps=[
        "Triangulate and reopen the proposed cut against the parent ground and collision meshes. Check visible tread support along both edges, adjacent paving and the exact endpoints before integration. The numeric lowering peaks at about 0.47 m.",
        "Independent matched photography or survey is needed for real tread spacing and endpoint elevations, tree crown positions and extent, and unregistered door and facade locations. The inventory records photo leads without treating them as metric observations.",
        "No area-wide street-level render, full area collision walk, or verification of the compiling candidate's packaged meshes."
    ],
    artifact_paths=["inventory.json","bancroft-readback.json","bancroft-terrain-cut.json","measure.py","finish.py","PLAN.md"],
    verification_command="PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:research/berkeley/accuracy-pilot /private/tmp/worldblox-rohit-test-env-ublrKx/bin/python build/berkeley-campus-detail/area-reviews/20/measure.py",
)
(out/"review.json").write_text(json.dumps(review,ensure_ascii=False,indent=2)+"\n")
