"""Verify the evidence gates and record the scoped merge decision."""
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parents[1] / "ground-photo-campus-v20-verified/Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx"
with BASELINE.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
assert digest == "45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94"
native = json.loads((HERE / "native-readback.json").read_text())
survey = json.loads((HERE / "survey-readback.json").read_text())
owner, mesh = next((i,m) for i,m in enumerate(native["metadata"]) if m["node"] == "r02_c03_wood_8")
assert mesh["walkable"] is False and mesh["key"] == "mesh_02698" and mesh["faces"] == mesh["crop_faces"] == 32
bridge_rows = [row for row in native["rows"] if 0 <= row["station_m"] <= native["bridge_length_m"]]
assert len(native["rows"]) == 336 and len(bridge_rows) == 174
gaps = {}
for lane in (-.55, 0., .55):
    deltas = []
    for row in bridge_rows:
        if row["lane"] != lane:
            continue
        visible, render_owner = next(hit for hit in row["visible"] if 68 < hit[0] < 80)
        collision, floor_owner = next(hit for hit in row["collision"] if 68 < hit[0] < 80)
        assert render_owner == owner and native["metadata"][floor_owner]["node"] == "r02_c03_ground"
        deltas.append(visible - collision)
    gaps[str(lane)] = dict(count=len(deltas), min_m=min(deltas), median_m=statistics.median(deltas), max_m=max(deltas))
assert survey["mapped_waterways"][0]["id"] == 25017127
assert len(survey["flights"]) == 2
for flight in survey["flights"].values():
    assert len(flight["bins"]) == 12
    assert all(any(74.65 < band["median_m"] < 75.15 for band in row["bands"]) for row in flight["bins"])
    assert all(flight["landings"][side]["class_2_count"] > 0 for side in ("east", "west"))
    assert any(row["offset_m"] == -1.5 and row["low_band_count"] > 0 for row in flight["center_transect"])
assert not list(HERE.glob("*.rbxlx"))

receipt = {
    "status": "hold",
    "feature_id": "w109187411",
    "baseline_sha256": digest,
    "merge_spec": {"key": "205-strawberry-creek-life-sciences-bridge", "baseline": str(BASELINE),
                   "patch": None, "patch_sha256": None},
    "changed_nodes": [],
    "existing_visual_node": mesh,
    "observed_checks": {
        "route_ids_east_to_west": native["route_ids"],
        "mapped_crossing_length_m": native["bridge_length_m"],
        "mapped_stream": survey["mapped_waterways"][0],
        "packed_lane_counts_and_steps": native["summary"],
        "visible_minus_collision_in_span_m": gaps,
        "flight_landing_checks": {name: result["landings"] for name,result in survey["flights"].items()}
    },
    "hold_reason": (
        "The wooden strip renders across all 174 in-span probes, while those probes hit terrain for collision. "
        "The existing centerline visible surface steps about 0.406 m at the east join and 0.299 m at the west join. "
        "Both flights show a continuous low band, including outside the existing modeled strip. The returns do not "
        "independently separate a deck from bank or ground returns, or resolve both edges and deck-to-approach seams. "
        "Making the existing strip collidable would introduce its measured join steps, and a replacement would require an unverified span."
    ),
    "evidence_needed": "Independently identifiable deck edges and both deck-to-path seams in site-aligned imagery, survey or a denser under-canopy scan.",
    "limits": ["Offline packed triangle probes with runtime flags. Studio physics and avatar traversal were untested."],
    "evidence": ["native-readback.json", "survey-readback.json", "SOURCES.md"]
}
(HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("Verified frozen SHA-256, two independent flight readbacks, 336 route probes and exact unchanged mesh disposition.")
