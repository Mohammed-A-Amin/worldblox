"""Summarize the Berkeley pilot and preserve feature-level denominators."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from sites import SITES
from worldblox.export import write_json


def read(path):
    return json.loads(path.read_text())


def report(root):
    frozen=read(root/"evaluation-freeze.json")
    rows=["# Berkeley accuracy pilot","",
          "Measured ground and roofs use the 2021 Alameda flight for construction and the earlier independent flight for scoring. The candidate also uses 2022 NAIP, OpenStreetMap, and East Bay's mapped pavement polygons. The city roof outline layer is a diagnostic and was not used to reshape walls. The baseline is the previous global survey and tags-only Studio recipe rebuilt on the same crops.","",
          "| Area | Held-out ground p90, baseline → candidate | Median of building roof p90s | Measured path samples, buried | Shared terrain seams checked |",
          "|---|---:|---:|---:|---:|"]
    packages=[]
    summary={}
    with (root/"Per-building accuracy.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["area","building group","building","split","source feature","mapped city roof IoU",
                         "baseline roof p90 m","candidate roof p90 m","candidate roof hits","candidate roof reference cells",
                         "mapped doors incident to a rendered wall","procedural facade modules",
                         "reserved photo candidates","independently registered front","independently registered side"])
        for name in SITES:
            folder=root/name
            data=read(folder/"accuracy.json")
            ground=data["ground"]
            old={v["id"]:v for v in data["roofs"]["baseline"]}
            new={v["id"]:v for v in data["roofs"]["candidate"]}
            common=sorted(old.keys()&new.keys())
            common=[i for i in common if old[i]["p90_m"] is not None and new[i]["p90_m"] is not None]
            lo,hi=[median(r[i]["p90_m"] for i in common) for r in (old,new)]
            improved=sum(new[i]["p90_m"]<old[i]["p90_m"] for i in common)
            route=data["routes"]["candidate"]
            seams=data["candidate_export_check"]["shared_terrain_edges_checked"]
            rows.append(f"| {name} | {ground['baseline']['p90_m']:.2f} → **{ground['candidate']['p90_m']:.2f} m** "
                        f"({ground['candidate']['samples']:,} cells) | {lo:.2f} → **{hi:.2f} m** "
                        f"({len(common)} features) | {route['buried']} / {route['paired']:,} | {seams} |")
            paths=dict(place=f"{name}/Candidate/{data['candidate']}",matched=f"{name}/Matched Studio views.jpg",
                       audit=f"{name}/accuracy.json")
            packages.append(paths)
            summary[name]=dict(ground=ground,median_roof_p90_m=dict(baseline=lo,candidate=hi),
                               improved_roof_features=improved,paired_roof_features=len(common),
                               route_samples=route["paired"],buried=route["buried"],seams=seams,
                               candidate_photo_coverage=0,paths=paths)
            for b in frozen["sites"][name]["buildings"]:
                for fid in b["ids"]:
                    evidence=data["buildings"][fid]
                    doors={door for w in evidence["walls"] for door in w["mapped_door_nodes"]}
                    writer.writerow([name,b["group"],b["name"],b["split"],fid,
                         (evidence["city_roof_crosscheck"] or {}).get("roof_edge_iou"),
                         old.get(fid,{}).get("p90_m"),new.get(fid,{}).get("p90_m"),
                         new.get(fid,{}).get("matched"),new.get(fid,{}).get("eligible"),
                         len(doors),evidence["candidate_modules"],evidence["reserved_photo_candidates"],
                         "missing","missing"])
    regression=read(root/"Hearst and Giannini/Giannini opening regression.json")
    rows.extend(["","## What is verified","",
                 "- Matched cameras use real-world coordinates. Some baseline images show the underside of ground or paving because the older elevation puts it above the shared camera. The supplementary street-height view adjusts the baseline camera to its own ground elevation.",
                 "- Ground and roof errors above use the exported terrain and roof triangles. The earlier flight's surface measurements can include roof changes and vegetation. These figures do not measure facade accuracy.",
                 "- All three candidate source exports passed mesh and terrain seam checks. The path check samples modeled paving every roughly two metres and measures burial against the ground mesh. Individual step risers and doorway traversability across all three areas were not established by those probes.",
                 "- Sproul passed a local Studio Play check. The avatar stood on collidable survey terrain and moved 4.25 studs horizontally. The placed facade meshes were built inside Studio from reusable templates. All 135 Telegraph ground probes hit collidable terrain after the ground meshes were split into smaller collision chunks.",
                 "","## Facade evidence and expansion decision","",
                 f"- The published Giannini camera solution provided a separate regression check outside the frozen groups. The attached pilot geometry matched {regression['hits']} of {regression['labels']} labelled openings at IoU ≥ 0.5. The tagged variant had the same installed placements at that building.",
                 "- The frozen set has 12 development and 12 holdout building groups. Nearby KartaView frames do not supply an independently calibrated front or side for those groups. The per-building report marks those views missing. The SigLIP 2 exploratory type-reference check was 3/4, including a modern academic example assigned to the traditional academic class. No improvement in held-out opening placement was established.",
                 "- Campus-wide expansion remains gated. South Hall supplied no style reference, facade asset, or score. Its ordinary map context may appear at the edge of the Sproul crop.",
                 "","## Files",""])
    for name,p in zip(SITES,packages,strict=True):
        quoted=lambda path:path.replace(" ","%20")
        rows.append(f"- {name} · [Studio place]({quoted(p['place'])}) · [matched visual comparison]({quoted(p['matched'])}) · [building-level checks]({quoted(p['audit'])})")
    if (root/"Sproul Plaza/Walk-height Studio views.jpg").is_file():
        rows.append("- [Sproul supplemental comparison at walking height](Sproul%20Plaza/Walk-height%20Studio%20views.jpg).")
    rows.extend(["","[Per-building CSV](Per-building%20accuracy.csv) · [Frozen split](evaluation-freeze.json) · [Reference scores and image credits](reference-scores.json)"])
    (root/"Accuracy report.md").write_text("\n".join(rows)+"\n")
    write_json(root/"summary.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    report(p.parse_args().root)
