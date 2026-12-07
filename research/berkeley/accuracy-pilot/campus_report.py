"""Summarize measured facade and roof results from the Berkeley pilot."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from urllib.parse import quote

from sites import SITES


def read(path):
    return json.loads(path.read_text())


def report(output):
    data=read(output/"campus-freeze.json")
    library=read(output/"facade-catalog.json")
    references=read(output/"reference-manifest.json")
    budget=read(output/"reference-budget.json")
    style=read(output/"style-evaluation.json")["evaluation"]
    figures=Counter()
    per_building=[]
    sample=[r for r in references["sample"] if r["split"]=="development"]
    sample_mix=Counter(r["stratum"] for r in sample)
    verified_mix=Counter(r["stratum"] for r in sample if r["verified"])
    population_mix=Counter(r["stratum"] for r in data["population"])
    locations=[]
    dwinelle=None
    for name in SITES:
        site=output/name
        record=read(site/"accuracy.json")
        roof=record["geometry"]["paired_roofs"]
        if name=="Sproul Plaza":
            dwinelle=roof.get("r18934")
        foundations=record["geometry"]["foundation_totals"]
        walls_by_feature={}
        for wall in read(site/"recipe.json")["walls"]:
            walls_by_feature.setdefault(wall["feature"],[]).append(wall)
        for row in record["roof_decisions"]:
            fid=row["id"]
            walls=walls_by_feature.get(fid,[])
            pair=roof.get(fid,{})
            per_building.append(dict(
                site=name,id=fid,name=row["name"],generated_walls=len(walls),
                families=", ".join(sorted({wall["profile"] for wall in walls})),
                modules=sum(wall["modules"] for wall in walls),
                rejected_by_support=sum(wall["rejected_by_wall_support"] for wall in walls),
                paired_roof_sites=pair.get("paired"),old_roof_p90_m=pair.get("before_p90_m"),
                roof_p90_m=pair.get("after_p90_m"),metric_holdout_opening_walls=0,
            ))
        studio_receipt=site/"Studio views/studio-audit.json"
        studio=read(studio_receipt) if studio_receipt.exists() else {}
        figures["unsupported"]+=len(record["unsupported_modules"])
        figures["paired_foundation"]+=foundations.get("common",0)
        figures["foundations_lost"]+=foundations.get("lost",0)
        figures["new_gaps"]+=foundations.get("new_gaps",0)
        figures["changed_entry_meshes"]+=len(record["geometry"]["changed_mapped_door_meshes"])
        figures["rendered_cameras"]+=len(studio.get("Baseline",{}).get("shots",[]))
        figures["paired_roof_sites"]+=sum(r["paired"] for r in roof.values())
        figures["holdout_roofs"]+=sum(bool(r["paired"]) for r in roof.values())
        figures["roof_improvements_gt5cm"]+=sum(
            r["before_p90_m"]-r["after_p90_m"]>.05 for r in roof.values() if r["paired"])
        figures["roof_regressions_gt5cm"]+=sum(
            r["after_p90_m"]-r["before_p90_m"]>.05 for r in roof.values() if r["paired"])
        links=f"[Open in Studio]({quote(name)}/Candidate/Open%20in%20Roblox%20Studio.command)"
        if studio:
            links+=f" · [Matched views]({quote(name)}/Matched%20Studio%20views.jpg)"
        locations.append(f"- **{name}** · {links}")
    with (output/"Per-building accuracy.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(per_building[0]))
        writer.writeheader()
        writer.writerows(per_building)
    paragraph=[
        "# Berkeley facade accuracy pilot",
        "",
        f"The frozen inventory contains {len(data['population'])} parent buildings across {data['tiles']} tiles. "
        f"It includes {len(sample)} development buildings and {data['counts']['pilot_holdout']+data['counts']['block_holdout']} holdouts. "
        f"{sum(r['verified']>0 for r in sample)} development buildings supplied verified style references. "
        "Buildings without suitable views remain in the coverage denominator.",
        "",
        f"The catalog has {len(library['families'])} admitted families and {len(library['layouts']):,} geometric layouts. "
        "Each family has at least three reference buildings. Layouts were deduplicated across the 12, 19 and 26 metre test walls.",
        "",
        "## Reference budget",
        "",
        f"The minimum passing cap was **{budget['chosen']} distinct photo reference buildings per family**. "
        "Accuracy is averaged equally over the scored families. The 64 draws reused the same buildings and varied example selection.",
        "",
        "| Example cap per family | Development macro accuracy | Draws that preserved accuracy |",
        "| --- | ---: | ---: |",
    ]
    for row in budget["table"][:4]:
        paragraph.append(f"| {row['examples_per_family_cap']} | {row['mean_macro_accuracy']:.1%} | {row['retained_fraction']:.1%} |")
    geometry_notes=[]
    if dwinelle and dwinelle["paired"]:
        geometry_notes.extend([
            f"Dwinelle Hall's p90 height error fell from {dwinelle['before_p90_m']:.3f} m to "
            f"{dwinelle['after_p90_m']:.3f} m across {dwinelle['paired']:,} shared roof points. "
            "The matched roof view still shows faceted patches.",
            "",
        ])
    opening_file=output/"Hearst and Giannini/Giannini opening regression.json"
    old_opening_file=opening_file.parent/"Baseline"/opening_file.name
    if opening_file.exists() and old_opening_file.exists():
        before,after=read(old_opening_file),read(opening_file)
        geometry_notes.extend([
            f"The separate Giannini entrance check matched {after['hits']} of {after['labels']} labeled observations in the new build. "
            f"The preceding build matched {before['hits']} of {before['labels']}. Giannini was a development building.",
            "",
        ])
    paragraph.extend([
        f"| All available examples | {budget['full_macro_accuracy']:.1%} | Reference |",
        "",
        f"On {style['eligible']} eligible holdout buildings, map data alone classified {style['map_correct']} correctly. "
        f"The selected cap and all available examples classified {style['photo_correct']} and "
        f"{style['all_examples_correct']} correctly. The photo experiment still needs 12 eligible holdouts for default use. "
        "Retail lacks enough verified photo crops for a separate budget estimate.",
        "",
        "## Geometry and Studio",
        "",
        f"The reopened scenes had {figures['unsupported']} unsupported facade modules. "
        f"The audit checked {figures['paired_foundation']:,} paired foundation stations and found "
        f"{figures['new_gaps']} new gaps over 30 cm, {figures['foundations_lost']} lost stations and "
        f"{figures['changed_entry_meshes']} changed mapped doorway meshes.",
        "",
        f"Roof error was checked at {figures['paired_roof_sites']:,} common points across {figures['holdout_roofs']} holdout roofs. "
        f"{figures['roof_improvements_gt5cm']} roofs improved by more than 5 cm in p90 height error and "
        f"{figures['roof_regressions_gt5cm']} worsened by that margin.",
        "",
        *geometry_notes,
        f"The three places use map-only classification by default. The Studio comparisons cover "
        f"{figures['rendered_cameras']} matched camera positions across the three arms. The opening placement "
        "gate remains closed because the held-out group has no independently registered walls. "
        "Campus expansion and matched walking frame-time certification remain pending.",
        "",
        *locations,
        "",
        "## Development reference coverage",
        "",
        "| Mapped use group | Campus parent buildings | Sampled | Verified reference |",
        "| --- | ---: | ---: | ---: |",
        *(f"| {key} | {population_mix[key]} | {sample_mix[key]} | {verified_mix[key]} |"
          for key in sorted(population_mix)),
        "",
        "[Reference manifest](reference-manifest.json) · [Per-building accuracy](Per-building%20accuracy.csv) · "
        "[Example budget data](reference-budget.json) · [Layout catalog](facade-catalog.json)",
    ])
    (output/"Berkeley pilot report.md").write_text("\n".join(paragraph)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    report(parser.parse_args().output)
