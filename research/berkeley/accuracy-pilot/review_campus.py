"""Admit families from reviewed photos and test pinned SigLIP on held-out crops."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely import Point, STRtree

from campus_catalog import FAMILIES, catalog, classify, station_fraction
from reference_budget import predictions, prototype_scores, reference_pools, tune
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


CHECKPOINT = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"


def read(path):
    return json.loads(path.read_text())


def collect_review(output):
    data = read(output/"reference-candidates.json")
    split = output/"campus-freeze.json"
    if data["freeze_sha256"] != hashlib.sha256(split.read_bytes()).hexdigest():
        raise ValueError("Photo candidates belong to a different split")
    review_file = Path(__file__).with_name("reference-review.json")
    decisions = read(review_file)
    rows = {r["building"]: r for r in data["buildings"]}
    verified = []
    for record in rows.values():
        for photo in record["photo_candidates"]:
            if photo["file"] not in decisions["crops"]:
                continue
            identity, family, view, crop = decisions["crops"][photo["file"]]
            if identity != record["building"]:
                continue
            stored = output/"Reference images"/photo["file"]
            if hashlib.sha256(stored.read_bytes()).hexdigest() != photo["sha256"]:
                raise ValueError(f"Image changed after reference review: {stored}")
            verified.append({**photo, "building":identity, "name":record["name"],
                             "split":record["split"], "family":family, "view":view,
                             "crop":crop, "review":"verified", "metric_registration":False})
    for item in decisions["reference_only"]:
        record = rows[item["building"]]
        if record["split"] != "development":
            raise ValueError("Architectural references must use development buildings")
        verified.append({**item, "name":record["name"], "split":"development",
                         "review":"verified", "metric_registration":False})
    sample = []
    for row in rows.values():
        refs = [ref for ref in verified if ref["building"] == row["building"]]
        sample.append(dict(building=row["building"], name=row["name"], split=row["split"],
                           stratum=row["stratum"], candidates=len(row["photo_candidates"]),
                           verified=len(refs), front=any("front" in r["view"] for r in refs),
                           exposed_side=any("side" in r["view"] for r in refs),
                           source_errors=row["errors"]))
    write_json(output/"reference-manifest.json",
               dict(freeze_sha256=data["freeze_sha256"], sample=sample, references=verified))
    return verified


def catalog_sheets(book, folder):
    """Draw all catalog layouts at the same scale as comparable front elevations."""
    if not book["layouts"]:
        return
    folder.mkdir(exist_ok=True)
    colors = {"classical_masonry": "#b7ab96", "concrete_fins": "#b2b6b3",
              "modern_grid": "#b3b5ad", "street_retail": "#b89883"}
    layouts = book["layouts"]
    families = book["families"]
    for offset in range(0,len(layouts),100):
        items=layouts[offset:offset+100]
        page=Image.new("RGB",(1450,((len(items)+9)//10)*113+56),"#eeebe5")
        draw=ImageDraw.Draw(page)
        draw.text((15,16),f"Berkeley facade layouts {offset+1} to {offset+len(items)}",fill="#1e2220")
        for i,data in enumerate(items):
            x,y=(i%10)*145+7,(i//10)*113+44
            family=data["family"]
            color=colors.get(family,"#bcad9a")
            draw.rectangle((x+5,y+6,x+131,y+85),fill=color)
            bays=max(3, min(9, round(16/(families[family]["pitch_m"]*data["pitch"]))))
            bay_width=116/bays
            for row in range(3):
                for j in range(bays):
                    cx=x+10+(j+station_fraction(j,bays,data["rhythm"]))*bay_width
                    cy=y+15+row*24
                    ww=min(7.8*data["width"],bay_width*.42)
                    hh=7*data["height"]
                    if family=="street_retail" and row==2:
                        ww=bay_width*.38
                    shadow=round(2+3*data["depth"])
                    draw.rectangle((cx-ww-shadow,cy-hh,cx+ww,cy+hh),fill="#786d64")
                    draw.rectangle((cx-ww,cy-hh,cx+ww,cy+hh),fill="#314955",outline="#ddd7c5")
                    if family in {"concrete_fins","modern_grid"}:
                        draw.line((cx,cy-hh,cx,cy+hh),fill=color,width=2)
            draw.text((x+5,y+89),f'{offset+i+1:04d}  {family.replace("_"," ")}'[:23],fill="#242821")
        page.save(folder/f"{offset//100+1:02d}.png")


def run(output, cache):
    review=collect_review(output)
    book=catalog(review)
    write_json(output/"facade-catalog.json",book)
    catalog_sheets(book,output/"Layout catalog")
    if not book["layouts"]:
        raise ValueError("No facade family has three verified development buildings")

    from transformers import AutoModel, AutoProcessor
    import torch

    torch.set_num_threads(4)
    processor=AutoProcessor.from_pretrained(CHECKPOINT,revision=REVISION,local_files_only=True)
    model=AutoModel.from_pretrained(CHECKPOINT,revision=REVISION,local_files_only=True).eval()
    names=list(FAMILIES)
    visual={}
    for row in review:
        if "crop" not in row or row["building"] in visual:
            continue
        with Image.open(output/"Reference images"/row["file"]) as original:
            crop=original.convert("RGB").crop(tuple(round(v*size) for v,size in
                                                    zip(row["crop"],original.size*2,strict=True)))
        with torch.inference_mode():
            inputs=processor(text=[FAMILIES[key].prompt for key in names],images=[crop],
                             padding="max_length",max_length=64,return_tensors="pt")
            results=model(**inputs)
            logits=results.logits_per_image[0].tolist()
        visual[row["building"]]=dict(logits=dict(zip(names,logits,strict=True)),
                                      embedding=np.array(results.image_embeds[0].tolist()))

    grid=Grid()
    population=read(output/"campus-freeze.json")
    survey=prepare_survey(grid,cache/"worldblox",source="alameda")
    _,scenery,source=load_map(grid,cache/"osm",building_passages=True)
    if source["responses_sha256"] != population["map_hashes"]:
        raise ValueError("Campus survey map changed")
    roads=STRtree([f.centerline for f in scenery.features if f.kind=="road" and f.centerline is not None])
    rows={r["id"]:r for r in population["population"]}
    scored, development = [], []
    seen = set()
    for ref in review:
        key=ref["building"]
        if key not in visual or key in seen:
            continue
        seen.add(key)
        row=rows[key]
        x,z=row["position_m"]
        minx,minz,maxx,maxz=row["bounds_m"]
        measured=float(survey.surface(x,z)-survey.ground(x,z))
        if not np.isfinite(measured) or measured<2.5:
            levels=row["floor_tag"] or ""
            measured=3.3*int(levels) if levels.isdigit() else 8.
        point=Point(x,z)
        distance=point.distance(roads.geometries[roads.nearest(point)]) if len(roads) else 80
        args=(row["tags"],measured,maxx-minx,maxz-minz,distance,book["families"])
        expected=ref["family"]
        query=dict(building=key,label=expected,sequence=ref.get("sequence"),map_args=args,**visual[key])
        available=expected in book["families"]
        if ref["split"]=="development":
            if available:
                development.append(query)
        else:
            scored.append(dict(building=key,name=row["name"],view=ref["view"],label=expected,
                               available=available,map=classify(*args)["family"],query=query))
    study = tune(development)
    selected = study["chosen"]
    full_predictions=predictions([row["query"] for row in scored],development,None,0,leave_out=False)
    tuned_predictions=predictions([row["query"] for row in scored],development,selected,0,leave_out=False)
    for row, full, tuned in zip(scored,full_predictions,tuned_predictions,strict=True):
        row.pop("query")
        row["images"]=tuned["predicted"]
        row["all_examples"]=full["predicted"]
    deployment={}
    for ref in review:
        key=ref["building"]
        if ref["split"]=="development" and key in visual and key not in deployment:
            excluded=dict(building=key,sequence=ref.get("sequence"))
            deployment[key],_=prototype_scores(visual[key],reference_pools(development,excluded),selected,0)
    eligible=[r for r in scored if r["available"]]
    map_correct=sum(r["map"]==r["label"] for r in eligible)
    photo_correct=sum(r["images"]==r["label"] for r in eligible)
    full_correct=sum(r["all_examples"]==r["label"] for r in eligible)
    study["heldout_check"]=dict(eligible=len(eligible),map_correct=map_correct,
                                 selected_correct=photo_correct,full_correct=full_correct)
    write_json(output/"reference-budget.json",study)
    evaluation=dict(holdout_crops=len(scored),eligible=len(eligible),map_correct=map_correct,
                    photo_correct=photo_correct,all_examples_correct=full_correct,
                    enable_images=len(eligible)>=12 and photo_correct>map_correct and photo_correct>=full_correct,
                    missing_family_labels=dict(Counter(r["label"] for r in scored if not r["available"])),
                    outcomes=scored, metric_opening_walls=0, metric_opening_sides=0)
    write_json(output/"style-evaluation.json",
               dict(checkpoint=CHECKPOINT,revision=REVISION,evaluation=evaluation,
                    deployment_scores=deployment))
    print(len(book["families"]), "admitted families;",len(book["layouts"]),
          "layouts;",len(eligible),"eligible style holdouts",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cache",default=Path(".cache"),type=Path)
    args=parser.parse_args()
    run(args.output,args.cache)
