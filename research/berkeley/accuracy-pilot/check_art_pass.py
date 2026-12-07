"""Read back the reported Berkeley neighborhood and compare actual published geometry."""

import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely import Point, contains_xy
import trimesh

from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid, METERS_PER_STUD
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers


def read(path):
    return json.loads(path.read_text())


def windows(root):
    path = next((root/"Roblox Studio/Hearst and Giannini").glob("*.rbxlx"))
    data = next(el.text for el in ET.parse(path).iter("string")
                if el.text and el.text.startswith('{"kits":'))
    counts = Counter(p["kit"] for p in json.loads(data)["modules"] if p["id"].startswith("facade-")
                     and p["kit"] not in {"Entry","Storefront"})
    major = sum(n for _,n in counts.most_common(2))
    return {"kits": dict(counts), "two_most_common_window_kits_fraction": major/counts.total()}


def assess(prior, current, cache):
    grid = Grid()
    survey = prepare_survey(grid,cache/"worldblox",source="alameda",imagery=False)
    sources = [root/"Rebuilt/geometry" for root in (prior,current)]
    manifests = [read(root/"manifest.json") for root in sources]
    scenes = [trimesh.load_scene(root/"campus.glb",process=False) for root in sources]
    indices = [feature_nodes(s,m["features"],None) for s,m in zip(scenes,manifests)]
    origin = np.asarray(manifests[0]["assembled_origin_east_up_south_m"])
    np.testing.assert_array_equal(origin,manifests[1]["assembled_origin_east_up_south_m"])
    pose = read(current/"cameras.json")["Reported view"][0]
    focus = origin + METERS_PER_STUD*np.array(pose["target"])
    area = Point(*focus[[0,2]]).buffer(110)
    features,_,_ = load_map(grid,cache/"osm",building_passages=True)
    dated = {f["id"] for f in manifests[1]["features"] if any(p.get("surface_predates_building") for p in f["pieces"])}
    scores = [[],[]]
    by_roof = {}
    for ident,polygon,tags in features:
        if polygon.area<80 or not polygon.intersects(area) or not all(ident in ix for ix in indices):
            continue
        meshes = [_world_mesh(s,[n for n in ix[ident] if n.endswith("_building")],origin)
                  for s,ix in zip(scenes,indices)]
        record = {"name":tags.get("name"),"steep_roof_area_fraction":[]}
        for mesh in meshes:
            up = mesh.face_normals[:,1]>1e-6
            area_m = mesh.area_faces[up].sum()
            steep = mesh.area_faces[up & (mesh.face_normals[:,1]<.83)].sum()
            record["steep_roof_area_fraction"].append(float(steep/area_m) if area_m else 0.)
        by_roof[ident] = record
        if ident in dated:
            record["older_lidar"] = "predates the mapped building"
            continue
        xy = raster_centers(polygon.bounds,1.,(.5,.5))
        xy = xy[contains_xy(polygon.buffer(-1),*xy.T)]
        truth = survey.reference_surface(*xy.T)
        good = np.isfinite(truth)&(truth>survey.ground(*xy.T)+2.5)
        hits = np.asarray([mesh_heights(m,xy[good]) for m in meshes])
        common = np.isfinite(hits).all(axis=0)
        if common.sum()<12:
            continue
        error = abs(hits[:,common]-truth[good][common])
        for all_errors, local in zip(scores,error):
            all_errors.extend(local.tolist())
        record.update(paired_cells=int(common.sum()),p90_error_m=np.quantile(error,.9,axis=1).tolist())
    result = dict(older_lidar_p90_m=np.quantile(scores,.9,axis=1).tolist(), paired_cells=len(scores[0]),
                  selection="mapped footprints intersecting a 110 m circle around the reported view target",
                  roofs=by_roof, old_windows=windows(prior), new_windows=windows(current))
    write_json(current/"Reported view verification.json",result)
    return result


def comparison(baseline, current, destination, labels=("Previous photo-free build", "Berkeley art pass")):
    first,second = [Image.open(path).convert("RGB") for path in (baseline,current)]
    first.thumbnail((700,560))
    second.thumbnail((700,560))
    canvas = Image.new("RGB",(first.width+second.width+24,max(first.height,second.height)+52),"#20282e")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=19)
    for picture,x,text in ((first,8,labels[0]),(second,first.width+16,labels[1])):
        draw.text((x,12),text,fill="white",font=font)
        canvas.paste(picture,(x,44))
    canvas.save(destination,quality=94,optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior",type=Path)
    parser.add_argument("current",type=Path)
    parser.add_argument("--cache",type=Path,default=Path(".cache"))
    parser.add_argument("--baseline-render",type=Path)
    args = parser.parse_args()
    assess(args.prior,args.current,args.cache)
    if args.baseline_render:
        folder=args.current/"Renders/Reported view"
        comparison(args.baseline_render,folder/"Rebuilt.png",folder/"Before and after.jpg")
