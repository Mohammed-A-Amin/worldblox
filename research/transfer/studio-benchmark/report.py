"""Score recipe fidelity and produce matched Studio and blinded artistic review sheets."""
import argparse
import base64
import csv
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

from worldblox.export import write_json
from worldblox.verify import verify


def array(record):
    return [record[str(i)] for i in range(1,len(record)+1)] if isinstance(record,dict) else record


def open_payload(place):
    root=ET.parse(place)
    blobs={}
    for name in ("Geometry","Images"):
        group=next(i for i in root.iter("Item") if i.findtext("Properties/string")==name)
        blobs[name]={c.findtext("Properties/string"):base64.b64decode("".join(
            s.findtext('Properties/string[@name="Value"]') for s in c.findall("Item")
        )) for c in group.findall("Item")}
    return blobs


def corners(data, info):
    offset=0
    attributes=[]
    for n,(width,dtype) in zip(info["counts"],[(3,"<f4"),(3,"<f4"),(2,"<f4"),(4,"u1")]):
        raw=np.frombuffer(data,dtype,count=n*width,offset=offset).reshape(n,width)
        offset+=raw.nbytes
        attributes.append(raw)
    indices=np.frombuffer(data,"<u2",offset=offset).reshape(-1,3,len(attributes))
    return [a[indices[:,:,i]].astype(float) for i,a in enumerate(attributes)]


def conversion_control(site):
    data=[]
    for name in ("GLB","Control"):
        out=site/name
        meta=json.loads((out/"conversion.json").read_text())
        payload=open_payload(out/meta["place"])
        data.append((meta,payload))
    (glb,a),(direct,b)=data
    assert len(glb["meshes"])==len(direct["meshes"])
    assert glb["images"]==direct["images"]
    assert a["Images"]==b["Images"]
    errors=dict(positionStuds=0., normal=0., uv=0., colorByte=0.)
    pairs=dict((m["node"],m) for m in direct["meshes"])
    compared=0
    for m in glb["meshes"]:
        ref=pairs[m["node"]]
        assert m["maps"]==ref["maps"] and m["faces"]==ref["faces"]
        left=corners(a["Geometry"][m["key"]],m)
        right=corners(b["Geometry"][ref["key"]],ref)
        assert len(left)==len(right)
        left[0]+=m["center"]
        right[0]+=ref["center"]
        for k,x,y in zip(errors,left,right):
            errors[k]=max(errors[k],float(np.max(np.abs(x-y))))
        compared+=m["faces"]
    assert compared==glb["triangles"]==direct["triangles"]
    for arm in ("GLB","Control"):
        audit=json.loads((site/"captures"/f"{arm}-readback.json").read_text())
        assert audit["triangles"]==compared and audit["boundsErrorStuds"]<.05
        assert audit["parts"]==len(glb["meshes"])
        assert all(v["identical"] for v in audit["images"].values())
        assert {k:array(v["dimensions"]) for k,v in audit["images"].items()}==glb["images"]
    return dict(triangles=compared,parts=len(glb["meshes"]),images=len(glb["images"]),maxDifference=errors)


def pixels(a,b):
    with Image.open(a) as left, Image.open(b) as right:
        assert left.size==right.size,(left.size,right.size)
        x=np.asarray(left.convert("RGB"),dtype=np.int16)
        y=np.asarray(right.convert("RGB"),dtype=np.int16)
    error=np.abs(x-y)
    return dict(meanByte=float(error.mean()),fractionOver8=float((error.max(axis=2)>8).mean()))


def terrain_model(site):
    scene=trimesh.load_scene(site/"Benchmark.glb",process=False)
    surfaces=[]
    for node in scene.graph.nodes_geometry:
        if node.endswith("_ground"):
            matrix,key=scene.graph[node]
            mesh=scene.geometry[key].copy()
            mesh.apply_transform(matrix)
            surfaces.append(mesh)
    return trimesh.util.concatenate(surfaces)


def measure_ground(site, recipe, native):
    scale=recipe["metersPerStud"]
    probes=recipe["probes"]
    starts=np.asarray([[p["xz"][0]*scale,150,p["xz"][1]*scale] for p in probes])
    hits,rays,_=terrain_model(site).ray.intersects_location(starts,np.tile([0,-1,0],(len(starts),1)))
    expected={}
    for ray,h in zip(rays,hits,strict=True):
        expected[ray]=max(expected.get(ray,-1e9),h[1]/scale)
    native_heights=[sample.get("y") for sample in array(native["probeSamples"])]
    pave={}
    for group in (1,2):
        indices=[i for i,p in enumerate(probes) if p["group"]==group]
        results={}
        for name in ("GLB","Native"):
            target=[probes[i]["paving"] for i in indices]
            measured=[]
            for i in indices:
                h=expected.get(i) if name=="GLB" else native_heights[i]
                measured.append(bool(h is not None and probes[i].get("paveHeight",-1e9)>=h-.01))
            boundaries=[i for i in range(1,len(measured)) if measured[i-1]!=measured[i]]
            desired=next(i for i in range(1,len(target)) if target[i-1]!=target[i])
            results[name]=dict(matching=sum(a==b for a,b in zip(target,measured,strict=True)),
                               total=len(target),expected=target,observed=measured,
                               boundaryErrorM=min(abs(i-desired)*.25 for i in boundaries) if boundaries else None)
        pave[str(group)]=results
    seam=[i for i,p in enumerate(probes) if p["group"]==3]
    seam_pairs=list(zip(seam[::2],seam[1::2],strict=True))
    errors=[abs((native_heights[a]-native_heights[b])-(expected[a]-expected[b]))*scale
            for a,b in seam_pairs if a in expected and b in expected
            and native_heights[a] is not None and native_heights[b] is not None]
    return dict(paving=pave,seam=dict(pairs=len(seam_pairs),hits=len(errors),
                                      maxExtraStepM=max(errors) if errors else None))


def sheet(site, recipe, destination, *, blind=False):
    cap=site/"captures"
    arms=("GLB","Native") if blind else ("GLB","Native","Control")
    scale=520
    font_path=Path("/System/Library/Fonts/Helvetica.ttc")
    font=ImageFont.truetype(str(font_path),18) if font_path.exists() else ImageFont.load_default()
    board=None
    key={}
    for i,view in enumerate(recipe["poses"]):
        label=view["id"]
        order=list(arms)
        if blind:
            random.Random(recipe["digest"]+label).shuffle(order)
            key[label]=dict(zip(("A","B"),order,strict=True))
        for j,arm in enumerate(order):
            with Image.open(cap/f"{arm} - {label}.jpg") as original:
                image=original.convert("RGB")
            image.thumbnail((scale,650),Image.Resampling.LANCZOS)
            w,h=image.size
            if board is None:
                board=Image.new("RGB",(len(arms)*(w+14)+14,len(recipe["poses"])*(h+49)+12),"white")
            x,y=14+j*(w+14),14+i*(h+49)
            draw=ImageDraw.Draw(board)
            text=f"{label} · {('A','B')[j] if blind else arm}"
            draw.text((x,y),text,font=font,fill="#17202b")
            board.paste(image,(x,y+27))
    board.save(destination,quality=94)
    return key


def collect(root):
    result={}
    for name in ("Berkeley","Rotterdam"):
        site=root/name
        recipe=json.loads((site/"scene-recipe.json").read_text())
        cap=site/"captures"
        receipts={a:json.loads((cap/f"{a}.json").read_text()) for a in ("GLB","Native","Control")}
        assert len({(v["engine"], tuple(v["viewport"]), tuple(v["light"])) for v in receipts.values()})==1
        assert all(v["recipe"]==recipe["digest"] and not v["decoration"] for v in receipts.values())
        assert all(v["modules"]==len(recipe["placements"]) for v in receipts.values())
        assert receipts["GLB"]["images"]==receipts["Native"]["images"] or set(receipts["Native"]["images"]) < set(receipts["GLB"]["images"])
        result[name]=dict(engine=receipts["GLB"]["engine"],recipe=recipe["digest"],
                         triangleControl=conversion_control(site),
                         ground=measure_ground(site,recipe,receipts["Native"]),
                         sourceVerification=verify(site/"source"),views=[],
                         arms={k:dict(parts=v["parts"],triangles=v["triangles"],
                                      images=len(v["images"]),modules=v["modules"]) for k,v in receipts.items()})
        for view in recipe["poses"]:
            label=view["id"]
            def image(a):return cap/f"{a} - {label}.jpg"
            item=dict(view=label,feature=view["feature"],eye=view["eye"],target=view["target"],
                      fullPipeline=pixels(image("GLB"), image("Native")),
                      sameMesh=pixels(image("GLB"),image("Control")),
                      projectedModules={k:v["viewCounts"].get(label) for k,v in receipts.items()})
            if label=="Facade front":
                item["repeat"]={a:pixels(image(a),cap/f"{a} - {label} - repeat.jpg") for a in receipts}
            result[name]["views"].append(item)
        sheet(site,recipe,site/"Matched comparison.jpg")
        key=sheet(site,recipe,site/"Blind review.jpg",blind=True)
        write_json(site/"review-key.json",key)
        with (site/"Review scores.csv").open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(["reviewer","view","frame",*recipe["rubric"]["dimensions"]])
            for v in recipe["poses"]:
                for label in ("A","B"):
                    writer.writerow(["",v["id"],label,"","","",""])
    write_json(root/"metrics.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--city", choices=["Berkeley","Rotterdam"])
    args=p.parse_args()
    if args.city:
        print(json.dumps(conversion_control(args.root/args.city),indent=2))
    else:
        collect(args.root)
