"""Apply camera-scaled masonry to the documented lower facade, preserving its triangles."""
import json
import shutil
import sys
from pathlib import Path
from runpy import run_path

import numpy as np
from PIL import Image
from scipy.signal import detrend
import trimesh

from package_ledges import RoofAssembly, append_mesh, digest, linear_colors, verify, write_json
from worldblox import brick


def course_fit(image, ppm):
    # Exclude the lintel, shrub and glazing bordering this marked brick patch.
    patch=image[280:316,804:855].mean(axis=2)
    pitches=np.arange(.055,.131,.001)
    fits=[]
    for stripe in np.array_split(patch,3,axis=1):
        levels=detrend(stripe.mean(axis=1))
        phase=np.exp(-2j*np.pi*np.arange(len(levels))[:,None]/(pitches*ppm)[None,:])
        power=abs((levels*np.hanning(len(levels)))@phase)
        fits.append(float(pitches[np.argmax(power)]))
    return fits


def run(base, out):
    api = run_path("research/transfer/paving-material/package.py")
    manifest,quality,sources=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    if digest(base/"campus.glb") != manifest["assembly_sha256"]:
        raise ValueError("Base package hash changed")
    evidence=Path("build/bancroft-house-evidence")
    metric=json.loads((evidence/"davis-rectified.json").read_bytes())
    pitches=course_fit(np.asarray(Image.open(evidence/"davis-rectified.png"),dtype=float),metric["ppm"])
    pitch=float(np.median(pitches))
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    edge=json.loads(Path("build/wall-observability/edges.json").read_bytes())["features"]["w185769363-e0006"]
    name,=[n for n in scene.graph.nodes_geometry if n.endswith("_w185769363_observed_ledge")]
    trans,key=scene.graph[name]
    model=scene.geometry[key]
    rgba=linear_colors([[130,89,76,255]])[0]
    mask=np.all(model.visual.vertex_colors[model.faces]==rgba,axis=(1,2))
    if not mask.any() or mask.all():
        raise ValueError("Could not isolate lower brick region")
    lower=model.submesh([np.flatnonzero(mask)],append=True,repair=False)
    other=model.submesh([np.flatnonzero(~mask)],append=True,repair=False)
    brickname=name+"_masonry"
    mat=brick.material((150,100,83))
    xyz=lower.vertices+trans[:3,3]+manifest["assembled_origin_east_up_south_m"]
    station=(xyz[:,[0,2]]-edge["start"])@np.array(edge["axis"])
    uv=np.c_[station/brick.REPEAT_M[0],(xyz[:,1]-metric["ceiling_m"])/(8*pitch)]
    textured=lower.copy()
    textured.visual=trimesh.visual.TextureVisuals(uv=uv,material=mat)
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.jpg","*.png"))
    tile,=[t for t in manifest["tiles"] if name.startswith(t["id"]+"_")]
    for path in (out/tile["glb"],out/"campus.glb"):
        raw=RoofAssembly(path.read_bytes())
        api["set_mesh"](raw,name,other)
        append_mesh(raw,brickname,lower,tile["id"]+"_ground")
        api["install_mesh"](raw,brickname,textured,api["install_material"](raw,mat))
        raw.write(path)
        check=trimesh.load_scene(path,process=False)
        api["check"](check,brickname,textured,lower)
        np.testing.assert_array_equal(check.geometry[check.graph[name][1]].triangles,other.triangles)
    tile["meshes"]+=1
    quality["mesh_count"]+=1
    tile["sha256"]=digest(out/tile["glb"])
    manifest.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    sources["street_brick"]=dict(edge=edge["id"],source="Davis House 2015 field photo and description",
        pitch_samples_m=pitches,course_pitch_m=pitch,patch_xyxy=[804,280,855,316],triangles=len(lower.faces),
        assumed="Brick length, color, running bond, mortar section and phase estimated.")
    for k,obj in (("manifest",manifest),("quality",quality),("sources",sources)):
        write_json(out/(k+".json"),obj)
    verify(out)
    print(sources["street_brick"])


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
