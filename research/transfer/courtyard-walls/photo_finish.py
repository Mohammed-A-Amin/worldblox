"""Fit a court finish from one photograph, grade it on a second, then color only courtyard faces."""
import hashlib
import json
from pathlib import Path
from runpy import run_path
import shutil
import numpy as np
from PIL import Image
import trimesh

from worldblox.export import linear_colors,write_json
from worldblox.verify import verify

HERE=Path(__file__).resolve().parent
CACHE=Path('.cache/courtyard-plan')
BASE=Path('build/berkeley-campus-court-auto-registered')
OUT=Path('build/berkeley-campus-court-coral')
# Coordinates were picked by inspection on exposed wall away from frames and leaves.
PATCHES={'life-ishi.jpg':[(543,218,561,232),(489,236,501,250),(410,243,421,251),
                          (445,242,458,255),(326,244,338,252),(281,239,291,248)],
         'history-ishi.jpg':[(11,213,24,236),(7,286,17,315),(106,325,126,335),
                             (681,365,697,390),(632,378,649,388),(540,349,551,365)]}


def swatches(name):
    image=np.asarray(Image.open(CACHE/name).convert('RGB'))
    return np.array([np.median(image[y:Y,x:X],axis=(0,1)) for x,y,X,Y in PATCHES[name]])


def chroma(rgb):
    return rgb / np.sum(rgb,axis=-1,keepdims=True)


def run():
    training,validation=map(swatches,PATCHES)
    rgb=np.rint(np.median(training,axis=0)).astype(int)
    pack=run_path(str(HERE.parent/'world-feature-inventory/package_hedges.py'))
    digest=pack['digest']
    read=lambda k:json.loads((BASE/(k+'.json')).read_bytes())
    m,src=read('manifest'),read('sources')
    edges=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features']
    scene=trimesh.load_scene(BASE/'campus.glb',process=False)
    name,=[n for n in scene.graph.nodes_geometry if '_r18934_' in n and n.endswith('_building')]
    t,k=scene.graph[name];mesh=scene.geometry[k]
    xyz=mesh.triangles_center+np.array(m['assembled_origin_east_up_south_m'])+t[:3,3]
    selection=np.zeros(len(mesh.faces),bool)
    for i in (28,29,30,31):
        e=edges[f'r18934-e00{i}'];n=np.array(e['outward'])
        rel=xyz[:,[0,2]]-e['start']
        station=rel@e['axis']
        wall=(station>=-.12)&(station<=e['length_m']+.12)&(abs(rel@n)<1.65)
        selection|=wall&(mesh.face_normals[:,[0,2]]@n>.97)
    ids=np.unique(mesh.faces[selection])
    assert len(ids) and not np.intersect1d(ids,mesh.faces[~selection]).size
    old=mesh.visual.vertex_colors.copy()
    # Area-weighted representative GLB color; glTF vertex RGB is linear.
    linear=np.average(old[mesh.faces[selection],:3].mean(axis=1),weights=mesh.area_faces[selection],axis=0)/255
    previous=np.rint(255*np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055))
    rgba=old.copy();rgba[ids]=linear_colors([[*rgb,255]])[0]
    shutil.copytree(BASE,OUT,ignore=shutil.ignore_patterns('*.png','*.jpg','*.log'))
    tile,=[r for r in m['tiles'] if name.startswith(r['id']+'_')]
    for path in [OUT/tile['glb'],OUT/'campus.glb']:
        raw=pack['RoofAssembly'](path.read_bytes())
        prim,=raw.tree['meshes'][raw.nodes[name]['mesh']]['primitives']
        acc=raw.tree['accessors'][prim['attributes']['COLOR_0']]
        assert acc['type']=='VEC4' and acc['componentType']==5121 and acc['count']==len(rgba)
        view=raw.tree['bufferViews'][acc['bufferView']]
        assert view.get('byteStride',4)==4
        pos=view.get('byteOffset',0)+acc.get('byteOffset',0)
        assert raw.binary[pos:pos+old.nbytes]==old.tobytes()
        raw.binary[pos:pos+old.nbytes]=rgba.tobytes()
        raw.write(path)
        actual=trimesh.load_scene(path,process=False)
        check=actual.geometry[actual.graph[name][1]]
        np.testing.assert_array_equal(check.triangles,mesh.triangles)
        np.testing.assert_array_equal(check.visual.vertex_colors,rgba)
    score=lambda color:np.linalg.norm(chroma(validation)-chroma(color),axis=1)
    report=dict(training_rgb=training.tolist(),reference_rgb=validation.tolist(),source_patches=PATCHES,
                photo_digests={f:hashlib.sha256((CACHE/f).read_bytes()).hexdigest() for f in PATCHES},
                before_srgb=previous.tolist(),after_srgb=rgb.tolist(),faces=int(selection.sum()),
                heldout_chromaticity_error_before=score(previous).tolist(),heldout_chromaticity_error_after=score(rgb).tolist(),
                scope='Manual paint patches; same finish inferred on all four interior faces. No physical reflectance calibration.')
    tile['sha256']=digest(OUT/tile['glb']);m['assembly_sha256']=digest(OUT/'campus.glb');m['assembly_bytes']=(OUT/'campus.glb').stat().st_size
    src['courtyard_finish']=report
    for key,value in [('manifest',m),('sources',src),('court-finish-grade',report)]:write_json(OUT/(key+'.json'),value)
    verify(OUT);print(previous,rgb,np.mean(score(previous)),np.mean(score(rgb)),selection.sum())

if __name__=='__main__':run()
