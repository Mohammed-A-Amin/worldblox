"""Replace the two clearly photographed upper rows of Dwinelle's east facade."""
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import shapely
import trimesh

HERE=Path(__file__).resolve().parent
AREAS=HERE.parent
for p in ('dwinelle-east','grace-garden','tan'):
    sys.path.insert(0,str(AREAS/p))

import replay_front as front
from benchmark_native import read
from merge_checked_native import index_layout,layout,open_mapping
from native_surveyed_eaves import from_triangles
from surveyed_crossings import checksum

SOURCE=next((AREAS/'dwinelle-east/native-front-v21').glob('*.rbxlx'))
DEST=HERE/SOURCE.name
SOURCE_PHOTO=AREAS/'34/dwinelle-odac.jpg'
UPPER_SCOPE=shapely.box(8.0,90.52,31.95,98.35)
UPPER_DETAIL=front.HOST+'_east_photo_upper'
STEEL=(143,144,133,255)
STONE=(171,165,150,255)


def apertures():
    if checksum(SOURCE_PHOTO)!='8bc268bc2106991247b5313fde372ca8e80fcb969575fe0babf7fafe3e05bb68':
        raise ValueError('Expected the pinned Berkeley entrance photograph')
    # Pixel boundary marks on the same 900 x 675 scaled image. The corner & center
    # controls from the independently registered ground entry carry the station scale.
    marks=[
        (200,231,240,281),(268,301,239,281),(337,369,239,280),
        (405,438,238,279),(474,505,238,279),(541,573,237,279),
        (609,641,237,278),(268,300,309,363),(337,368,309,364),
        (405,437,309,363),(475,506,308,362),(542,573,308,361),(611,642,307,358),
    ]
    pixel_scale=4032/900
    station=20.3536820795
    x_m=station/(3680-1892)
    y_m=(98.79-85.10)/(2094-930)
    rectangles={}
    for i,(left,right,top,lower) in enumerate(marks):
        s0,s1=(station+(1892-x*pixel_scale)*x_m for x in (right,left))
        bot=max(90.545,85.10+(2094-lower*pixel_scale)*y_m)
        cap=85.10+(2094-top*pixel_scale)*y_m
        rectangles[f'upper_sash_{i+1:02}']=(s0,bot,s1,cap)
    for r in rectangles.values():
        if not UPPER_SCOPE.contains(shapely.box(*r)):
            raise ValueError(f'Upper aperture lies beyond the protected host wall {r}')
    return rectangles


def balcony():
    # The older nadir returns reach its apron at d1.82 and 1.98 m. The ground
    # photo identifies the fascia and guard, but leaves member gauges estimated.
    d=1.98
    a,b=10.93,31.46
    y=90.24
    parts=[
        front.box(a,b,y-.12,y+.03,-.015,d,STONE),
        front.box(a,b,y-.115,y-.066,d-.035,d+.018,front.PANEL),
        front.box(a,b,y+.80,y+.85,d-.035,d+.006,STEEL),
        front.box(a,b,y+.15,y+.18,d-.03,d+.003,STEEL),
    ]
    for s in np.linspace(a+.08,b-.08,74):
        parts.append(front.box(s-.009,s+.009,y+.06,y+.805,d-.03,d,STEEL))
    return trimesh.util.concatenate(parts)


def windows(features):
    surface=UPPER_SCOPE.difference(shapely.union_all([shapely.box(*r) for r in features.values()]))
    faces=[]
    for polygon in shapely.constrained_delaunay_triangles(surface).geoms:
        coords=np.asarray(polygon.exterior.coords)[:3]
        if not polygon.exterior.is_ccw:
            coords=coords[::-1]
        faces.append(np.c_[coords,front.profile_depth(coords[:,0])+.003])
    face=from_triangles(np.asarray(faces))
    face.visual.vertex_colors=np.tile(front.PANEL,(len(face.vertices),1))
    parts=[face,balcony()]
    for a,b,c,d in features.values():
        back=-.22
        parts.append(front.box(a,c,b,d,back-.016,back,front.GLASS))
        for x in (a,c-.045,(a+c)/2-.019):
            parts.append(front.box(x,x+.037,b,d,back,.004 if x in (a,c-.045) else back+.044,STEEL))
        for y in (b,d-.045,b+(d-b)*.46,b+(d-b)*.76):
            parts.append(front.box(a,c,y,y+.036,back,back+.046,STEEL))
        parts.append(front.box(a,c,b-.033,b+.027,back,.061,STONE))
        parts.append(front.box(a,c,d-.045,d,back,.002,front.PANEL))
    return trimesh.util.concatenate(parts)


def verify_views(scene,features):
    # Trace from near enough to see the reveals above the photographed balcony guard.
    probes=np.array([[x,y,.35] for a,b,c,d in features.values()
                     for x in np.linspace(a+.14,c-.14,13) for y in np.linspace(b+.14,d-.11,13)])
    hit,ids,_=scene.ray.intersects_location(probes,np.tile([0,0,-1.],(len(probes),1)),multiple_hits=False)
    if (len(ids)!=len(probes) or np.any(hit[:,2]>front.profile_depth(hit[:,0])-.04)
            or np.any(hit[:,2]<-.40)):
        raise ValueError('Packed east elevation must show the upper glazing inside its masonry reveals')
    stations=np.linspace(11.1,31.3,96)
    under=np.c_[stations,np.repeat(89.75,len(stations)),np.repeat(1.80,len(stations))]
    hits,ix,_=scene.ray.intersects_location(under,np.tile([0,1,0],(len(under),1)),multiple_hits=False)
    if len(ix)!=len(under) or not np.allclose(hits[:,1],90.12,atol=.0001):
        raise ValueError('Packed east balcony is missing the projected underside')
    return len(ids)+len(ix)


def main():
    # This derivative adds geometry to the exact door candidate; it preserves the lower stock-removal ledger.
    front.SCOPE=UPPER_SCOPE
    front.DETAIL=UPPER_DETAIL
    front.rectangles=apertures
    front.front_panel=windows
    front.gate=verify_views
    front.SASHES={f'facade-r18934-0-5-{i}-{j}' for i in range(2,9) for j in (4,5)}
    with open_mapping(SOURCE) as source:
        assert front.SASHES <= index_layout(layout(source)).keys()
    shutil.copy2(SOURCE,DEST)
    shutil.copy2(SOURCE.with_name('conversion.json'),DEST.with_name('conversion.json'))
    proof=front.replay(DEST)
    proof['limits']='Upper openings follow the photographed front wall. Balcony depth is constrained by limited exterior returns from both surveys. Rail gauges and sash recess are modeled estimates. Balcony visual only.'
    proof['upper_window_count']=len(apertures())
    proof['balcony_projection_behind_wall_datum_m']=1.98
    proof['native_readback_probe_count']=proof['reveal_ray_count']
    pattern=lambda xs:'^(?:'+'|'.join(map(re.escape,xs))+')$'
    spec={'baseline':str(SOURCE),'patch':str(DEST),'patch_sha256':proof['place_sha256'],
          'nodes':pattern(proof['nodes']),'placements':pattern(proof['suppressed']),
          'key':'dwinelle-east-photo-upper'}
    (HERE/'receipt.json').write_text(json.dumps({**proof,'status':'verified','merge_spec':spec},indent=2)+'\n')
    print(proof['upper_window_count'],proof['native_readback_probe_count'],proof['place_sha256'],flush=True)


if __name__=='__main__':
    main()
