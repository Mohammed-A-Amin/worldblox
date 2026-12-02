"""Propose open frontage intervals supported by floor rays behind the outer facade."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon

from worldblox.grid import Grid
from worldblox.mapdata import load_map

sys.path.append(str(Path(__file__).resolve().parents[1]/'entrance-relief'))
from restore_surveyed_gallery import package_shell


def geometry():
    base=Path('build/campus-flush-link')
    manifest=json.loads((base/'manifest.json').read_bytes())
    grid=Grid(manifest['bounds_wsen'])
    buildings,sc,source=load_map(grid,Path('.cache/osm'),building_passages=True)
    assert source['responses_sha256']==json.loads((base/'sources.json').read_bytes())['map']['responses_sha256']
    host=next(p for fid,p,_ in buildings if fid=='r6411209')
    line=next(f.centerline for f in sc.features if f.id=='w1365665765')
    feature=next(f for f in manifest['features'] if f['id']=='r6411209')
    level=feature['pieces'][0]['mapped_covered_ring']['terrace_consensus']['elevation_m']
    return base,manifest,host,line,level


def proposals(host,line,level,data):
    rays=data['rays'];body=data['body'];cuts=[]
    corners=np.array(line.simplify(.2).coords)
    center=np.array(line.centroid.coords[0])
    xy=rays[:,:2]+rays[:,3:5]*(level+1.45-rays[:,2,None])
    buried=shapely.contains_xy(host.buffer(-.25),*xy.T)
    for side,(a,b) in enumerate(zip(corners,corners[1:])):
        length=np.linalg.norm(b-a)
        if length<10:continue
        u=(b-a)/length;v=u[::-1]*[-1,1]
        if (a-center)@v<0:v=-v
        s=(xy-a)@u;t=(xy-a)@v
        eligible=buried&(t>-.15)&(t<5)
        edges=np.arange(.4,length-.39,.4)
        hit_counts=np.histogram(s[eligible],edges)[0]
        distinct=np.unique(np.floor(xy[eligible]/.12),axis=0)*.12+.06
        supported=(hit_counts>=3)&(np.histogram((distinct-a)@u,edges)[0]>=2)
        st=(body[:,:2]-a)@u;bt=(body[:,:2]-a)@v
        # Retain uncut material around measured body-height obstacles within the footprint.
        material=shapely.contains_xy(host.buffer(.12),*body[:,:2].T)&(bt>-.4)&(bt<5)
        for position in st[material]:
            supported&=(edges[1:]<position-.15)|(edges[:-1]>position+.15)
        indices=np.flatnonzero(supported)
        for group in np.split(indices,1+np.flatnonzero(np.diff(indices)>1)):
            if len(group)<2:continue
            lo,hi=edges[group[0]],edges[group[-1]+1]
            mid=a+(lo+hi)/2*u
            outer=shapely.LineString([mid,mid+v*7]).intersection(host).length
            if not 1<outer<5:continue
            shape=Polygon([a+u*station+v*depth for station,depth in ((lo,-.35),(hi,-.35),(hi,6),(lo,6))])
            cuts.append((shape,dict(side=side,lo_m=lo,hi_m=hi,midpoint=mid.tolist(),outward=v.tolist(),outer_m=outer)))
    return cuts


def run(out):
    base,m,host,line,level=geometry()
    data=np.load('build/evans-terrace-rays/CA_AlamedaCo_3_2021.npz')
    cuts=proposals(host,line,level,data)
    merged=shapely.union_all([shape for shape,_ in cuts])
    solids=[]
    for shape in shapely.get_parts(merged):
        solid=trimesh.creation.extrude_polygon(shape,2.65)
        x,s,y=solid.vertices.T.copy()
        solid.vertices=np.column_stack((x,level+y,s));solid.invert();solids.append(solid)
    result=package_shell(base,out,'r6411209','survey_ray_openings',dict(proposals=[p for _,p in cuts]),
                         lambda shell:trimesh.boolean.difference([shell,*solids],engine='manifold'))
    return result


if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
