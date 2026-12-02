"""Generate greenhouse type priors on full footprints before clipping to the selection."""
import argparse
from dataclasses import replace
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString, Polygon

from worldblox import build, buildings
from worldblox.grid import Grid
from worldblox.mapdata import load_map

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("variant", choices=["flat","ridged"])
args = parser.parse_args()
ridged = args.variant == "ridged"
original = build.build_building
full = [(p,t) for _,p,t in load_map(Grid(),Path(".cache/osm"))[0] if t.get("building")=="greenhouse"]

def generate(poly,tags,survey,*args,**kwargs):
    pieces,meta = original(poly,tags,survey,*args,**kwargs)
    if (tags.get("building")!="greenhouse" or meta["roof_method"]!="tag or height prior"
            or any(k in tags for k in ("roof:shape","height","building:levels","min_height"))):
        return pieces,meta
    outline = next((p for p,t in full if t==tags and p.covers(poly.representative_point())),None)
    if outline is None or len(outline.exterior.coords)!=5 or outline.interiors:
        return pieces,meta
    a,b,c,d=np.asarray(outline.minimum_rotated_rectangle.exterior.coords)[:4]
    if np.linalg.norm(b-a)<np.linalg.norm(d-a):
        a,b,c,d=b,c,d,a
    u,v=b-a,d-a
    width=np.linalg.norm(v)
    bays=max(1,round(width/6))
    model=buildings.prepare_building(poly,tags,survey)
    grade=model.wall_ground
    faces=[]
    frames=[]
    def profile(xy):
        phase=np.clip((xy-a)@v/(width*width),0,1)*bays
        return grade+3.3+1.5*(1-np.abs(2*(phase%1)-1)) if ridged else np.full(len(xy),grade+4.05)
    for j in range(2*bays):
        low,high=j/(2*bays),(j+1)/(2*bays)
        strip=Polygon([a+v*low,a+u+v*low,a+u+v*high,a+v*high])
        shape=shapely.intersection(poly,strip,grid_size=1e-7)
        for triangle in shapely.get_parts(shapely.constrained_delaunay_triangles(shape)):
            xy=np.asarray(triangle.exterior.coords)[:3]
            faces.append(xy[::-1] if np.linalg.det(xy[1:]-xy[0])>0 else xy)
        if ridged:
            # Register transverse glazing bars to the entire source footprint.
            for i in range(1,max(2,round(np.linalg.norm(u)/2.0))):
                x=a+u*i/max(2,round(np.linalg.norm(u)/2.0))
                seg=LineString([x+v*low,x+v*high]).intersection(poly.buffer(-0.026))
                if seg.geom_type!="LineString" or seg.length<0.06:
                    continue
                xy=np.asarray(seg.coords)[[0,-1]]
                path=np.column_stack((xy[:,0],profile(xy)+.025,xy[:,1]))
                frames.append(trimesh.creation.cylinder(radius=.025,sections=6,segment=path))
    xy,index=np.unique(np.round(np.vstack(faces),7),axis=0,return_inverse=True)
    tri=index.reshape(-1,3)
    edges=tri[:,[0,1,1,2,2,0]].reshape(-1,2)
    _,first,counts=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    model=replace(model,xy=xy,faces=tri,boundary=edges[first[counts==1]],roof_rgb=(147,170,168),wall_rgb=(151,176,174))
    heights=profile(xy)
    pieces=[("building",buildings.shell(model,heights))]
    if frames:
        frame=trimesh.util.concatenate(frames)
        frame.visual.face_colors=(103,112,112,255)
        pieces.append(("glazing_bars",frame))
    meta.update(min_roof_elevation_m=float(min(heights)),max_roof_elevation_m=float(max(heights)),
                experimental_greenhouse=dict(bays=bays,variant="ridged" if ridged else "flat",dimensions="inferred"))
    return pieces,meta

sys.argv=["curb_width_build.py","--all-local","--low-relief","build/berkeley-pillar-hydrants",
          "research/transfer/world-feature-inventory/curb-widths-berkeley.json","build/berkeley-greenhouse-"+args.variant]
with patch.object(build,"build_building",generate):
    runpy.run_path("research/transfer/world-feature-inventory/curb_width_build.py",run_name="__main__")
