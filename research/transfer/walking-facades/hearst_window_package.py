"""Render a dated street-window measurement on its matched shell with estimated frame depth."""
import json
from pathlib import Path
import sys
import numpy as np
from shapely.geometry import box
from package_ledges import face_solid,run
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.export import write_json
from worldblox.campus_building_grade import _world_mesh
import trimesh


def package(base,control,out,divider_check=None):
    fit=next(r for r in json.loads(control.read_bytes()) if r.get("fit")=="paint and mapped hydrant")
    q=np.array(fit["corners_m"]);grid=Grid();survey=prepare_survey(grid,Path(".cache/worldblox"))
    fid="w826209260";poly=next(p for k,p,t in load_map(grid,Path(".cache/osm"))[0] if k==fid)
    o,w=np.array(poly.exterior.coords)[7:9];a=w-o;a/=np.linalg.norm(a);n=np.array([a[1],-a[0]])
    st=(q[:,[0,2]]-o)@a;z=q[:,1]
    x0,x1=st[[1,2]].mean(),st[[0,3]].mean();y0,y1=z[2:].mean(),z[:2].mean()
    edge=dict(start=o,axis=a,outward=n);r=box(x0,y0,x1,y1);b=.05
    inner=box(x0+b,y0+b,x1-b,y1-b)
    parts=face_solid(inner,-.045,.022,edge,[67,76,79])
    parts+=face_solid(r.difference(inner),-.045,.085,edge,[162,159,152])
    # Image shows a vertical dividing bar; its dimensions and finish are estimated.
    fraction=.5 if divider_check is None else json.loads(divider_check.read_bytes())["divider_from_photo_left"]
    # Station increases toward image-left along this frontage.
    middle=x1-fraction*(x1-x0)
    parts+=face_solid(box(middle-.025,y0+b,middle+.025,y1-b),.018,.06,edge,[158,155,148])
    target=o+(x0+x1)/2*a;eye=target+6*n+2*a
    origin=np.array(json.loads((base/"manifest.json").read_bytes())["assembled_origin_east_up_south_m"])
    cam=dict(eye=([eye[0],survey.ground(*eye)+1.65,eye[1]]-origin).tolist(),
             target=([target[0],(y0+y1)/2,target[1]]-origin).tolist())
    run(base,[dict(edge=fid+"-e0014",features=[],footprint_edge=7,fit_corners_m=q.tolist(),divider_fraction_from_left=fraction)],out,
        False,transfer_views=[cam],trial_key="dated_street_window",additional_geometry=lambda *_:parts,
        evidence_metadata=dict(epoch="2018-11-16",source="KartaView photo IDs 332133633, 332133635, 332133637",
        observed="window perimeter",estimated="depth, finish, frame and divider widths",
        current_correspondence="unverified",plane_offset_m=((q[:,[0,2]]-o)@n).tolist()))
    hits=[]
    for path in (base,out):
        sc=trimesh.load_scene(path/"campus.glb",process=False)
        host=_world_mesh(sc,[k for k in sc.graph.nodes_geometry if "_"+fid+"_" in k],origin)
        depths=[]
        for x,y in [(x0+.025,(y0+y1)/2),(x0+.25,(y0+y1)/2),(middle,(y0+y1)/2),(x0-.15,(y0+y1)/2)]:
            xy=o+x*a+n
            pt,_,_=host.ray.intersects_location([[xy[0],y,xy[1]]],[[-n[0],0,-n[1]]],multiple_hits=False)
            assert len(pt)==1
            depths.append(float((pt[0,[0,2]]-o)@n))
        hits.append(depths)
    print(hits)
    assert np.allclose(hits[1][:3],[.085,.022,.06],atol=.005) and abs(hits[1][3]-hits[0][3])<.001
    write_json(out/"window-readback.json",dict(probes=["outer frame","glass","bar","beside opening"],depth_m=hits,
               width_m=x1-x0,height_m=y1-y0,divider_fraction_from_left=fraction))
if __name__=="__main__":package(*map(Path,sys.argv[1:]))
