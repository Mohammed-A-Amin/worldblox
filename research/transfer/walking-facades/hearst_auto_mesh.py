"""Cut multi-view photo openings in a closed shell and install framed glazing behind the wall."""
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
from shapely.geometry import box
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.export import write_json
from worldblox.campus_building_grade import _world_mesh
from package_ledges import face_solid,run
sys.path.append(str(Path(__file__).resolve().parents[1]/"entrance-relief"))
from restore_surveyed_gallery import package_shell


def build(base,root,cut,out):
    fid="w826209260";p=next(p for k,p,_ in load_map(Grid(),Path(".cache/osm"))[0] if k==fid)
    o,w=np.array(p.exterior.coords)[7:9];axis=w-o;axis/=np.linalg.norm(axis);n=np.array([axis[1],-axis[0]])
    edge=dict(start=o,axis=axis,outward=n)
    rows=[r for r in json.loads((root/"automatic-opening-fits.json").read_bytes()) if r["third_max_iou"]>=.65]
    cutters=[];panels=[];checks=[]
    for r in rows:
        x,y,_,width,height=r["refined_params"]
        l,b=x-width/2,y-height/2;right,t=l+width,b+height;frame=box(l,b,right,t)
        inner=box(l+.055,b+.055,right-.055,t-.055)
        cutters+=face_solid(frame,-.17,.10,edge,[0,0,0])
        panels+=face_solid(inner,-.17,-.12,edge,[69,81,87])
        panels+=face_solid(frame.difference(inner),-.17,-.055,edge,[146,148,143])
        checks.extend([(x,y,-.12),(l+.023,y,-.055),(l-.08,y,0)])
    def subtract(shell):
        revised=trimesh.boolean.difference([shell,*cutters],engine="manifold")
        assert revised.is_volume and revised.volume<shell.volume
        return revised
    profile=dict(epoch="2018-11-16",fit="Two image boxes refined by edges, confirmed by third-view box.",
                 input_boxes=[r["box_indices"] for r in rows],estimated_recess_m=.12)
    shell_report=package_shell(base,cut,fid,"dated_automatic_openings",profile,subtract)
    cameras=json.loads(Path("build/campus-hearst-2018-window/cameras.json").read_bytes())
    first=cameras[0]; cam={k:list(v) for k,v in first.items()}
    cam["target"][1]-=1.55;cam["eye"][0]+=1.5*n[0];cam["eye"][2]+=1.5*n[1]
    run(cut,[dict(edge=fid+"-e0014",features=[],footprint_edge=7,openings=[r["refined_params"] for r in rows])],
        out,False,transfer_views=[cam],trial_key="dated_photo_openings",additional_geometry=lambda *_:panels,
        evidence_metadata=profile)
    depths=[]
    for folder in [base,out]:
        meta=json.loads((folder/"manifest.json").read_bytes());sc=trimesh.load_scene(folder/"campus.glb",process=False)
        host=_world_mesh(sc,[k for k in sc.graph.nodes_geometry if "_"+fid+"_" in k],meta["assembled_origin_east_up_south_m"])
        values=[]
        for x,y,target in checks:
            xy=o+x*axis+n;pt,_,_=host.ray.intersects_location([[xy[0],y,xy[1]]],[[-n[0],0,-n[1]]],multiple_hits=False)
            assert len(pt)==1
            values.append(float((pt[0,[0,2]]-o)@n))
        depths.append(values)
    assert np.allclose(depths[1],np.array(checks)[:,2],atol=.003)
    write_json(out/"opening-depth-grade.json",dict(reopened_depths_m=depths,changed_shell=shell_report))
    print(depths)
if __name__=="__main__":build(*map(Path,sys.argv[1:]))
