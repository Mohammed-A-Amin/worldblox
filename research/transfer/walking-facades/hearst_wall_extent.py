"""Test a local wall-and-roof extension while preserving a surveyed interior roof."""
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
from shapely.geometry import Point, Polygon
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import PRIMARY, REFERENCE, prepare_survey
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from package_ledges import run,face_solid
sys.path.append(str(Path(__file__).resolve().parents[1]/"return-roofs"))
from returns_fit import extract


def main(base,out):
    m=json.loads((base/"manifest.json").read_bytes());grid=Grid(m["bounds_wsen"])
    buildings,_,_=load_map(grid,Path(".cache/osm"));fid="w826209260"
    poly=next(p for f,p,_ in buildings if f==fid)
    ring=np.asarray(poly.exterior.coords);survey=prepare_survey(grid,Path(".cache/worldblox"))
    clouds=[extract(grid,poly.buffer(7),ds) for ds in (PRIMARY,REFERENCE)]
    parts=[];rows=[];older_wall=[];older_top=[]
    for j in [0,2,4]:
        o,w=ring[j:j+2];a=w-o;length=np.linalg.norm(a);a/=length;n=np.array([a[1],-a[0]])
        assert not poly.contains(Point((o+w)/2+n*.1))
        def frame(c):
            dx=c[:,:2]-o
            return dx@a,dx@n,c[:,2]
        x,d,z=frame(clouds[0])
        wall=(x>.35)&(x<length-.35)&(abs(d)<2)&(z>72)&(z<81)
        counts,bins=np.histogram(d[wall],np.arange(-2,2.01,.1))
        peak=bins[np.argmax(counts)]+.05
        support=wall&(abs(d-peak)<.12)
        depth=np.median(d[support])
        assert depth>1 and np.ptp(z[support])>6
        xs=np.linspace(.08,length-.08,1+int(np.ceil(length/.6)))
        tops=[]
        for station in xs:
            band=(abs(x-station)<.48)&(d>.25)&(d<depth-.12)&(z>81)&(z<88)
            assert band.sum()>=3
            tops.append(np.median(z[band]))
        p=o+xs[:,None]*a+n*depth
        floor=survey.ground(*p.T)-.1
        section=Polygon([*zip(xs,floor),*zip(xs[::-1],tops[::-1])])
        edge=dict(start=o,axis=a,outward=n)
        parts+=face_solid(section,-.10,depth,edge,[201,200,193])
        rows.append(dict(edge_index=j,length_m=length,depth_m=depth,wall_returns=int(support.sum()),
                         roof_profile_m=tops))
        x2,d2,z2=frame(clouds[1]);sl=(x2>.35)&(x2<length-.35)
        older_wall.extend(clouds[1][sl&(abs(d2)<2)&(z2>72)&(z2<81),:3])
        older_top.extend(clouds[1][sl&(d2>.25)&(d2<depth-.12)&(z2>81)&(z2<88),:3])
    cam=json.loads((base/"cameras.json").read_bytes())[0]
    eye=ring[4]+n*2.3-a*2
    target=ring[4]+a*3+n*1.47
    eye_height=survey.ground(*eye)+1.65
    origin=np.array(m["assembled_origin_east_up_south_m"])
    cams=[cam,dict(eye=([eye[0],eye_height,eye[1]]-origin).tolist(),
                   target=([target[0],eye_height+1,target[1]]-origin).tolist())]
    # Inventory host key only identifies the owning shell; the three measured
    # planes are recorded individually from the footprint ring above.
    run(base,[dict(edge=fid+"-e0014",features=[],segments=rows)],out,False,
        transfer_views=cams,trial_key="surveyed_side_extent",additional_geometry=lambda *_:parts,
        evidence_metadata=dict(method="primary-flight horizontal wall modes and local roof heights; inner overlap 10 cm",
                               photo_context="https://properties.tbgpm.com/berkeley/2225-hearst/student/"))
    grade=[]
    for path in [base,out]:
        scene=trimesh.load_scene(path/"campus.glb",process=False)
        host=_world_mesh(scene,[name for name in scene.graph.nodes_geometry if "_"+fid+"_" in name],origin)
        q=np.asarray(older_wall);_,dist,_=trimesh.proximity.closest_point(host,q[:,[0,2,1]])
        q=np.asarray(older_top);h=mesh_heights(host,q[:,:2]);valid=np.isfinite(h)
        grade.append(dict(wall_samples=len(dist),wall_median_m=np.median(dist),wall_p90_m=np.percentile(dist,90),
                          roof_samples=len(q),roof_hits=int(valid.sum()),roof_mae_m=np.mean(abs(h[valid]-q[valid,2])) if valid.any() else None))
    write_json(out/"side-extent-grade.json",dict(segments=rows,older_flight=grade));print(grade)

if __name__=="__main__":main(*map(Path,sys.argv[1:]))
