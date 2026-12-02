"""Install local-plane facade observations in the assembled and tile GLBs."""
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import trimesh
from shapely.geometry import Polygon,box
from shapely.ops import unary_union
from worldblox.campus_building_grade import _world_mesh
from worldblox.export import linear_colors,write_json
from worldblox.experiment import mesh_heights
from worldblox.verify import verify
sys.path.append(str(Path(__file__).resolve().parents[1]/"world-feature-inventory"))
from package_hedges import RoofAssembly,append_mesh,digest


def face_solid(shape,depth,outer,edge,rgb):
    parts=[]
    a,n,o=map(np.asarray,(edge["axis"],edge["outward"],edge["start"]))
    for poly in getattr(shape,"geoms",[shape]):
        if not isinstance(poly,Polygon) or poly.area<.002:continue
        mesh=trimesh.creation.extrude_polygon(poly,height=outer-depth,engine="earcut")
        mesh.apply_transform([[a[0],0,n[0],o[0]+n[0]*depth],[0,1,0,0],[a[1],0,n[1],o[1]+n[1]*depth],[0,0,0,1]])
        mesh.visual.vertex_colors=linear_colors([[*rgb,255]])[0]
        parts.append(mesh)
    return parts


def cladding(host,terrain,edge,cut,openings=()):
    a,n,o=map(np.asarray,(edge["axis"],edge["outward"],edge["start"]))
    tri=host.triangles;dx=tri[:,:,[0,2]]-o
    use=(host.face_normals[:,[0,2]]@n>.99)&(abs((dx@n).mean(1))<.04)
    faces=unary_union([Polygon(v) for v in np.stack((dx[use]@a,tri[use][:,:,1]),axis=2)])
    length=edge["length_m"]
    ds=np.linspace(0,length,1+int(np.ceil(length/.3)))
    ground=mesh_heights(terrain,o+ds[:,None]*a+n*.15)
    lower=Polygon([*zip(ds,ground-.05),(length,cut),(0,cut)]).buffer(0)
    lower=faces.intersection(lower)
    upper=faces.intersection(box(0,cut,length,150))
    frames=[]
    for item in openings:
        x0,y0,x1,y1=item["bounds"]
        shape=box(x0,y0,x1,y1)
        if shape.intersection(faces).area<.88*shape.area: continue
        lower=lower.difference(shape)
        upper=upper.difference(shape)
        frames+=face_solid(shape,.002,.018,edge,[76,89,94])
        border=.065
        rim=shape.difference(box(x0+border,y0+border,x1-border,y1-border))
        frames+=face_solid(rim,.018,.14,edge,[176,177,160])
        divisions=3 if x1-x0>2.8 else 2
        for fraction in item.get("vertical_dividers", [i/divisions for i in range(1,divisions)]):
            u=x0+fraction*(x1-x0)
            frames+=face_solid(box(u-.028,y0+border,u+.028,y1-border),.018,.085,edge,[96,103,97])
        y=y0+.68*(y1-y0)
        frames+=face_solid(box(x0+border,y-.03,x1-border,y+.03),.018,.085,edge,[96,103,97])
        frames+=face_solid(box(x0-.06,y0-.08,x1+.06,y0),.09,.22,edge,[97,107,98])
    thickness=.115 if openings else .025
    parts=frames+face_solid(lower,.002,thickness,edge,[130,89,76])+face_solid(upper,.002,thickness,edge,[226,222,208])
    # The site study describes painted wooden trim. The section is estimated.
    parts+=face_solid(faces.intersection(box(0,cut-.09,length,cut+.09)),thickness-.001,thickness+.07,edge,[59,80,73])
    return parts


def run(base,observations,out,skin,photo=None,transfer_views=None,trial_key="transferred_facade_ledges",additional_geometry=None,evidence_metadata=None):
    m,q,src=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    assert digest(base/"campus.glb")==m["assembly_sha256"]
    inventory=Path("build/wall-observability")
    edges=json.loads((inventory/"edges.json").read_bytes())["features"]
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    origin=np.array(m["assembled_origin_east_up_south_m"])
    rows={r["id"]:r for r in m["tiles"]}; hosts={f["id"]:f for f in m["features"]}
    changes={};cams=list(json.loads((base/"cameras.json").read_bytes())[1:2])
    for obs in observations:
        e=edges[obs["edge"]]; fid,=e["members"];tile=hosts[fid]["owner"]
        node,=[s for s in scene.graph.nodes_geometry if "_"+fid+"_" in s and s.endswith("_building")]
        host=_world_mesh(scene,[node],origin)
        terrain=_world_mesh(scene,[tile+"_ground"],origin)
        parts=additional_geometry(obs,e) if additional_geometry else []
        for feature in obs["features"]:
            a,b,y=(feature[k] for k in ("start_m","end_m","height_m"))
            parts+=face_solid(box(a,y-.10,b,y),-.04,feature["outward_m"],e,[72,88,82] if fid=="w185769363" else [172,163,148])
            if "guard" in feature:
                from balcony_returns import meshes
                parts+=meshes(feature,e)
        if skin and fid=="w185769363":
            balcony=min(obs["features"],key=lambda v:v["height_m"])
            parts+=cladding(host,terrain,e,balcony["height_m"],photo["inferred_openings"] if photo else ())
            if photo:
                # Front and both returns of the guard are visible in the co-op photo.
                # Its height, section and picket spacing are estimates.
                lo,hi,y,depth=[balcony[k] for k in ("start_m","end_m","height_m","outward_m")]
                for z in (y+.12,y+.94):
                    parts+=face_solid(box(lo,z,hi,z+.035),depth-.035,depth,e,[53,57,53])
                    for u in (lo,hi):
                        parts+=face_solid(box(u-.018,z,u+.018,z+.035),.115,depth,e,[53,57,53])
                for u in np.linspace(lo+.02,hi-.02,int((hi-lo)/.14)+1):
                    parts+=face_solid(box(u-.012,y,u+.012,y+.94),depth-.026,depth,e,[53,57,53])
            axis,n,o=map(np.array,(e["axis"],e["outward"],e["start"]))
            pt=o+axis*10.5;eye=pt+n*7+axis*3
            h=mesh_heights(terrain,eye[None])[0]
            cams.append(dict(eye=([eye[0],h+1.65,eye[1]]-origin).tolist(),
                             target=([pt[0],134,pt[1]]-origin).tolist()))
        if not parts:continue
        mesh=trimesh.util.concatenate(parts)
        assert mesh.is_volume
        mesh.apply_translation(-origin-np.array(rows[tile]["translation_in_assembled_m"]))
        suffix = obs["edge"].split("-")[-1] + "_transfer_ledge" if transfer_views is not None else "observed_ledge"
        if trial_key != "transferred_facade_ledges":
            suffix += "_" + trial_key
        changes.setdefault(tile,[]).append((tile+"_"+fid+"_"+suffix,mesh))
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.jpg","*.png","screen.json"))
    assembly=RoofAssembly((base/"campus.glb").read_bytes())
    for tile,parts in changes.items():
        t=rows[tile];p=out/t["glb"];raw=RoofAssembly(p.read_bytes())
        for name,mesh in parts:
            for writer in (raw,assembly):append_mesh(writer,name,mesh,tile+"_ground")
            tris=len(mesh.faces)
            t["triangles"]+=tris;t["meshes"]+=1;q["triangles"]+=tris;q["mesh_count"]+=1
            q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],tris)
        raw.write(p);t["sha256"]=digest(p)
    assembly.write(out/"campus.glb")
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    if transfer_views is not None:
        cams = transfer_views
        default_evidence = dict(assumed_thickness_m=.10, material="inferred neutral finish",
                                evidence="two flights plus exported wall contact and terrain clearance")
        src[trial_key] = dict(observations=observations, **(evidence_metadata or default_evidence))
    else:
        src["walking_facade_trial"]=dict(observations=observations,assumed_ledge_thickness_m=.10,
        field_description="https://whoownsthepast.com/fall-2015-projects/davis-house-berkeley/",davis_street_cladding=skin,photo_plane=photo)
    for k,v in [("manifest",m),("sources",src),("quality",q),("cameras",cams)]:write_json(out/(k+".json"),v)
    verify(out)


if __name__=="__main__":
    base,obs,out=map(Path,sys.argv[1:4]);run(base,json.loads(obs.read_bytes()),out,"--skin" in sys.argv,
        json.loads(Path(sys.argv[sys.argv.index("--photo")+1]).read_bytes()) if "--photo" in sys.argv else None,
        json.loads(Path(sys.argv[sys.argv.index("--views")+1]).read_bytes()) if "--views" in sys.argv else None)
