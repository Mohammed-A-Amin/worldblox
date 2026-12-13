"""Replace only the crossing triangles in the shared wood node, then verify the packed route."""
import os
import re
import xml.etree.ElementTree as ET

from benchmark_native import children_by_name
from native_davis_west import payload, read_payload
from native_grinnell_crossing import closed_floor, clearance, digest
from probe import *
from worldblox.studio_preview import pack_corners, pack_node, put_bytes

KEY="strawberry-creek-northwest-w109187414"
WOOD="r00_c03_wood_9"
DECK="r00_c03_w109187414_wood-deck_9204"
EAST="r00_c03_w109187414_asphalt_9205"
BASE_SHA="45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94"

def triangles(row,packed):
    return (geometry_columns(row,packed[2][row["key"]])[0].astype(float)+row["center"])*packed[0]["metersPerStud"]+ORIGIN

def main():
    baseline=once(BASE).resolve()
    assert digest(baseline)==BASE_SHA
    before=load_place(baseline)
    oldref=next(row for row in before[0]["meshes"] if row["node"]==WOOD)
    oldxyz=triangles(oldref,before)
    remove=((oldxyz[:,:,[0,2]]-middle)**2).sum(axis=2).max(axis=1)<30
    assert int(remove.sum())==12 and oldref["faces"]==36 and not oldref["walkable"]
    local=local_meshes(BASE,middle,14,packed=before)
    grade=local["walking"]
    end_s=line.length
    surveys={}
    for i,name in enumerate(FLIGHTS):
        file=HERE.parent/'west-creek-bridge-v18'/f'{PID}-{name}.npz'
        points=np.load(file)["cloud"]
        s,l=((points[:,:2]-start)@np.array([ax,lat]).T).T
        z=points[:,2]
        keep=(s>=2.5)&(s<8.25)&(abs(l)<.58)&(z>83.40)&(z<83.75)
        surveys[name]=(s[keep],points[keep])
    s,points=surveys[FLIGHTS[0]]
    train=np.floor(s).astype(int)%2==0
    assert train.sum()>40
    flat=float(np.median(points[train,2]))
    west_s=np.array([-.08,.4,1.,1.65,end_s])
    west_l=np.array([.012,0,0,0,0])
    edges=west_l[:,None]+np.array([-.85,.85])
    deck_y=np.repeat(np.array([84.5,84.23,83.88,flat,flat-.025])[:,None],2,axis=1)
    deck_y[0]=mesh_heights(grade,xy(west_s[0],edges[0]))+.003
    deck=closed_floor(start,ax,lat,west_s,edges[:,0],edges[:,1],deck_y,.18)
    east_s=np.array([end_s,9.,10.,10.8,11.25])
    east_l=-(east_s-end_s)*.17303
    east_half=np.interp(east_s,[end_s,11.25],[.85,.65])
    east_edges=east_l[:,None]+east_half[:,None]*np.array([-1.,1.])
    east_ground=mesh_heights(grade,xy(east_s[:,None],east_edges).reshape(-1,2)).reshape(-1,2)
    east_y=np.maximum(east_ground+.003,np.repeat(np.array([flat-.025,83.59,83.62,83.64,83.65])[:,None],2,axis=1))
    east_y[0]=deck_y[-1]
    east_y[-1]=east_ground[-1]+.003
    east=closed_floor(start,ax,lat,east_s,east_edges[:,0],east_edges[:,1],east_y,.16)
    parts=[(DECK,deck,[60,37,21,255]),(EAST,east,[103,103,99,255])]
    tree=ET.parse(baseline)
    nodes=payload(tree.getroot())
    manifest,meta,*_=read_payload(nodes)
    arrays=nodes["Geometry"]
    ref=next(row for row in meta["meshes"] if row["key"]==oldref["key"])
    retained=geometry_columns(oldref,before[2][ref["key"]])
    positions=retained[0][~remove].astype(float)+np.array(ref["center"])
    center=(positions.min(axis=(0,1))+positions.max(axis=(0,1)))/2
    retained_attributes=[(positions-center,"<f4")]
    retained_attributes.extend((column[~remove],dtype) for column,dtype in zip(retained[1:],("<f4","<f4","u1"),strict=True))
    retained_blob,counts=pack_corners(retained_attributes)
    arrays.remove(children_by_name(arrays)[ref["key"]])
    put_bytes(arrays,ref["key"],retained_blob)
    ref.update(center=center.tolist(),counts=counts,faces=int((~remove).sum()))
    meta["triangles"]-=int(remove.sum())
    for name,mesh,color in parts:
        colors=np.tile(color,(len(mesh.vertices),1)).astype("u1")
        pack_node(np.eye(4),mesh.copy().apply_translation(-ORIGIN),{"vertex_colors":colors},np.zeros(3),meta["metersPerStud"],arrays,nodes["Images"],meta,name,None)
        meta["meshes"][-1]["walkable"]=True
        meta["triangles"]+=len(mesh.faces)
    manifest.text=json.dumps(meta,separators=(",",":"))
    pending=HERE/".candidate.rbxlx"
    output=HERE/"strawberry-creek-northwest.rbxlx"
    try:
        tree.write(pending,encoding="utf-8",xml_declaration=True)
        del tree,nodes,arrays
        after=load_place(pending)
        oldrows={r["node"]+":"+str(r["chunk"]):r for r in before[0]["meshes"]}
        newrows={r["node"]+":"+str(r["chunk"]):r for r in after[0]["meshes"]}
        assert before[1]==after[1] and before[3:]==after[3:]
        changed={k for k in oldrows.keys()|newrows.keys() if oldrows.get(k)!=newrows.get(k) or before[2][oldrows[k]["key"]]!=after[2][newrows[k]["key"]]}
        assert changed=={f"{name}:1" for name in (WOOD,DECK,EAST)}
        wood=newrows[f"{WOOD}:1"]
        np.testing.assert_allclose(triangles(wood,after),oldxyz[~remove],atol=.000003,rtol=0)
        for old_column,new_column in zip(retained[1:],geometry_columns(wood,after[2][wood["key"]])[1:],strict=True):
            np.testing.assert_array_equal(old_column[~remove],new_column)
        geometries=[]
        for name,mesh,color in parts:
            row=newrows[f"{name}:1"]
            read=triangles(row,after)
            assert row["walkable"] and not row.get("collisionProxy")
            np.testing.assert_allclose(read,mesh.triangles,atol=.000003,rtol=0)
            np.testing.assert_array_equal(geometry_columns(row,after[2][row["key"]])[-1],np.broadcast_to(color,(row["faces"],3,4)))
            geometries.append(dict(node=name,key=row["key"],triangles=row["faces"],bounds_east_up_south_m=[read.min(axis=(0,1)).tolist(),read.max(axis=(0,1)).tolist()],vertices_east_up_south_m=mesh.vertices.tolist(),faces=mesh.faces.tolist()))
        packed=local_meshes(BASE,middle,14,packed=after)
        errors={}
        for i,(name,(_,points)) in enumerate(surveys.items()):
            points=points[~train] if i==0 else points
            p=points[:,:2]
            errors[name]={"samples":len(p),"before_mae_m":float(np.mean(abs(mesh_heights(grade,p)-points[:,2]))),"after_mae_m":float(np.mean(abs(mesh_heights(packed["walking"],p)-points[:,2])))}
        assert all(v["after_mae_m"]<.13 and v["after_mae_m"]<.35*v["before_mae_m"] for v in errors.values()),errors
        s=np.arange(-1.7,12.01,.05)
        offsets=np.interp(s,[-1.76424211,0,end_s,20.95961482],[.26509845,0,0,-2.22446258])
        path=np.vstack([xy(s,offsets+lane) for lane in (-.42,0,.42)])
        floor=mesh_heights(packed["walking"],path)
        assert np.isfinite(floor).all()
        jumps=np.max(abs(np.diff(floor.reshape(3,-1),axis=1)),axis=1)
        blockers=[]
        for row in after[0]["meshes"]:
            if not row.get("walkable") or not row["node"].removeprefix("Collision-").startswith(("r00_c03_", "r01_c03_")):
                continue
            pts=triangles(row,after)
            xz=pts[:,:,[0,2]]
            use=((xz.min(axis=1)<=path.max(axis=0))&(xz.max(axis=1)>=path.min(axis=0))).all(axis=1)
            if use.any():
                blockers.append(pts[use])
        headroom=clearance(np.concatenate(blockers),path,floor)
        print("checks",errors,jumps.tolist(),int((headroom<2.15).sum()),flush=True)
        assert (jumps<.075).all() and (headroom>=2.15).all()
        core=xy(np.arange(2,8,.1),0)
        rendered=mesh_heights(packed["context"],core)
        deck_floor=mesh_heights(packed["walking"],core)
        assert np.max(abs(rendered-deck_floor))<.003
        assert digest(baseline)==BASE_SHA
        os.replace(pending,output)
        note=dict(status="verified",way=f"w{PID}",baseline_sha256=BASE_SHA,
            merge_spec=dict(key=KEY,baseline=str(baseline),patch=str(output),patch_sha256=digest(output),nodes="^(?:"+"|".join(map(re.escape,(WOOD,DECK,EAST)))+")$"),
            old_wood=dict(node=WOOD,key=wood["key"],removed_crossing_triangles=12,retained_unrelated_triangles=24,retained_position_max_difference_m=float(np.abs(triangles(wood,after)-oldxyz[~remove]).max())),
            geometries=geometries,validation=dict(survey_errors=errors,route_samples=len(path),max_adjacent_height_change_m=jumps.tolist(),sample_spacing_m=.05,clearance_hits_under_2_15m=int((headroom<2.15).sum()),visible_centerline_samples=len(core),unchanged_placements=True),
            limits=["Deck width and thickness reuse V20's 1.70 m and 0.18 m proxy dimensions. The west grade transition interpolates the packed concrete tie and the measured deck, with sparse returns at the upper end. Approach microgeometry and rails lack a location-matched ground reference. Collision verification is geometric on the packed mesh payload and excludes Studio runtime."])
        (HERE/"receipt.json").write_text(json.dumps(note,indent=2)+"\n")
    finally:
        pending.unlink(missing_ok=True)

if __name__=="__main__":
    main()
