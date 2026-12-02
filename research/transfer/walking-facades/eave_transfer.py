"""Find continuous flat roof extensions supported on both sides of an exported facade."""
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights


def propose(data,length):
    x,d,z,c,f,l=data.T
    clean=(c==6)|((c==1)&(f==1))
    use=clean&(x>=0)&(x<length)&(d>.4)&(d<2.8)
    if use.sum()<100:return []
    low,high=np.quantile(z[use],[.05,.995])
    if high-low<4:return []
    bins=np.arange(high-2,high+.46,.15)
    h=np.histogram(z[use],bins)[0];top=bins[np.argmax(h)]+.075
    mask=clean&(abs(z-top)<.14)
    cells=[]
    for s in np.arange(.5,length,.75):
        same=mask&(abs(x-s)<.375)
        inside=same&(d<-.15)&(d>-1.4)
        outside=same&(d>.22)&(d<2.75)
        if inside.sum()<3 or outside.sum()<6:continue
        # Require a bounded outer edge, so a broad adjoining roof does not qualify.
        if (same&(d>2.75)).sum()>1:continue
        width=np.quantile(d[outside],.97)
        if not .55<width<2.5:continue
        cells.append([s,width,np.median(z[outside])])
    if len(cells)<7:return []
    cells=np.asarray(cells)
    offers=[]
    for group in np.split(cells,np.flatnonzero(np.diff(cells[:,0])>.8)+1):
        if len(group)<7:continue
        depth=np.median(group[:,1])
        if np.quantile(abs(group[:,1]-depth),.90)>.18:continue
        offers.append(dict(start_m=group[0,0]-.375,end_m=group[-1,0]+.375,height_m=np.median(group[:,2]),
                           outward_m=depth,stations=len(group)))
    return offers


def main():
    base=Path("build/campus-art-bay-panels")
    m=json.loads((base/"manifest.json").read_bytes());origin=np.array(m["assembled_origin_east_up_south_m"])
    root=Path("build/wall-observability");edges=json.loads((root/"edges.json").read_bytes())["features"]
    sc=trimesh.load_scene(base/"campus.glb",process=False)
    terrain=_world_mesh(sc,[n for n in sc.graph.nodes_geometry if n.endswith("_ground")],origin)
    nodes={}
    for name in sc.graph.nodes_geometry:
        parts=name.split("_")
        if len(parts)>3 and parts[2][:1] in ("w","r"):
            nodes.setdefault(parts[2],[]).append(name)
    rows=[];diagnostics=[];candidates=0;eligible=0
    with np.load(root/"primary_lidar.npz") as primary,np.load(root/"evaluation_only_lidar.npz") as older:
        for key,e in edges.items():
            fid=e["feature"]
            if fid=="w24025043" or len(e["members"])!=1 or e["ring"]!="exterior" or fid not in nodes:continue
            eligible+=1
            offers=propose(primary[key],e["length_m"]);candidates+=len(offers)
            if not offers:continue
            host=_world_mesh(sc,nodes[fid],origin)
            a,n,o=map(np.array,(e["axis"],e["outward"],e["start"]))
            ox,od,oz,cl,f,l=older[key].T
            for p in offers:
                s=np.linspace(p["start_m"]+.25,p["end_m"]-.25,p["stations"])
                xy=o+s[:,None]*a;h=p["height_m"];depth=p["outward_m"]
                ground=mesh_heights(terrain,xy+n*depth)
                inside=mesh_heights(host,xy-.4*n);outside=mesh_heights(host,xy+.8*depth*n)
                missing=~np.isfinite(outside)|(outside<h-.35)
                trace=dict(edge=key,inside_fraction=float(np.mean(abs(inside-h)<.4)),
                           outside_missing=float(np.mean(missing)),
                           median_roof_offset_m=float(np.median(inside[np.isfinite(inside)]-h)) if np.any(np.isfinite(inside)) else None)
                diagnostics.append(trace)
                if not np.all(np.isfinite(ground)) or np.min(h-ground)<3:continue
                if np.mean(abs(inside-h)<.4)<.8 or np.mean(missing)<.9:continue
                # The primary roof must meet an actual host wall within a plausible fascia thickness.
                rays=xy+3*n
                hits,idx,tri=host.ray.intersects_location(np.c_[rays[:,0],np.full(len(s),h-.075),rays[:,1]],
                    np.tile([-n[0],0,-n[1]],(len(s),1)),multiple_hits=False)
                trace["wall_hit_fraction"]=len(idx)/len(s)
                if len(idx)!=len(s):continue
                distances=(hits[:,[0,2]]-xy[idx])@n
                trace["median_wall_depth_m"]=float(np.median(distances))
                if not np.all((distances>=-.035)&(distances<.12)&(host.face_normals[tri][:,[0,2]]@n>.85)):continue
                koh=(ox>=s.min())&(ox<=s.max())&(od>.35)&(od<depth+.15)&((cl==6)|((cl==1)&(f==1)&(l==1)))
                match=koh&(abs(oz-h)<.19)
                occupied=len(np.unique(np.floor((ox[match]-s.min())/.75)))
                if match.sum()<8 or occupied<4 or match.sum()<3*(koh&(abs(oz-h-.55)<.19)).sum():continue
                rows.append(dict(edge=key,features=[p],host=fid,older_matches=int(match.sum()),older_stations=occupied))
    print(json.dumps(dict(eligible=eligible,candidates=candidates,rows=rows,diagnostics=diagnostics),indent=2))


if __name__=="__main__":
    main()
