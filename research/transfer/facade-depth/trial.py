"""Cut measured upper-facade relief into an actual building shell using local survey support."""
import argparse
import json
import sys
from pathlib import Path

import manifold3d as md
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.ndimage import median_filter

from worldblox.experiment import mesh_heights
from worldblox.terrain import TerrainFaces

sys.path.append(str(Path(__file__).resolve().parents[2] / "berkeley/wall-observability"))
from setback_trial import RoofAssembly, set_mesh


def frame(data):
    a, d, v = data["a"], data["d"], data["v"]
    # In this frame X is station, Y points towards the observer and Z is elevation.
    return np.array([[d[0],0,d[1],-d@a],[v[0],0,v[1],-v@a],[0,1,0,0],[0,0,0,1]])


def field(shell, data, low, high, period=None, bay_profile=False):
    stations = np.arange(1., np.linalg.norm(data["a"]-data["b"])-1., .5)
    elevations = np.arange(low, high+.01, .5)
    x, z = np.meshgrid(stations, elevations)
    xy = np.column_stack([x.ravel(), z.ravel()])
    base = mesh_heights(shell, xy).reshape(x.shape)
    if not np.isfinite(base).all():
        raise ValueError("The research window must lie entirely on the visible shell.")
    st, h, n, strips = [data[key] for key in ("st", "z", "side", "src")]
    tree = cKDTree(np.column_stack([st, h]))
    depth = base.copy().ravel()
    supported = 0
    for i, indices in enumerate(tree.query_ball_point(xy, .55)):
        values = n[indices]
        if len(values)<5 or len(np.unique(strips[indices]))<2:
            continue
        q1, mid, q3 = np.percentile(values, [25,50,75])
        if q3-q1 > .30 or abs(mid-depth[i]) > 2:
            continue
        depth[i] = min(mid, depth[i])
        supported += 1
    if period:
        # Pool the same part of successive storeys. Require several observed storeys
        # and reject the shared profile wherever it conflicts with a local return cluster.
        reference = (h >= low) & (h <= high)
        for col, station in enumerate(stations):
            near = reference & (abs(st-station) <= .40)
            hz, dep, ids = h[near], n[near], strips[near]
            for row, elevation in enumerate(elevations):
                phase = (hz-elevation+period/2) % period - period/2
                pick = abs(phase) <= .22
                if bay_profile:
                    if len(dep)<30 or len(np.unique(ids))<2 or np.ptp(hz)<2*period:
                        continue
                    # Use the all-storey median as a backing plane at this station
                    # where the narrower phase slice has too little information.
                    target = np.median(dep)
                    if pick.sum()>=10 and len(np.unique(np.rint((hz[pick]-elevation)/period)))>=3:
                        q1,mid,q3=np.percentile(dep[pick],[25,50,75])
                        if q3-q1<.5:
                            target = mid
                    if abs(target-base[row,col])<=4:
                        depth[row*x.shape[1]+col] = min(target,base[row,col])
                    continue
                if pick.sum() < 12 or len(np.unique(ids[pick])) < 2:
                    continue
                if len(np.unique(np.rint((hz[pick]-elevation)/period))) < 3:
                    continue
                first, center, third = np.percentile(dep[pick], [25,50,75])
                if third-first > .24 or abs(base[row,col]-center)>2:
                    continue
                direct = dep[abs(hz-elevation)<.3]
                if len(direct)>=3 and abs(np.median(direct)-center)>.30:
                    continue
                depth[row*x.shape[1]+col] = min(center,base[row,col])
    recess = np.maximum(0,base-depth.reshape(x.shape))
    recess = np.minimum(recess, median_filter(recess,size=(3,3)))
    recess[[0,-1],:] = 0
    recess[:,[0,-1]] = 0
    return x, z, base, recess, supported


def body(x,z,front,outer):
    vertices = np.column_stack([x.ravel(),front.ravel(),z.ravel()])
    other = vertices.copy()
    other[:,1] = outer
    n = len(vertices)
    index = np.arange(n).reshape(x.shape)
    a,b,c,d = [g.ravel() for g in (index[:-1,:-1],index[:-1,1:],index[1:,1:],index[1:,:-1])]
    faces = np.vstack([np.column_stack([a,b,c]),np.column_stack([a,c,d])])
    perimeter = np.r_[index[0,:],index[1:,-1],index[-1,-2::-1],index[-2:0:-1,0]]
    a,b = perimeter,np.roll(perimeter,-1)
    sides = np.vstack([np.column_stack([b,a,a+n]),np.column_stack([b,a+n,b+n])])
    solid=trimesh.Trimesh(np.vstack([vertices,other]),np.vstack([faces,faces[:,::-1]+n,sides]),process=False)
    if solid.volume<0:solid.invert()
    return solid


def grade(shell, data, low, high):
    mask = (data["z"]>=low)&(data["z"]<=high)
    xy = np.column_stack([data["st"][mask],data["z"][mask]])
    return mesh_heights(shell,xy)-data["side"][mask]


def run(args):
    source,out = args.source,args.output
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/"manifest.json").read_bytes())
    origin=np.array(manifest["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(source/"campus.glb",process=False)
    node,=[n for n in scene.graph.nodes_geometry if "_"+args.feature+"_" in n and n.endswith("_building")]
    t,key=scene.graph[node]
    original=scene.geometry[key]
    shell=original.copy()
    samples,older=[np.load(f"{args.prefix}-{i}-{args.wall}.npz") for i in (0,1)]
    if args.hold_level is not None:
        level_start=args.low+args.hold_level*args.period
        held=(samples["z"]>=level_start)&(samples["z"]<level_start+args.period)
    elif args.hold_strip is not None:
        held=samples["src"]==args.hold_strip
    else:
        held=None
    if held is not None:
        strip=held
        if not strip.any():
            raise ValueError("Requested construction subset was empty.")
        def subset(mask):
            return {k: samples[k][mask] if k in {"st","z","side","src"} else samples[k]
                    for k in samples.files}
        older, samples = subset(strip), subset(~strip)
    world=frame(samples)
    local=world@trimesh.transformations.translation_matrix(origin)@t
    shell.apply_transform(local)
    if not shell.is_volume:
        shell.merge_vertices()
    x,z,base,recess,support=field(shell,samples,args.low,args.high,args.period,args.bay_profile)
    plane_columns = None
    if args.continuous:
        from continuous import continuous_depth
        front,plane_columns=continuous_depth(x[0],z[:,0],base,samples,args.period,args.flat)
        recess=base-front
        recess[[0,-1],:]=0
        recess[:,[0,-1]]=0
    # A small positive margin keeps unsupported nodes outside the baseline shell.
    cutter=body(x,z,base-recess+.015,base.max()+2)
    reduced=md.Manifold(md.Mesh64(cutter.vertices.copy(),cutter.faces.astype("uint64"))).simplify(.035).to_mesh64()
    cutter=trimesh.Trimesh(reduced.vert_properties[:,:3], reduced.tri_verts, process=False)
    candidate=(trimesh.boolean.difference([shell,cutter],engine="manifold")
               if np.any(recess>.015) else shell.copy())
    assert candidate.is_volume
    candidate.apply_transform(np.linalg.inv(local))
    candidate.visual.vertex_colors=original.visual.vertex_colors[cKDTree(original.vertices).query(candidate.vertices)[1]]
    raw=RoofAssembly((source/"campus.glb").read_bytes())
    if np.any(recess>.015):
        set_mesh(raw,node,candidate)
        raw.write(out/"campus.glb")
    else:
        from shutil import copyfile
        copyfile(source/"campus.glb",out/"campus.glb")
    saved=trimesh.load_scene(out/"campus.glb",process=False)
    new=saved.geometry[saved.graph[node][1]].copy()
    new.apply_transform(local)
    before,after=[grade(s,older,args.low,args.high) for s in (shell,new)]
    valid=np.isfinite(before)&np.isfinite(after)
    changed=valid&(abs(after-before)>.05)
    report=dict(nodes=int(x.size),two_strip_supported=support,nodes_recessed_over_10cm=int((recess>.1).sum()),
                old_faces=len(shell.faces),new_faces=len(new.faces),older_total=len(before),older_common=int(valid.sum()),
                changed_over_5cm=int(changed.sum()))
    if plane_columns is not None:
        report["continuous_columns"] = plane_columns
    for mask,label in [(valid,"all"),(changed,"changed")]:
        report[label]=[float(np.mean(abs(v[mask]))) if mask.any() else None for v in (before,after)]
    eye=[x.mean()-7,base.max()+15,args.low-5]
    target=[x.mean(),np.median(base),args.low+6]
    def camera(p):
        return (trimesh.transform_points([p],np.linalg.inv(world))[0]-origin).tolist()
    eye = camera(eye)
    point = np.array(eye)[[0,2]] + origin[[0,2]]
    for tile in manifest["tiles"]:
        w,n,e,s=tile["bounds_east_south_m"]
        if w<=point[0]<=e and n<=point[1]<=s:
            heights=np.load(source/"terrain"/(tile["id"]+".npy"))
            eye[1]=float(TerrainFaces((w,n,e,s),heights).height(point[None,:])[0]+1.65-origin[1])
            break
    (out/"cameras.json").write_text(json.dumps([dict(eye=eye,target=camera(target))]))
    (out/"grade.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","output"):p.add_argument(key,type=Path)
    for key in ("feature","prefix"):p.add_argument(key)
    p.add_argument("wall",type=int)
    for key in ("low","high"):p.add_argument(key,type=float)
    p.add_argument("--period",type=float)
    p.add_argument("--bay-profile",action="store_true")
    p.add_argument("--continuous",action="store_true")
    p.add_argument("--flat",action="store_true",help="Ablate storey variation on the same supported planes")
    p.add_argument("--hold-strip",type=int,help="Score a withheld construction strip in place of the older survey")
    p.add_argument("--hold-level",type=int,help="Score a withheld storey interval from the construction survey")
    args=p.parse_args()
    if args.continuous and not args.period:
        p.error("--continuous requires a measured period")
    run(args)
