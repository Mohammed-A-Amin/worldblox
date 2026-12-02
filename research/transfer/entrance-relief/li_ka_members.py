"""Recover straight, elevated members from clustered returns above a lower roof deck."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import trimesh
from worldblox.export import linear_colors
from worldblox.experiment import mesh_heights
from magnes_eave import RoofAssembly
from part_roof_heights import FLIGHTS
from package_strip_transfer import package
from hashlib import sha256
sys.path.append(str(Path(__file__).resolve().parents[1]/'world-feature-inventory'))
from package_hedges import append_mesh

def members(points,level):
    a=points[abs(points[:,2]-level)<.36];xy=a[:,:2]
    origin=xy.min(0)-.4;res=.05
    pixels=np.rint((xy-origin)/res).astype(int);raster=np.zeros(tuple(pixels.max(0)[::-1]+4),'uint8');raster[pixels[:,1],pixels[:,0]]=255
    lines=cv2.HoughLinesP(cv2.dilate(raster,np.ones((3,3),'uint8')),1,np.pi/720,19,minLineLength=32,maxLineGap=10)
    if lines is None:return []
    d=np.diff(lines.reshape(-1,2,2),axis=1)[:,0];angles=np.degrees(np.arctan2(d[:,1],d[:,0]))%180
    weights=np.linalg.norm(d,axis=1)
    result=[]
    # Find dominant orientations separately; the long outer rail and the crossbars need not be perpendicular.
    used=[]
    for _ in range(3):
        hist=np.histogram(angles,np.arange(181),weights=weights)[0];score=gaussian_filter1d(hist,1.4,mode='wrap')
        for prev in used:score[abs((np.arange(180)-prev+90)%180-90)<13]=0
        peak=int(score.argmax())
        if score[peak]<=0:break
        used.append(peak)
        take=abs((angles-peak+90)%180-90)<2.3
        angle=np.radians(peak+np.average((angles[take]-peak+90)%180-90,weights=weights[take]))
        axis=np.array([np.cos(angle),np.sin(angle)]);normal=np.array([-axis[1],axis[0]])
        st=(xy-origin)@axis;across=(xy-origin)@normal
        bins=np.arange(across.min()-.25,across.max()+.3,res)
        hist=np.histogram(across,bins)[0];sm=gaussian_filter1d(hist.astype(float),1.25)
        peaks=find_peaks(sm,distance=5,prominence=4,height=5)[0]
        for j in peaks:
            ref=(bins[j]+bins[j+1])/2
            sel=abs(across-ref)<.115
            groups=np.split(np.flatnonzero(sel)[np.argsort(st[sel])],np.flatnonzero(np.diff(np.sort(st[sel]))>.5)+1)
            for group in groups:
                if len(group)<15:continue
                span=np.ptp(st[group])
                if span<1.35:continue
                cross=across[group];width=max(.06,np.quantile(cross,.95)-np.quantile(cross,.05))
                lo,hi=st[group].min(),st[group].max();z=a[group,2]
                p=origin+normal*np.median(cross)+axis*(lo+hi)*.5
                result.append(dict(center=p.tolist(),axis=axis.tolist(),length_m=float(hi-lo),width_m=float(width),
                                   top_m=float(np.quantile(z,.85)),thickness_m=float(max(.09,np.quantile(z,.85)-np.quantile(z,.1))),points=len(group)))
    return result

def select_layers(points):
    """Propose elevated bands only for parts dominated by a single measured deck."""
    heights = points[:, 2]
    origin = np.median(heights)
    relative = heights - origin
    edges = np.arange(np.floor(relative.min()) - 1, relative.max() + 1, .1)
    counts = gaussian_filter1d(np.histogram(relative, edges)[0].astype(float), 1)
    peaks = find_peaks(counts, prominence=25, distance=14)[0]
    levels = origin + edges[peaks] + .05
    if not len(levels):
        return None
    support = [np.count_nonzero(abs(heights - level) < .36) for level in levels]
    deck = levels[np.argmax(support)]
    if max(support) <= len(points) / 2:
        return None
    def cells(mask):
        return set(map(tuple, np.floor(points[mask, :2] * 2).astype(int)))
    upper = []
    for level, count in zip(levels, support):
        if level <= deck + 2 or count < .005 * len(points):
            continue
        footprint = cells(abs(heights - level) < .36)
        below = cells(heights < level - 2)
        if len(footprint & below) >= .6 * len(footprint):
            upper.append(float(level))
    if upper:
        return dict(deck_m=float(deck), split_m=float((deck + min(upper)) / 2),
                    upper_levels_m=upper, dominant_fraction=max(support) / len(points))
    return None


def run(base,out,refine_members=None,*,echo_mode="last"):
    k='w669491486';node='r02_c01_'+k+'_0_0_0_building'
    clouds=[]
    for f in FLIGHTS:
        p=np.load(Path('build/li-ka-roof-returns')/(k+'-'+f+'.npz'))['points']
        clouds.append(p)
    raw_primary,raw_old=clouds
    primary=raw_primary[raw_primary[:,3]==raw_primary[:,4]]
    old=raw_old[raw_old[:,3]==raw_old[:,4]]
    selection=select_layers(primary)
    if selection is None:
        raise ValueError("No supported upper layers for this roof")
    split=selection['split_m']
    parts=[]
    for level in selection['upper_levels_m']:
        all_band=raw_primary[abs(raw_primary[:,2]-level)<.36]
        last_band=all_band[all_band[:,3]==all_band[:,4]]
        def occupied(points):
            return len(np.unique(np.floor(points[:,:2]*4),axis=0))
        richer=echo_mode=='adaptive' and occupied(all_band)>=2*occupied(last_band)
        sample=all_band if echo_mode=='all' or richer else last_band
        parts.extend(members(sample,level))
    if refine_members is not None:
        parts=refine_members(parts)
    m=json.loads((base/'manifest.json').read_bytes());org=np.array(m['assembled_origin_east_up_south_m'])
    sc=trimesh.load_scene(base/'campus.glb',process=False);t,key=sc.graph[node];off=org+t[:3,3];roof=sc.geometry[key]
    # The roof below the open grid is separately observed in the lower last returns.
    from scipy.spatial import cKDTree
    deck=primary[primary[:,2]<split];tree=cKDTree(deck[:,:2]);v=roof.vertices.copy()
    positions,inv=np.unique(v,axis=0,return_inverse=True)
    up=np.unique(inv[roof.faces[roof.face_normals[:,1]>1e-8]]);down=np.unique(inv[roof.faces[roof.face_normals[:,1]<-1e-8]])
    for j in np.setdiff1d(up,down):
        xy=(positions[j]+off)[[0,2]];idx=tree.query_ball_point(xy,1.35)
        if len(idx)>=8 and np.linalg.eigvalsh(np.cov(deck[idx,:2].T)).min()>.035:positions[j,1]=np.median(deck[idx,2])-off[1]
    selected=positions[inv];trial=trimesh.Trimesh(selected.astype('f4'),roof.faces,process=True)
    assert trial.is_watertight and trial.is_winding_consistent
    beams=[]
    for p in parts:
        u=np.array(p['axis']);normal=np.array([-u[1],u[0]])
        transform=np.eye(4);transform[[0,2],0]=u;transform[[0,2],2]=normal
        transform[:3,3]=[p['center'][0],p['top_m']-p['thickness_m']/2,p['center'][1]]
        beam=trimesh.creation.box([p['length_m'],p['thickness_m'],p['width_m']],transform=transform)
        beams.append(beam)
    merged=trimesh.util.concatenate(beams);merged.apply_translation(-off);merged.visual.vertex_colors=linear_colors(np.array([[145,149,150,255]],dtype='uint8'))[0]
    raw=RoofAssembly((base/'campus.glb').read_bytes());prim,=raw.tree['meshes'][raw.nodes[node]['mesh']]['primitives'];raw._append_vec3(prim,'POSITION',selected)
    newnode='r02_c01_li_ka_upper_members'
    append_mesh(raw,newnode,merged,'r02_c01_ground')
    out.mkdir();raw.write(out/'campus.glb');report=out/'edit.json'
    report.write_text(json.dumps([dict(node=node,vertices_changed=len(up),primary_level_m=float(np.median(deck[:,2])))]));package(base,out,report)
    manifest=json.loads((out/'manifest.json').read_bytes());row=next(r for r in manifest['tiles'] if r['id']=='r02_c01')
    tile=out/row['glb'];raw=RoofAssembly(tile.read_bytes());append_mesh(raw,newnode,merged,'r02_c01_ground');raw.write(tile)
    row.update(sha256=sha256(tile.read_bytes()).hexdigest(),meshes=row['meshes']+1,triangles=row['triangles']+len(merged.faces))
    piece=next(f for f in manifest['features'] if f['id']==k)['pieces'][0];piece.pop('tested_roof_edge',None)
    piece['deck_refit']=dict(source=FLIGHTS[0],method='local low-layer median',**selection)
    piece['upper_members']=dict(node=newnode,count=len(parts),source=FLIGHTS[0],returns=echo_mode,material_color='estimated')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));quality=json.loads((out/'quality.json').read_bytes());quality['mesh_count']+=1;quality['triangles']+=len(merged.faces);(out/'quality.json').write_text(json.dumps(quality,indent=2))
    (out/'cameras.json').write_bytes((base/'cameras.json').read_bytes())
    candidate=trimesh.load_scene(out/'campus.glb',process=False);xy=old[:,:2]-off[[0,2]]
    _,kk=candidate.graph[newnode];beam=mesh_heights(candidate.geometry[kk],xy)+off[1]
    _,rk=candidate.graph[node];low=mesh_heights(candidate.geometry[rk],xy)+off[1];before=mesh_heights(roof,xy)+off[1]
    upper=old[:,2]>split;hit=upper&np.isfinite(beam)
    return dict(selection=selection,members=parts,held_upper=int(upper.sum()),beam_hits=int(hit.sum()),
                aligned_within_50cm=int((hit&(abs(beam-old[:,2])<.5)).sum()),
                held_lower=int((~upper).sum()),lower_under_beam=int((~upper&np.isfinite(beam)).sum()),
                lower_mae_before=float(np.nanmean(abs(before[~upper]-old[~upper,2]))),
                lower_mae_after=float(np.nanmean(abs(low[~upper]-old[~upper,2]))))
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
