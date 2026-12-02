"""Register courtyard plan corners and recover window-symbol runs on two continuous walls."""
import json
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
import shapely
from worldblox.grid import Grid
from worldblox.mapdata import load_map

directory=Path('.cache/courtyard-plan')
guide=directory/'guide.pdf'
rows={}
# Coordinates of the four corners at each page's original 1,100-pixel render.
pages={'D':('d4400',[[416,616],[610,616],[610,785],[416,785]],2461,2442),
       'E':('e4400',[[415,604],[584,604],[584,772],[415,772]],2412,2338)}
buildings,_,_=load_map(Grid(),Path('.cache/osm'))
host=next(p for fid,p,_ in buildings if fid=='r18934')
edges=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features']
corners=np.array([edges[f'r18934-e00{i}']['start'] for i in (30,29,28,31)])
for label,(file,px,top,right) in pages.items():
    px=np.array(px,dtype=float)*4
    pixels=np.asarray(Image.open(directory/(file+'.png')).convert('L'))
    controls=np.array([[198,174],[611,220],[185,283],[600,293],[689,542],[689,855],[293,855]])*4 if label=='D' else np.array([[223,164],[584,208],[214,237],[578,283],[654,531],[654,842],[305,842]])*4
    alternatives=[]
    homogeneous=lambda v:np.column_stack((v,np.ones(len(v))))
    for direction in [1,-1]:
        for rotate in range(4):
            target=np.roll(corners[::direction],rotate,axis=0)
            mapping=np.linalg.lstsq(homogeneous(px),target,rcond=None)[0]
            discrepancy=shapely.distance(shapely.points(homogeneous(controls)@mapping),host.exterior)
            alternatives.append((float(np.median(discrepancy)),direction,rotate,discrepancy))
    alternatives.sort(key=lambda v:v[0])
    score,sign,rotation,error=alternatives[0]
    assert sign==1 and rotation==0, alternatives
    heldout=[]
    for i in range(4):
        keep=np.arange(4)!=i
        a=np.linalg.solve(homogeneous(px[keep]),corners[keep])
        heldout.append(float(np.linalg.norm(homogeneous(px)[i]@a-corners[i])))
    walls={}
    for side,start,end,scan,mask in [('south',0,1,top,pixels[top,:]),('west',1,2,right,pixels[:,right])]:
        dim=0 if side=='south' else 1
        begin,finish=np.round(px[[start,end],dim]).astype(int)
        bits=mask[begin:finish]<100
        changes=np.diff(np.r_[False,bits,False].astype(int))
        spans=np.column_stack([np.where(changes==1)[0],np.where(changes==-1)[0]])
        length=float(np.linalg.norm(corners[end]-corners[start]))
        metric=spans*length/(finish-begin)
        windows=metric[((metric[:,1]-metric[:,0])>.75)&((metric[:,1]-metric[:,0])<2.2)]
        walls[side]=dict(length=length,symbols_m=windows.tolist())
    rows[label]=dict(outer_controls_m=error.tolist(),median_control_m=score,runner_up_m=alternatives[1][0],corner_leave_one_out_m=heldout,walls=walls)
print(json.dumps(dict(source_sha256=hashlib.sha256(guide.read_bytes()).hexdigest(),levels=rows),indent=2))
