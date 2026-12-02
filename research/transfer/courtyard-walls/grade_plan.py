"""Check symbol centers against visual picks and stability under rendering resolution."""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from automatic_plan import detect

here=Path(__file__).resolve().parent
plan=json.loads((here/'automatic-plan.json').read_bytes())['levels']
level=plan['C']
x,y,w,h=level['court_xywh_px']
# Visual picks in a 650x646 display of the 1615,2410 to 2380,3170 page crop.
hand={'south':[66,122,180,237,296,353,412,470,528,586],
      'north':[61,397,456,516,573],
      'east':[70,165,246,305,362,420,478,539,596],
      'west':[69,128,185,243,301,360,417,475,534,591]}
results={}
for side,clicks in hand.items():
    wall=level['walls'][side]
    horizontal=side in ('south','north')
    px=1615+np.array(clicks)*765/650 if horizontal else 2410+np.array(clicks)*760/646
    meters=(px-(x if horizontal else y))*wall['length']/(w if horizontal else h)
    pred=np.mean(wall['symbols_m'],axis=1)
    distances=abs(meters[:,None]-pred)
    i,j=linear_sum_assignment(distances)
    results[side]=dict(reference=len(clicks),detected=len(pred),within_20cm=int(np.sum(distances[i,j]<.20)),
                       max_center_disagreement_m=float(max(distances[i,j])))
tests={}
for label in 'CDE':
    path=Path(f'.cache/courtyard-plan/{label.lower()}4400.png')
    image=cv2.imread(str(path),0)
    lengths={k:v['length'] for k,v in level['walls'].items()}
    for scale in (.75,1.25):
        sample=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
        walls=detect(sample,lengths)['walls']
        tests[f'{label}_{scale}']={k:len(v['symbols_m']) for k,v in walls.items()}
blank=detect(np.full((800,800),255,dtype=np.uint8),lengths)
assert blank["court_xywh_px"] is None
schematic=detect(cv2.imread(".cache/courtyard-plan/schematic4400.png",0),lengths)
negative={key:len(wall["symbols_m"]) for key,wall in schematic["walls"].items()}
assert not any(negative.values())
print(json.dumps(dict(level_C=results,resampling=tests,schematic_counts=negative,blank=blank),indent=2))
