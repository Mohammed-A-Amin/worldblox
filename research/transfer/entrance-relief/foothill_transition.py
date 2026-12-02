"""Evaluate two surveyed path levels at the bends of a mapped, partially covered route."""
import json
from pathlib import Path

import numpy as np
import shapely
from PIL import Image,ImageDraw
from worldblox.grid import Grid
from worldblox.survey import prepare_survey
from part_roof_heights import FLIGHTS


def run():
    folder=Path('build/campus-coverage-preserving-roofs')
    sites=json.loads(Path('research/transfer/entrance-relief/foothill-path-ground.json').read_bytes())[0]['sites']
    line=shapely.LineString([s['xy'] for s in sites])
    grid=Grid()
    survey=prepare_survey(grid,Path('.cache/worldblox'),source='alameda')
    origin=np.array(line.interpolate(28).coords[0])-[24,17]
    x,z=np.meshgrid(origin[0]+np.arange(700)*.075,origin[1]+np.arange(540)*.075)
    img=Image.fromarray(survey.color(x.ravel(),z.ravel()).reshape(540,700,3));draw=ImageDraw.Draw(img)
    px=lambda xy:tuple((np.asarray(xy)-origin)/.075)
    draw.line([px(t) for t in line.coords],fill='yellow',width=2)
    for t in range(0,65,4):
        a,b=px(line.interpolate(t).coords[0]);draw.text((a-4,b+3),str(t),fill='white',stroke_width=1,stroke_fill='black')
    img.save(folder/'foothill-route-aerial.jpg')
    results=[]
    for fl in FLIGHTS:
        cloud=np.load(folder/(fl+'-foothill-path-all.npz'))['points']
        pos=shapely.points(cloud[:,:2]);st=shapely.line_locate_point(line,pos);d=shapely.distance(line,pos)
        rows=[]
        for start in np.arange(0,52,1.):
            a=cloud[(st>=start)&(st<start+1)&(d<1.2)]
            below=a[(a[:,2]>131.85)&(a[:,2]<135.85)]
            rows.append(dict(station_m=start,lower=int((abs(a[:,2]-131.6)<.25).sum()),
                             upper=int((abs(a[:,2]-136.12)<.25).sum()),intermediate=len(below),
                             middle_median_m=float(np.median(below[:,2])) if len(below) else None))
        results.append(dict(flight=fl,stations=rows))
    return results


if __name__=='__main__':print(json.dumps(run(),indent=2))
