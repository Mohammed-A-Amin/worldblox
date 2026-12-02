"""Render measured cross-sections of the Foothill path from both survey flights."""
import json
from pathlib import Path
import numpy as np
import shapely
from PIL import Image,ImageDraw
from part_roof_heights import Grid,extract,FLIGHTS


def main():
    root=Path('build/campus-coverage-preserving-roofs')
    sites=json.loads(Path('research/transfer/entrance-relief/foothill-path-ground.json').read_bytes())[0]['sites']
    xy=np.array([s['xy'] for s in sites]);line=shapely.LineString(xy)
    region=line.buffer(3)
    img=Image.new('RGB',(960,510),'white');draw=ImageDraw.Draw(img)
    result=[]
    for j,flight in enumerate(FLIGHTS):
        path=root/(flight+'-foothill-path-all.npz')
        if not path.exists():np.savez_compressed(path,points=extract(Grid(),region,flight,classes=tuple(range(32)),point_source_ids=True))
        pts=np.load(path)['points'];pts=pts[shapely.distance(line,shapely.points(pts[:,:2]))<.75]
        st=shapely.line_locate_point(line,shapely.points(pts[:,:2]))
        keep=(st>=12)&(st<=40)&(pts[:,2]>130.5)&(pts[:,2]<137)
        coords=lambda s,h:(int((s-12)*33+15),int(j*255+225-(h-130.5)*30))
        for s,h in zip(st[keep],pts[keep,2]):
            draw.point(coords(s,h),fill=(20,70,135))
        for site in sites:
            s=site['distance_m']
            if 12<=s<=40:
                x,y=coords(s,site['terrain_m']);draw.ellipse([x-1,y-1,x+1,y+1],fill=(220,80,25))
        draw.text((5,j*255+5),flight+'  | blue = survey echoes, orange = generated ground',fill='black')
        for s in range(12,41,4):draw.text((coords(s,130.5)[0],j*255+235),str(s)+' m',fill='black')
        result.append(dict(flight=flight,section_returns=int(keep.sum())))
    img.save(root/'foothill-path-profile.png')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
