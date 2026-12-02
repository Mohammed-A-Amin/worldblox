"""Plot direct flight returns against the mapped wall hit by a saved walking camera."""
import json
import sys
from pathlib import Path
import laspy
import numpy as np
from PIL import Image,ImageDraw
from pyproj import Transformer
from shapely.geometry import LineString,Point
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def profile(base,hits,cloud_path,out):
    manifest=json.loads((base/'manifest.json').read_bytes())
    grid=Grid(manifest['bounds_wsen'])
    buildings,_,_=load_map(grid,Path('.cache/osm'))
    ray=json.loads(hits.read_bytes())[7]
    poly=next(p for k,p,t in buildings if '_'+k+'_' in ray['node'])
    hit=np.array(ray['hit'])+manifest['assembled_origin_east_up_south_m']
    vertices=np.array(poly.exterior.coords)
    edges=list(zip(vertices,vertices[1:]))
    a,b=min(edges,key=lambda e:LineString(e).distance(Point(hit[[0,2]])))
    u=(b-a)/np.linalg.norm(b-a)
    n=np.array([u[1],-u[0]])
    if poly.contains(Point((a+b)/2+n*.1)):n=-n
    cloud=laspy.read(cloud_path)
    ll=Transformer.from_crs(32610,4326,always_xy=True).transform(cloud.x,cloud.y)
    xy=np.column_stack(grid.project(*ll))
    st=(xy-a)@u; off=(xy-a)@n; z=np.asarray(cloud.z)
    keep=(st>=0)&(st<=np.linalg.norm(b-a))&(abs(off)<2.5)
    st,off,z=st[keep],off[keep],z[keep]
    low=np.floor(z.min()); high=np.ceil(np.percentile(z,99.9))
    dims=(int(np.ceil(np.linalg.norm(b-a)*16)),int((high-low)*16)+1)
    img=Image.new('RGB',(dims[0],dims[1]*3),(245,245,245));d=ImageDraw.Draw(img)
    for i,(lo,hi) in enumerate([(-2.5,-.6),(-.6,.6),(.6,2.5)]):
        mask=(off>=lo)&(off<hi)&(z<=high)
        for x,y in zip(st[mask],z[mask]):
            d.point((int(x*16),i*dims[1]+int((high-y)*16)),fill=(10,55,90))
        d.text((5,i*dims[1]+3),f'{lo} to {hi} m from outline',fill='red')
    out.mkdir(exist_ok=True)
    img.save(out/'station-height.png')
    np.savez_compressed(out/'returns.npz',station=st,offset=off,height=z)
    info=dict(a=a.tolist(),b=b.tolist(),normal=n.tolist(),ray_height=float(hit[1]),ray_station=float((hit[[0,2]]-a)@u),
              points=len(st),z_range=[low,high],image_scale_px_per_m=16)
    (out/'profile.json').write_text(json.dumps(info,indent=2))
    print(info)

if __name__=='__main__':profile(*map(Path,sys.argv[1:]))
