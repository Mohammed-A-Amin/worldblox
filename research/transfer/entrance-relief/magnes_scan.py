"""Rasterize wall-normal distance and return strength in a common facade elevation frame."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.stats import binned_statistic_2d
from shapely.geometry import LineString
from worldblox.grid import Grid
from doorway_returns import HERE,extract
reg=json.loads((HERE/'magnes-registration.json').read_bytes())
edge=np.array(reg['east_south_ends']);u=edge[1]-edge[0];u/=np.linalg.norm(u);n=np.array([u[1],-u[0]])
root=Path('build/magnes-drive')
im=Image.new('RGB',(900,660),'white');draw=ImageDraw.Draw(im)
for i,dataset in enumerate(reg['flights']):
    data=extract(Grid(),LineString(edge).buffer(2),dataset,classes=(0,1,6),point_source_ids=True,intensity=True)
    station=(data[:,:2]-edge[0])@u;depth=(data[:,:2]-edge[0])@n;z=data[:,2]
    keep=(abs(depth)<1.1)&(z>59)&(z<72.5)&(station>=0)&(station<45)
    np.savez_compressed(root/(dataset+'-wall.npz'),station=station[keep],depth=depth[keep],z=z[keep],intensity=data[keep,6],strip=data[keep,5])
    bins=[np.arange(451)*.1,59+np.arange(136)*.1]
    for j,vals in enumerate([depth,np.log1p(data[:,6])]):
        raster=binned_statistic_2d(station[keep],z[keep],vals[keep],statistic='median',bins=bins).statistic.T[::-1]
        lo,hi=np.nanquantile(raster,[.05,.95]); bright=np.nan_to_num((raster-lo)/(hi-lo)).clip(0,1)
        rgb=np.repeat((bright*255).astype('uint8')[:,:,None],3,axis=2)
        rgb[~np.isfinite(raster)]=[190,207,216]
        patch=Image.fromarray(rgb).resize((900,140),Image.Resampling.NEAREST)
        top=i*330+j*160;im.paste(patch,(0,top+18))
        draw.text((3,top+2),dataset+' | '+['distance from mapped wall','return intensity'][j],fill='black')
im.save(root/'laser-elevation.jpg')
