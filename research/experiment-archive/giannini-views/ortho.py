from pathlib import Path
import requests,numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import map_coordinates
from worldblox.grid import Grid
import rasterio
P=Path('build/giannini-views')
import sys
year=sys.argv[1] if len(sys.argv)>1 else '2020'
res=.075; left=405; top=203; W=800;H=800
zz,xx=np.mgrid[:H,:W];xs=left+(xx+.5)*res;zs=top+(zz+.5)*res
g=Grid();ll=g.lonlat(xs,zs);tf=Transformer.from_crs(4326,2227,always_xy=True);ax,ay=tf.transform(*ll)
xmin,xmax,ymin,ymax=ax.min()-2,ax.max()+2,ay.min()-2,ay.max()+2
url=f'https://gis.cityofberkeley.info/arcgis3/rest/services/Imagery/ORTHOPHOTO_{year}_3in/ImageServer/exportImage'
tif=P/f'ortho{year}.tif'
if not tif.exists():
 params={'bbox':f'{xmin},{ymin},{xmax},{ymax}','bboxSR':2227,'imageSR':2227,'size':'900,900','format':'tiff','f':'image'}
 r=requests.get(url,params=params,timeout=45);r.raise_for_status();tif.write_bytes(r.content)
with rasterio.open(tif) as ds:
 data=ds.read()[:3];inv=~ds.transform;px,py=inv*(ax,ay)
 arr=np.stack([map_coordinates(b,[py-.5,px-.5],order=1) for b in data],axis=-1);Image.fromarray(arr).save(P/f'geo-aerial-{year}.jpg')
