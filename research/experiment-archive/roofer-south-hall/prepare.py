import json,hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from pyproj import CRS, Transformer
import laspy, numpy as np, shapely
from shapely.geometry import mapping
from shapely.ops import transform
from worldblox.mapdata import load_map
from worldblox.survey import _intersects,_mercator,GEODETIC_RADIUS,prepare_survey
from worldblox.grid import Grid
out=Path('build/roofer-south-hall');inp=Path('/tmp/worldblox-roofer-1.0.0')
g=Grid();sur=prepare_survey(g,'.cache/worldblox');B,_,osm=load_map(g,'.cache/osm');fid='w24024509';p=next(p for i,p,t in B if i==fid); ring=p.buffer(5); sh=shapely.prepare(ring)
raw=Path('.cache/worldblox/survey/raw/CA_AlamedaCo_3_2021')
cube=json.loads((raw/'ept.json').read_text())['bounds']
w,n,e,s=ring.bounds;lon,lat=g.lonlat(np.array([w,e]),np.array([n,s]));xx,yy=_mercator(lon,lat);bbox=(xx.min()-.2,yy.min()-.2,xx.max()+.2,yy.max()+.2);files=sorted(f for f in (raw/'ept-data').glob('*.laz') if _intersects(f.stem,bbox,cube)); tr=Transformer.from_crs(4326,32610,always_xy=True)
def process(path):
 c=laspy.read(path);lon=np.degrees(c.x/GEODETIC_RADIUS);lat=np.degrees(np.arctan(np.sinh(c.y/GEODETIC_RADIUS)));x,z=g.project(lon,lat); ok=shapely.contains_xy(ring,x,z) & ~np.asarray(c.withheld,dtype=bool)
 if not ok.any():return np.empty((0,8))
 east,north=tr.transform(lon[ok],lat[ok]);cl=np.asarray(c.classification)[ok];return np.column_stack((east,north,np.asarray(c.z)[ok],cl,np.asarray(c.return_number)[ok],np.asarray(c.number_of_returns)[ok],x[ok],z[ok]))
with ThreadPoolExecutor(8) as ex: data=np.concatenate(list(ex.map(process,files)))
xyz=data[:,:3];classes=data[:,3].astype(np.uint8);x,z=data[:,6:].T; ground=sur.ground(x,z);rgb=sur.color(x,z);r=rgb[:,0].astype(float);nir=sur.nir(x,z).astype(float);v=(nir-r)/np.maximum(nir+r,1)
# Use original airborne returns, not interpolated roof heights; prefer single returns and low aerial vegetation.
pos=(classes==1)&(data[:,4]==1)&(data[:,5]==1)&shapely.contains_xy(p,x,z)&(xyz[:,2]>ground+2.5)&(v<.28)
for label,classification in [('unaltered',classes),('proxy',np.where(pos,6,classes))]:
 hdr=laspy.LasHeader(point_format=6,version='1.4');hdr.add_crs(CRS.from_epsg(32610));hdr.scales=[.001]*3;hdr.offsets=np.floor(xyz.min(axis=0));las=laspy.LasData(hdr);las.x,las.y,las.z=xyz.T;las.classification=classification;las.return_number=data[:,4].astype(np.uint8);las.number_of_returns=data[:,5].astype(np.uint8);las.write(inp/(label+'.laz'))
pu=transform(lambda x,z:tr.transform(*g.lonlat(x,z)),p)
geo={"type":"FeatureCollection","name":"footprints","crs":{"type":"name","properties":{"name":"urn:ogc:def:crs:EPSG::32610"}},"features":[{"type":"Feature","properties":{"osm_id":fid},"geometry":mapping(pu)}]};(inp/'footprint.geojson').write_text(json.dumps(geo))
run={'feature':fid,'footprint_area_m2':p.area,'cityjson_crs':'EPSG:32610 horizontal, NAVD88 metres vertical (original 2021 EPT Z)','area':'South Hall plus 5 m halo','query_summary':{'cached_ept_nodes':len(files),'accepted_raw_nonwithheld':len(xyz),'source_las_classes':dict(Counter(map(int,classes))),'inferred_class_6':int(pos.sum())},'roof_proxy':'Only existing 2021 class-1 first-and-only returns within the OSM footprint, above local ground by >2.5 m and with 2022 NAIP NDVI below 0.28, were marked as candidate class 6. Classification is inferred, not independently labeled. Other raw classes are unchanged.','source_osm_snapshots':osm['responses_sha256'],'primary_lidar':sur.provenance['primary_lidar'],'naip':sur.provenance['naip'],'cli':'roofer 1.0.0 (bb2a85a)','release_archive_sha256':'a157661dcc410584940a77fc03f39edee083f5cd2e7b4ac5814a32099f6abc18','release':'https://github.com/3DBAG/roofer/releases/tag/v1.0.0'}
(out/'run.json').write_text(json.dumps(run,indent=2)+'\n');print(run['query_summary'],flush=True)
