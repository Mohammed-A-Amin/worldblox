"""Sample a catalog-selected, full-coverage 1 m bare-earth tile on the local metric grid."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt, map_coordinates


def sample_tile(url,lon,lat):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="30",GDAL_HTTP_MAX_RETRY="2"):
        with rasterio.open(url) as src:
            xx,yy = Transformer.from_crs(4326,src.crs,always_xy=True).transform(lon,lat)
            col,row = ~src.transform * (xx,yy)
            col,row=col-.5,row-.5
            left,top=max(0,int(np.floor(col.min()))),max(0,int(np.floor(row.min())))
            right,bottom=min(src.width,int(np.ceil(col.max()))+1),min(src.height,int(np.ceil(row.max()))+1)
            if right<=left or bottom<=top:
                return np.full(lon.shape,np.nan,dtype=np.float32)
            data=src.read(1,window=Window(left,top,right-left,bottom-top),masked=True).filled(np.nan)
            return map_coordinates(data,[row-top,col-left],order=1,prefilter=False,mode="constant",cval=np.nan)


def snapshot(grid,provider="usgs"):
    margin = 96
    x,z = np.meshgrid(np.arange(-margin,np.ceil(grid.width)+margin+1),np.arange(-margin,np.ceil(grid.height)+margin+1))
    bounds = list(grid.bounds)
    key = sha256(json.dumps(bounds).encode()).hexdigest()[:16]
    cache = Path(".cache/tnm-dem")/(key if provider=="usgs" else provider+"-"+key)
    cache.mkdir(parents=True,exist_ok=True)
    info_file, data_file = cache/"source.json",cache/"ground.npy"
    if info_file.exists():
        info = json.loads(info_file.read_bytes())
        if info["sha256"] != sha256(data_file.read_bytes()).hexdigest():
            raise ValueError("DEM snapshot changed")
        return np.load(data_file),info
    lon,lat = grid.lonlat(x,z)
    if provider.startswith("england"):
        layer = "fz-dsm" if provider=="england-surface" else "dtm"
        url = f"https://data.source.coop/rebalance-earth/ea-dem/ea-lidar-{layer}-1m-items.json"
        catalog_file = cache.parent/f"england-{layer}.json"
        if not catalog_file.exists():
            with urlopen(url,timeout=60) as response:
                catalog_file.write_bytes(response.read())
        values = np.full(x.shape,np.nan,dtype=np.float32)
        sources = []
        west,south,east,north = lon.min(),lat.min(),lon.max(),lat.max()
        for item in json.loads(catalog_file.read_bytes())["features"]:
            w,s,e,n=item["bbox"]
            if e<west or w>east or n<south or s>north:
                continue
            href=next(asset["href"] for asset in item["assets"].values() if "data" in asset.get("roles",[]))
            sample=sample_tile(href,lon,lat)
            keep=~np.isfinite(values)&np.isfinite(sample)
            if keep.any():
                values[keep]=sample[keep]
                sources.append(dict(id=item["id"],url=href,posts=int(keep.sum())))
        missing = ~np.isfinite(values)
        if missing.any() and provider=="england":
            distance,neighbors = distance_transform_edt(missing,return_indices=True)
            if distance.max()>2:
                raise ValueError(f"Unresolved DTM gap extends {distance.max():.1f} m from observations")
            values[missing] = values[tuple(neighbors[:,missing])]
        if missing.all():
            raise ValueError("No observed raster samples")
        np.save(data_file,values)
        info=dict(bounds=bounds,margin_m=margin,spacing_m=1,vertical_datum="Ordnance Datum Newlyn",
                  sources=sources,missing_posts=int(missing.sum()),nearest_filled=provider=="england" and bool(missing.any()),catalog=url,catalog_sha256=sha256(catalog_file.read_bytes()).hexdigest(),
                  credits="Environment Agency lidar, Open Government Licence. Rebalance Earth COG conversion.",
                  sha256=sha256(data_file.read_bytes()).hexdigest())
        info_file.write_text(json.dumps(info,indent=2)+"\n")
        return values,info
    query = urlencode(dict(datasets="Digital Elevation Model (DEM) 1 meter",bbox=",".join(map(str,bounds)),max=100))
    url = "https://tnmaccess.nationalmap.gov/api/v1/products?"+query
    with urlopen(url,timeout=40) as response:
        catalog = json.load(response)
    items = sorted(catalog["items"],key=lambda i:i["publicationDate"],reverse=True)
    for item in items:
        b = item["boundingBox"]
        if not (b["minX"]<=lon.min() and b["maxX"]>=lon.max() and b["minY"]<=lat.min() and b["maxY"]>=lat.max()):
            continue
        values = sample_tile(item["downloadURL"],lon,lat)
        if not np.isfinite(values).all():
            continue
        np.save(data_file,values)
        info=dict(bounds=bounds,margin_m=margin,spacing_m=1,vertical_datum="NAVD88",title=item["title"],
                  source_id=item["sourceId"],url=item["downloadURL"],catalog=url,published=item["publicationDate"],
                  sha256=sha256(data_file.read_bytes()).hexdigest())
        info_file.write_text(json.dumps(info,indent=2)+"\n")
        return values,info
    raise ValueError("No single complete 1 m DEM tile covers this selection and halo")


class DEMSurvey:
    def __init__(self,base,grid,provider="usgs"):
        self.base=base
        self.heights,self.info=snapshot(grid,provider)
        self.provenance=dict(ground=self.info,vertical_datum=self.info["vertical_datum"],bounds=grid.bounds,
                             landcover_source=base.provenance, surface_role="bare-earth ground, unobserved roof heights")
    def __getattr__(self,name):
        return getattr(self.base,name)
    def ground(self,x,z):
        x,z=np.broadcast_arrays(x,z)
        margin=self.info["margin_m"]
        return map_coordinates(self.heights,[z.ravel()+margin,x.ravel()+margin],order=1,mode="constant",cval=np.nan,prefilter=False).reshape(x.shape)
