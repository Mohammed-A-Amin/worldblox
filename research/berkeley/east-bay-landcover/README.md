# Sproul Plaza land-cover pilot

The baseline uses the default global build. The candidate uses the same map
snapshot, elevations, meshes and camera. It colors the existing terrain texture
using the East Bay paved road and other paved surface polygons. WorldCover
built-up cells outside mapped paving use a neutral ground swatch. The swatch is
an estimate and does not classify soil or grass. Building polygons are excluded
from the pavement mask.

The two exports contain the same 19 meshes and 22,462 triangles. Readback
confirmed identical geometry and transforms in the tile and assembly. Both
passed the WorldBlox topology check. Paved polygons cover 7,940.03 m² of the
17,725.31 m² block. The comparison records polygon coverage and texture
changes. It does not measure accuracy against an independent pavement survey.
The 1 m canopy layer is included as a diagnostic raster. It adds no tree geometry.

Source data is credited to East Bay Regional Park District, CAL FIRE, the
University of Vermont Spatial Analysis Laboratory and Tukman Geospatial for
[impervious surfaces](https://www.arcgis.com/home/item.html?id=f81d054c0f8e451c8bf66844b87c8f28),
and East Bay Regional Parks, CAL FIRE, USGS, Tukman Geospatial and NV5 for
[canopy cover](https://www.arcgis.com/home/item.html?id=61210c5ef62441219712b581ade63dc2).

From the checkout root, install the project and Fiona in the Python 3.12
environment. Then download the two public archives and run the experiment.
Use a fresh path for each comparison.

```sh
mkdir -p .cache/east-bay-landcover
curl -fL https://www.arcgis.com/sharing/rest/content/items/f81d054c0f8e451c8bf66844b87c8f28/data \
  -o .cache/east-bay-landcover/impervious.zip
curl -fL https://www.arcgis.com/sharing/rest/content/items/61210c5ef62441219712b581ade63dc2/data \
  -o .cache/east-bay-landcover/canopy.zip
unzip .cache/east-bay-landcover/canopy.zip ALCC_UNIFIED_CANCOV_1M.tif \
  -d .cache/east-bay-landcover
python research/berkeley/east-bay-landcover/compare.py --output build/east-bay-landcover
blender -b -P research/berkeley/east-bay-landcover/render.py -- build/east-bay-landcover
```

The output contains both GLBs, both exported terrain textures, the canopy
classes, the comparison receipt, and the matched Blender renders.
