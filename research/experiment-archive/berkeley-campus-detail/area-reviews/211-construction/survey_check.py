"""Read independent public airborne survey points around the mapped stair."""
import json
from pathlib import Path

import numpy as np
from shapely import LineString, Polygon

from shapely import box
from probe import END, FRAME, GRID, LENGTH, OUT, START
from returns_fit import extract

BOUNDARY = box(0, -1.12, LENGTH, 1.12)
EDGES = np.linspace(0, LENGTH, 29)

OSM = Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json')
items = json.loads(OSM.read_bytes())['elements']
nodes = {x['id']: (x['lon'], x['lat']) for x in items if x['type'] == 'node'}
ways = {x['id']: x for x in items if x['type'] == 'way'}

def project(way):
    return np.array(GRID.project(*np.array([nodes[n] for n in ways[way]['nodes']]).T)).T

np.testing.assert_allclose(project(1364194328), [START, END], atol=1e-6)
cut = Polygon(np.array(BOUNDARY.exterior.coords) @ FRAME + START)
data = {'nearest_mapped_building_clearance_m': {
    str(way): float(cut.distance(Polygon(project(way)))) for way in [24024508,24024509]
}}
survey_region = LineString([START,END]).buffer(2)
for source in ['CA_AlamedaCo_3_2021', 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018']:
    cloud = extract(GRID,survey_region,source,classes=(2,))
    local = (cloud[:,:2]-START) @ FRAME.T
    mask = (abs(local[:,1])<.85) & (local[:,0]>=0) & (local[:,0]<=LENGTH)
    stations = local[mask,0]
    elevations = cloud[mask,2]
    bins = []
    for a,b in zip(EDGES[::4], EDGES[4::4]):
        selection = elevations[(stations>=a)&(stations<b)]
        bins.append(dict(station_m=[float(a),float(b)], returns=len(selection),
                         median_navd88_m=float(np.median(selection)) if len(selection) else None))
    data[source] = dict(total_ground_returns_in_footprint=int(mask.sum()), bins=bins)

(OUT/'survey-readback.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data))
