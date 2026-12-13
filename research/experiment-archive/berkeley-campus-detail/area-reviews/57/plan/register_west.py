from pathlib import Path
import base64
from collections import defaultdict
import json
import sys

import numpy as np
import trimesh

from audit_native_walls import read_manifest, streamed_values
from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import geometry_columns, once, read
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights

area = Path(__file__).resolve().parent
base = area.parents[2] / (sys.argv[1] if len(sys.argv)>1 else 'ground-photo-campus-v3-verified')
place = once(base)
source = read_manifest(base)
origin = np.asarray(source['assembled_origin_east_up_south_m'])
edge = read(Path('build/wall-observability/edges.json'))['features']['r6415953-e0014']
start, axis, outward = (np.asarray(edge[key]) for key in ('start', 'axis', 'outward'))

# Read controls on the 1728x1152 overview. Direction in the plan is south-right, west-down.
# Fit the two axes independently because preservation scans and the CAD sheet have
# materially different vertical scales. Fit door locations only after the fit is fixed.
# Repeated unchanged exterior walls in the supplied ground-floor plans. Native values
# from e0013/e0015/e0017 in the yard's oriented local frame.
historical = np.array([[355, 840, 1668], [559, 1278, 1520]], float)
modern = np.array([[171.5, 643, 1460], [182, 699, 871.5]], float)
mapped = np.array([[-94.456, -59.605, 0], [-52.788, 0, 17.5799]], float)

def fit(controls):
    slopes = [np.polyfit(pixels, distance, 1) for pixels, distance in zip(controls, mapped)]
    residuals = [np.polyval(row, control)-known for row,control,known in zip(slopes,controls,mapped)]
    return slopes, residuals


def station_depth(pixel, coefficients):
    x,y = np.asarray(pixel).T
    return np.column_stack((-np.polyval(coefficients[0], x), np.polyval(coefficients[1], y)))


fit_hist, hist_res = fit(historical)
fit_new, new_res = fit(modern)
old_portal = station_depth([[856,1237],[927,1237]], fit_hist)
new_doors = station_depth([[658.67,665.67],[683.33,665.67],[697,665.67],[721.67,665.67]],fit_new)
piers = station_depth([[649.5,689.2],[654.0,703.3],[688.0,694.3],[692.33,703.3],[726.0,694.33],[730.33,703.33]],fit_new)
print('historical',old_portal.round(3),'modern',new_doors.round(3),'piers',piers.round(3),flush=True)
print('registration residuals',np.asarray(hist_res).round(3),np.asarray(new_res).round(3),flush=True)

meta = read(place.with_name('conversion.json'))
ids = set(edge['members'])
entries = [m for m in meta['meshes'] if any(f'_{ident}_' in m['node'] for ident in ids)]
layers = furniture_free_geometry(meta)['r03_c07']
surface = [*layers['ground'], *layers['route']]
chunks = defaultdict(list)
for (_, key, chunk), data in streamed_values(place, {'Geometry'}, keys={item['key'] for item in entries+surface}):
    chunks[key].append((chunk,data))
blobs = {key:base64.b64decode(''.join(data for _,data in sorted(parts)),validate=True) for key, parts in chunks.items()}

s, d = np.meshgrid(np.arange(53.5,59.25,0.25),np.arange(-4.5, 5.5,.25))
flat = np.c_[s.ravel(),d.ravel()]
xy = start + flat[:,:1]*axis + flat[:,1:]*outward
levels = {category: mesh_heights(tile_surfaces(parts,blobs,origin,meta['metersPerStud']),xy)
    for category,parts in layers.items()}
apron = np.fmax(levels['ground'],levels['route']).reshape(s.shape)
print('surfaces by west depth',[(float(v),np.nanmin(row).round(3),np.nanmax(row).round(3)) for v,row in zip(d[:,0],apron)],flush=True)

stations = np.arange(53.5,59.25,0.25)
# Probe through the mapped envelope from 8 m west. Retain only evidence that survives in the shipped payload.
seq, h = np.meshgrid(stations, np.arange(96., 110.25,.25))
probes = start+seq.ravel()[:,None]*axis+8*outward
rays = np.c_[probes[:,0],h.ravel(),probes[:,1]]
headings = np.repeat([[-outward[0],0,-outward[1]]],len(rays),axis=0)
exact_hits = {}
for item in entries:
    full = (geometry_columns(item,blobs[item['key']])[0].astype(float)+item['center'])*meta['metersPerStud']+origin
    positions = full.reshape(-1,3)
    mesh = trimesh.Trimesh(positions, np.arange(len(positions)).reshape(-1,3), process=False)
    hits, ray_ids, faces = mesh.ray.intersects_location(rays,headings,multiple_hits=False)
    if len(hits):
        depths = (hits[:,[0,2]]-start)@outward
        admitted = (depths >= -5) &(depths <= 5)
        if not admitted.any():
            continue
        exact_hits[item['node']] = np.column_stack((seq.ravel()[ray_ids],h.ravel()[ray_ids],depths))[admitted]
        print(item['node'],len(exact_hits[item['node']]),np.array([np.min(exact_hits[item['node']],axis=0),np.max(exact_hits[item['node']],axis=0)]).round(3),flush=True)

def clean_points(points):
    return [[float(value) if np.isfinite(value) else None for value in row] for row in points]

result = {
    'packed_place': str(place), 'packed_sha256': checksum(place),
    'wall': edge['id'], 'wall_start_east_south_m':start.tolist(),
    'station_unit_east_south':axis.tolist(),'outward_unit_east_south':outward.tolist(),
    'historical_plan': 'https://digicoll.lib.berkeley.edu/record/265182/files/berkeley_space_plan_v2_3.pdf#page=45',
    'contemporary_plan': 'https://drive.google.com/file/d/1JNxaLS-hwQL1JM8JFOZspgaT_m_73uNv/view?usp=drive_link',
    'historical_pdf_sha256':checksum(area/'space-plan.pdf'),
    'contemporary_pdf_sha256':checksum(area/'accreditation-floor-plans.pdf'),
    'historic_registration_residual_m':np.asarray(hist_res).tolist(),
    'modern_registration_residual_m':np.asarray(new_res).tolist(),
    'historical_portal_station_depth_m':old_portal.tolist(),
    'contemporary_pair_station_depth_m':new_doors.tolist(),
    'contemporary_pier_station_depth_m':piers.tolist(),
    'ground_and_path_elevations_m':[dict(station=float(x),depth=float(y),height=h) for (x,y),(h,) in zip(flat,clean_points(apron.reshape(-1,1)))],
    'native_wall_hits_station_elevation_depth_m':{node:hits.round(6).tolist() for node,hits in exact_hits.items()},
}
output = 'registered-west.json' if len(sys.argv)==1 else f'registered-west-{base.name}.json'
(area/output).write_text(json.dumps(result,indent=2)+'\n')
