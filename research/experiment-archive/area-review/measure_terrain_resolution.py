"""Compare two fixed mesh spacings at raw evaluation-only ground returns. Run from project root with PYTHONPATH=."""
import io, json, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import ndimage
import laspy
from worldblox.grid import Grid
from worldblox.survey import prepare_survey, HALO, RESOLUTION, GEODETIC_RADIUS, REFERENCE
from worldblox.terrain import TerrainFaces
from worldblox.export import write_json

root=Path('build/berkeley-walking-scale'); result=Path('build/area-review/terrain-resolution.json')
cache=Path('.cache/worldblox'); g=Grid();survey=prepare_survey(g,cache)
old=survey._reference_ground; new=survey._observed_ground
assert RESOLUTION == 1.0
dz,dx=np.gradient(new)
mask=(np.hypot(dx,dz)<0.15)&(survey._surface-new<0.35)&(survey._reference_surface-old<0.35)&ndimage.binary_erosion(np.isfinite(new)&np.isfinite(old))
source_dir=next((cache/'survey'/'derived').glob('*/'+REFERENCE))
sha=json.loads((source_dir/'source.json').read_text())['raw_sha256']
raw_folder=cache/'survey'/'raw'/REFERENCE
points=[]
nodes=0
for rel,digest in sorted(sha.items()):
    if not rel.endswith('.laz'):continue
    raw=(raw_folder/rel).read_bytes()
    assert digest==hashlib.sha256(raw).hexdigest()
    cloud=laspy.read(io.BytesIO(raw));nodes+=1
    kept=(np.asarray(cloud.classification)==2)&~np.asarray(cloud.withheld,dtype=bool)
    if not kept.any():continue
    mx,my=np.asarray(cloud.x)[kept],np.asarray(cloud.y)[kept]
    x,z=g.project(np.degrees(mx/GEODETIC_RADIUS),np.degrees(np.arctan(np.sinh(my/GEODETIC_RADIUS))))
    inside=(x>=0)&(x<g.width)&(z>=0)&(z<g.height)
    if not inside.any():continue
    x,z=x[inside],z[inside]; elev=np.asarray(cloud.z)[kept][inside]
    c=(x+HALO).astype(np.intp);r=(z+HALO).astype(np.intp);stable=mask[r,c]
    if stable.any():points.append(np.column_stack((x[stable],z[stable],elev[stable],(r*mask.shape[1]+c)[stable])))
points=np.vstack(points)
tile_no=(points[:,1]//g.tile_size).astype(int)*g.cols+(points[:,0]//g.tile_size).astype(int)
errors=defaultdict(list); costs=defaultdict(lambda:defaultdict(int)); tile_counts=[];paired_tiles=[]; cells=points[:,3].astype(np.int64); signed_by_source=new.ravel()[cells]-old.ravel()[cells]
for t in g.tiles():
    inside=tile_no==t.row*g.cols+t.col; p=points[inside]
    xy=p[:,:2];xmin,zmin,xmax,zmax=t.bounds
    nx=int(np.ceil((xmax-xmin)/2.24))+1; nz=int(np.ceil((zmax-zmin)/2.24))+1
    x,z=np.meshgrid(np.linspace(xmin,xmax,nx),np.linspace(zmin,zmax,nz))
    dense=survey.ground(x.ravel(),z.ravel()).reshape(nz,nx).astype(np.float32)
    existing=np.load(root/'terrain'/(t.key+'.npy'))
    tile_errors=[]
    for label, heights in [('released_4.48',existing),('candidate_2.24',dense)]:
        nr,nc=heights.shape; top=2*(nr-1)*(nc-1); total=2*top+4*(nr+nc-2);costs[label]['top_faces']+=top;costs[label]['all_faces_including_bottom_and_sides']+=total;costs[label]['max_closed_faces_per_tile']=max(costs[label]['max_closed_faces_per_tile'],total)
        err=TerrainFaces(t.bounds,heights).height(xy)-p[:,2]
        errors[label].append((err,p[:,3].astype(np.int64)));tile_errors.append(err)
    if len(p):paired_tiles.append([np.percentile(np.abs(v),90) for v in tile_errors])
    tile_counts.append(int(len(p)))
def summary(x):return {'median_absolute_m':float(np.median(abs(x))),'p90_absolute_m':float(np.percentile(abs(x),90)),'median_signed_mesh_minus_older_m':float(np.median(x))}
for key, sets in errors.items():
    err=np.concatenate([pair[0] for pair in sets]);c=np.concatenate([pair[1] for pair in sets]); ids,ix=np.unique(c,return_inverse=True)
    cellmean=np.bincount(ix,weights=err)/np.bincount(ix)
    costs[key]['raw_point_weighted']=summary(err);costs[key]['equal_area_1m_cell_mean_residual']=summary(cellmean)
tiles=np.asarray(paired_tiles)
write_json(result,dict(baseline_build=str(root),primary_scan=survey.provenance['primary_lidar']['dataset'],heldout_scan=REFERENCE,raw_LAZ_nodes_sha256_verified=nodes,region=g.bounds,reference_role="All available older-flight LAS class-2 points excluding withheld, inside selection and inside previously specified stable exposed low-slope 1 m cells. Both flights must have direct class-2 ground in the cell and its four face neighbors; gradient of observed primary ground <0.15; both observed surface minus observed ground <0.35 m. Same positions for both resolutions. Signed errors are mesh elevation minus original individual older LAS Z, without datum offset fitting.",mesh_generation="Actual released per-tile heights for baseline; new 2.24 m candidate samples identical 2021 ground interpolator. Same fixed diagonal and triangle interpolation. Each density uses ceil(width/spacing) and ceil(depth/spacing) cells per tile.",raw_reference_points=len(points),sampled_1m_cells=len(np.unique(cells)),tiles_with_test_points=len(tiles),all_tiles=len(tile_counts),min_max_reference_points_per_tile=[min(tile_counts),max(tile_counts)],cost_and_error=costs,raw_p90_improved_tiles=int(np.sum(tiles[:,1]<tiles[:,0])),limits="Explicitly selected stable, exposed, low-slope ground. Point weighting favors dense capture; cell summary weights area equally. Earlier surface can change and cross-flight vertical datum or systematic offset is included. Only two pre-selected spacings. No performance/render/gameplay or high-slope, concealed, curb, stair, or façade validation."))
print(result.read_text())
