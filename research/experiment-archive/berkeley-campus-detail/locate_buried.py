from grade_native_crossings import *
from worldblox.mapdata import load_map
grid=Grid()
_,scenery,_=load_map(grid,Path('.cache/osm'),building_passages=True)
points=[]
ids=[]
region=scenery.bounds.buffer(-1)
for f in scenery.features:
    if f.kind!='road' or f.centerline is None or f.tags.get('highway') not in ('pedestrian','footway','path','steps'):
        continue
    for part in shapely.get_parts(f.centerline.intersection(region)):
        if part.geom_type!='LineString' or part.length<3:
            continue
        q=shapely.get_coordinates(shapely.line_interpolate_point(part,np.arange(1,part.length,2.)))
        points.extend(q);ids.extend([f.id]*len(q))
xy=np.asarray(points)
ids=np.asarray(ids)
folder=Path('build/berkeley-campus-detail/complete')
packed=load_place(once(folder))
for crossing in ('sather-bridge-survey','wickson-road-survey'):
    center=np.asarray(read(Path('build')/crossing/'frame.json')['center'])
    mesh=local_meshes(folder,center,45,packed=packed)
    use=(abs(xy-center)<=35).all(axis=1)
    examined=xy[use]
    diff=mesh_heights(mesh['paving'],examined)-mesh_heights(mesh['ground'],examined)
    buried=diff<-.02
    print(crossing,int(use.sum()),list(zip(ids[use][buried],examined[buried].tolist(),diff[buried].tolist(),strict=True)))
