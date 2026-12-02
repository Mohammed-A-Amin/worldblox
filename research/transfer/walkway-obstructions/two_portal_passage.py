"""Fit a walking elevation shared by two exposed approaches and an observed covered segment."""
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import LineString,Point
import trimesh

from covered_route_portals import FLIGHTS,route
from host_evidence import inspect
sys.path.append(str(Path(__file__).resolve().parents[1]/'entrance-relief'))
from restore_surveyed_gallery import package_shell


def fit(report):
    stations=np.array(report['station_m'])
    inside=np.array(report['inside'])
    if not inside.any():return None
    zones=np.select([stations<stations[inside].min(),stations>stations[inside].max()],[-1,1],default=0)
    if any(np.count_nonzero(zones==zone)<4 for zone in (-1,0,1)):return None
    train=next(iter(report['flights'].values()))
    # One vote per station per elevation band; dense canopy/roof returns get no extra votes.
    pairs=[(i,band['z_m']) for i,bands in enumerate(train) for band in bands]
    if not pairs:return None
    indexes,z=np.array(pairs).T;indexes=indexes.astype(int)
    best=None
    for h in z:
        mask=abs(z-h)<.18
        ids=np.unique(indexes[mask])
        counts=[int(sum(zones[ids]==zone)) for zone in (-1,0,1)]
        score=(min(counts),len(ids))
        if min(counts)>=3 and (best is None or score>best[0]):
            best=(score,float(np.median(z[mask])),counts)
    if best is None:return None
    return dict(floor_m=best[1],station_support=best[2],station_totals=[int(sum(zones==k)) for k in (-1,0,1)])


def cut_below_roof(shell,solids):
    # A copy shifted down preserves at least this much of the original top
    # surface at every plan position, including sloped roofs and setbacks.
    import manifold3d
    def manifold(mesh):
        return manifold3d.Manifold(manifold3d.Mesh64(mesh.vertices.astype('f8'),mesh.faces.astype('u8')))
    original=manifold(shell)
    mask=original.translate((0,-.16,0))
    cutter=manifold3d.Manifold.batch_boolean([manifold(s) for s in solids],manifold3d.OpType.Add)
    result=(original-(cutter ^ mask)).simplify(.00015)
    if result.status()!=manifold3d.Error.NoError:raise ValueError('Invalid roof-preserving cut')
    data=result.to_mesh64()
    return trimesh.Trimesh(data.vert_properties[:,:3],data.tri_verts,process=False)


def build(base,out,record,protect=False):
    report=json.loads(record.read_bytes())
    profile=fit(report)
    if profile is None:raise ValueError('No consistent walking level at both portals and under cover')
    way,fid=report['way'],report['building']
    grid,feature,host=route(way,fid)
    evidence=inspect(grid,host,profile['floor_m'],FLIGHTS[0])
    if evidence['known_fraction']>.6 and evidence['upper_fraction']<.05:
        raise ValueError('Survey did not resolve an elevated host')
    profile.update(survey_host=evidence, flight=FLIGHTS[0])
    width=feature.geometry.area/feature.centerline.length
    profile.update(way=way,width_m=width,assumed_headroom_m=2.65)
    level=profile['floor_m']
    line=LineString(report['connected_centerline']) if 'connected_centerline' in report else feature.centerline
    shape=feature.geometry if 'connected_centerline' not in report else feature.geometry.union(line.buffer(width/2,cap_style='flat',join_style='mitre'))
    solid=trimesh.creation.extrude_polygon(shape,profile['assumed_headroom_m'])
    x,s,h=solid.vertices.T.copy();solid.vertices=np.column_stack((x,level+h,s));solid.invert()
    result=package_shell(base,out,fid,'two_portal_passage',profile,
                         lambda shell:cut_below_roof(shell,[solid]) if protect else trimesh.boolean.difference([shell,solid],engine='manifold'))
    interior=line.intersection(host)
    ends=[line.project(Point(p)) for p in (interior.coords[0],interior.coords[-1])]
    origin=np.array(json.loads((base/'manifest.json').read_bytes())['assembled_origin_east_up_south_m'])
    def point(d,h):
        p=line.interpolate(d);return (np.array([p.x,level+h,p.y])-origin).tolist()
    cameras=[dict(eye=point(station-4*direction,1.6),target=point(station+2*direction,1.45)) for station,direction in zip(ends,(1,-1))]
    cameras.append(dict(eye=point((ends[0]+ends[1])/2,1.6),target=point((ends[0]+ends[1])/2+4,1.55)))
    (out/'cameras.json').write_text(json.dumps(cameras))
    return dict(**result,profile=profile)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('base','out','record'):p.add_argument(key,type=Path)
    p.add_argument('--protect',action='store_true')
    print(json.dumps(build(**vars(p.parse_args())),indent=2))
