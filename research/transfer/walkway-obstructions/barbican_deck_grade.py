"""Inspect the two exported London scenes and reserve spatial blocks of the DSM for validation."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import shapely
import trimesh

from worldblox.buildings import build_building, DEFAULT_POLICY
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.global_survey import prepare_global_survey
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.raster_pair import RasterPairSurvey
from worldblox.walking_decks import fit_deck,deck_paths


def run(before, after, ground, surface):
    manifest=json.loads((after/'manifest.json').read_bytes())
    grid=Grid(manifest['bounds_wsen'])
    survey=RasterPairSurvey(grid,prepare_global_survey(grid,Path('.cache/worldblox')),ground,surface)
    buildings,scene,_=load_map(grid,Path('.cache/osm'))
    paths=deck_paths(buildings,scene)
    records={};cameras=[]
    origin=np.array(manifest['assembled_origin_east_up_south_m'])
    scenes=[trimesh.load_scene(p/'campus.glb',process=False) for p in (before,after)]
    for f in manifest['features']:
        fit=f['pieces'][0].get('walking_deck',{})
        if fit.get('status')!='fitted':continue
        fid=f['id'];_,poly,tags=next(b for b in buildings if b[0]==fid)
        xy,h=survey.surface_observations(poly.bounds)
        x,z=xy.T
        block=((np.floor(x/8)+2*np.floor(z/8))%5)==0
        train=SimpleNamespace(surface_observations=lambda bounds:(xy[~block],h[~block]))
        class TrainingSurvey:
            def __getattr__(self,name):
                return getattr(survey,name)
            def surface(self,x,z):
                h=survey.surface(x,z)
                return np.where((np.floor(x/8)+2*np.floor(z/8))%5==0,np.nan,h)
        baseline,_=build_building(poly,tags,TrainingSurvey(),DEFAULT_POLICY)
        baseline=baseline[0][1]
        candidate,split=fit_deck(baseline,poly,paths[fid],train)
        held=block & shapely.contains_xy(poly.buffer(-.2),x,z) & np.isfinite(h)
        route=shapely.union_all([l for _,l,_ in paths[fid]])
        corridor=held & shapely.contains_xy(route.buffer(1.1),x,z)
        row=dict(split=split,osm_building=tags,paths={})
        for k,mask in [('all',held),('path',corridor)]:
            obs=h[mask];m=[]
            for shell in (baseline,candidate):
                err=abs(mesh_heights(shell,xy[mask])-obs)
                m.append(dict(n=len(err),within_25cm=int(sum(err<.25)),mae=float(np.nanmean(err))))
            row[k]=m
        for w,line,_ in paths[fid]:
            fpath=next(p for p in scene.features if p.id==w)
            segments=[s for s in shapely.get_parts(line) if s.geom_type=='LineString']
            line=max(segments,key=lambda l:l.length)
            station=np.arange(.3,line.length,.35);xy2=shapely.get_coordinates(shapely.line_interpolate_point(line,station))
            paver_counts=[]
            ref=(xy2-fit['center'])@fit['plane'][:2]+fit['plane'][2]
            for sc in scenes:
                names=[n for n in sc.graph.nodes_geometry if n.rsplit('_',2)[-2]==fpath.material]
                pavement=_world_mesh(sc,names,origin)
                eyes=np.c_[xy2[:,0],ref+.45,xy2[:,1]]
                hits,ids,_=pavement.ray.intersects_location(eyes,np.tile([0,-1.,0],(len(xy2),1)),multiple_hits=False)
                paver_counts.append(int(sum(abs(hits[:,1]-ref[ids])<.05)))
            row['paths'][w]=dict(material=fpath.material,stations=len(station),on_deck=paver_counts)
            for a,b in [(.18,.42),(.72,.45)]:
                def at(t,height):
                    point=line.interpolate(t,normalized=True)
                    xy=np.asarray(point.coords[0]);level=(xy-fit['center'])@fit['plane'][:2]+fit['plane'][2]
                    return (np.array([xy[0],level+height,xy[1]])-origin).tolist()
                cameras.append(dict(eye=at(a,1.6),target=at(b,1.3)))
        records[fid]=row
    (after/'cameras.json').write_text(json.dumps(cameras))
    return records


if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
