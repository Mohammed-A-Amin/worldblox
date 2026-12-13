"""Locate the paved upper Chemistry Plaza and distinguish its mapped access levels."""

import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon
from scipy.spatial import cKDTree

from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
OSM = Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json')
PATHS = (128463528,430889514,430889522,895050874,895050875,1034706086,1034706087,
         1035238656,1365856717,1365856722,1365856724,1365856725,1365856727,1365856728,1365856729)
FLIGHTS = ('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')


def scene_map():
    grid=Grid()
    src=json.loads(OSM.read_bytes())['elements']
    ways={r['id']:r for r in src if r['type']=='way'}
    nodes={r['id']:grid.project(r['lon'],r['lat']) for r in src if r['type']=='node'}
    def vertices(way):
        return [nodes[node] for node in ways[way]['nodes']]
    deck=Polygon(vertices(1248812995))
    return grid,deck,{way:vertices(way) for way in PATHS}


def main():
    from flight_support import load_points

    grid,deck,paths=scene_map()
    bounds=deck.buffer(22).envelope
    report={}
    for dataset in FLIGHTS:
        file=HERE/f'{dataset}-chemistry-plaza.npz'
        if not file.exists():
            cloud,tile_count=load_points(grid,bounds,dataset)
            np.savez_compressed(file,poly=cloud,tiles=tile_count)
        with np.load(file) as blob:
            cloud=blob['poly']
        xy,z=cloud[:,:2],cloud[:,2]
        with np.errstate(invalid='ignore'):
            tree=cKDTree(xy)
        values={}
        for way,coords in paths.items():
            line=LineString(coords)
            distances=np.linspace(0,line.length,int(line.length)+2)
            sites=[line.interpolate(d).coords[0] for d in distances]
            peaks=[]
            for d,site in zip(distances,sites,strict=True):
                heights=z[tree.query_ball_point(site,.42 if dataset==FLIGHTS[0] else .70)]
                under=heights[(heights>96)&(heights<115)]
                if len(under):
                    sorted_ = np.sort(under)
                    groups=np.split(sorted_,1+np.flatnonzero(np.diff(sorted_)>.10))
                    modes=[[len(g),round(float(np.median(g)),3)] for g in groups if len(g)>=2]
                else:
                    modes=[]
                peaks.append([round(float(d),2),[round(float(v),3) for v in site],modes])
            values[way]=peaks
        report[dataset]=values
    (HERE/'chemistry-plaza-path-controls.json').write_text(json.dumps(report,indent=2)+'\n')
    for way in (430889514,128463528,1365856724,1035238656,1365856729,1365856717):
        print('\n',way)
        for survey in FLIGHTS:
            arms=report[survey][way]; stride=max(1,len(arms)//20)
            print(survey,[(s,m) for s,_,m in arms[::stride]])


if __name__=='__main__':
    main()
