"""Find attached horizontal surfaces in clear space outside mapped building footprints."""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from pulse_roof_surface import fit_surface
from part_roof_heights import Grid, FLIGHTS, extract, load_map
from worldblox.terrain import TerrainFaces


def scan(base,output,*,selected_ids=None):
    output.mkdir(exist_ok=True)
    manifest=json.loads((base/'manifest.json').read_bytes())
    grid=Grid(manifest['bounds_wsen']); features,_,_=load_map(grid,Path('.cache/osm'))
    shapes={k:p for k,p,_ in features}
    all_shapes=list(shapes.values());tree=shapely.STRtree(all_shapes)
    tiles={t.key:t for t in grid.tiles()}
    names={'South Hall','California Hall','Haviland Hall','North Gate Hall','Soda Hall','Barker Hall','Genetics and Plant Biology','Bancroft Library','Haas Pavilion','Hargrove Music Library'}
    rows=[]
    for f in manifest['features']:
        selected=f.get('name') in names if selected_ids is None else f['id'] in selected_ids
        if not selected or f['id'] not in shapes:
            continue
        fid=f['id'];poly=shapes[fid];tile=tiles[f['owner']]
        region=poly.buffer(8).difference(poly)
        other=[all_shapes[j] for j in tree.query(region,predicate='intersects') if all_shapes[j] is not poly]
        region=region.difference(shapely.union_all(other)).intersection(tile.polygon)
        if region.area<5:
            continue
        ground=TerrainFaces(tile.bounds,np.load(base/'terrain'/(tile.key+'.npy')))
        clouds=[]
        for flight in FLIGHTS:
            cache=output/(fid+'-'+flight+'.npz')
            if not cache.exists():
                np.savez_compressed(cache,points=extract(grid,region,flight,classes=(0,1,2,6),point_source_ids=True))
            clouds.append(np.load(cache)['points'])
        primary,held=clouds
        valid=primary[:,2]-ground.height(primary[:,:2])>1.8
        primary=primary[valid]
        cases=[]
        if len(primary)<60:
            rows.append(dict(id=fid,name=f['name'],candidates=[]));continue
        bins=np.arange(np.floor(primary[:,2].min())-.5,primary[:,2].max()+.5,.1)
        hist=gaussian_filter1d(np.histogram(primary[:,2],bins)[0].astype(float),1.4)
        for i in find_peaks(hist,prominence=40,distance=7)[0]:
            level=bins[i]+.05
            band=primary[abs(primary[:,2]-level)<.22]
            if len(np.unique(np.floor(band[:,:2]*5),axis=0))<15:continue
            center,plane,outline=fit_surface(band)
            for g in shapely.get_parts(outline.intersection(region)):
                if g.geom_type!='Polygon' or g.area<6 or g.distance(poly)>.55:continue
                # A broad surface ending at the search boundary can be a terrace or an adjoining structure.
                pts=np.array(g.exterior.coords);dist=shapely.distance(poly,shapely.points(pts))
                if max(dist)>7.4 or max(dist)<1.1:continue
                near=band[shapely.contains_xy(g,*band[:,:2].T)]
                if len(np.unique(near[:,5]))<2:continue
                ref=held[shapely.contains_xy(g,*held[:,:2].T)]
                err=ref[:,2]-((ref[:,:2]-center)@plane[:2]+plane[2])
                key=fid+'-'+str(len(cases))
                (output/(key+'.wkb')).write_bytes(g.wkb)
                cases.append(dict(key=key,area_m2=g.area,plane=plane.tolist(),origin=center.tolist(),held=len(ref),
                                  hits=int((abs(err)<.25).sum()),below=int((err< -1).sum()),above=int((err>1).sum()),
                                  edge_attached_m=g.boundary.intersection(poly.buffer(.55)).length))
        rows.append(dict(id=fid,name=f['name'],owner=tile.key,candidates=cases))
    return rows


if __name__=='__main__':
    print(json.dumps(scan(Path('build/oxford-surveyed-ledge'),Path('build/wall-projection-transfer')),indent=2))
