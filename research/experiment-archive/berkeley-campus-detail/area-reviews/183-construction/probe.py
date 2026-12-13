from pathlib import Path
import json
import numpy as np
import shapely
from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import load_place, once, read
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count
from returns_fit import extract

OUT=Path(__file__).resolve().parent
BASE=OUT.parents[1]/'ground-photo-campus-v19-verified'
TILE='r00_c05'
WAYS=('w263562055','w1377317325')
FLIGHTS=('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')

def main():
    m=read(BASE/'Rebuilt/geometry/manifest.json')
    grid=Grid(m['bounds_wsen'])
    origin=np.asarray(m['assembled_origin_east_up_south_m'])
    _,scenery,snapshot=load_map(grid,Path('.cache/osm'),building_passages=True)
    assert snapshot['responses_sha256']==read(BASE/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
    payload,_,blobs,_,_=load_place(once(BASE))
    tiles=list(grid.tiles())
    owner=next(i for i,t in enumerate(tiles) if t.key==TILE)
    layer=furniture_free_geometry(payload,blobs,origin,shapely.STRtree([t.polygon for t in tiles]))[owner]
    scale=payload['metersPerStud']
    def body(rows):
        return tile_surfaces(rows,blobs,origin,scale)
    result={}
    for way in WAYS:
        f=next(f for f in scenery.features if f.id==way and f.kind=='steps')
        line=f.centerline
        width=f.geometry.area/line.length
        print(way,f.tags,line.wkt,width,_stair_count(f),tiles[owner].polygon.covers(f.geometry),flush=True)
        own=[r for r in layer['route'] if way in r['node']]
        other=[r for r in layer['route'] if way not in r['node']]
        overlap=[r for r in other if r['node'].startswith(TILE)]
        print('own',[(r['key'],r['node'],r['faces']) for r in own],flush=True)
        ground, stairs, adjacent = [body(r) for r in (layer['ground'],own,other)]
        def heights(xy):
            return [mesh_heights(b,xy) if b is not None else np.full(len(xy),np.nan) for b in (ground,stairs,adjacent)]
        stations=np.arange(1,line.length,2)
        xy=shapely.get_coordinates(shapely.line_interpolate_point(line,stations))
        g,s,a=heights(xy)
        controls=[]
        for row in overlap:
            hits=mesh_heights(body([row]),xy)
            if np.isfinite(hits).any():
                controls.append({'node':row['node'],'key':row['key'],'heights':hits.tolist()})
        print('station, east, south, ground, own, other',np.round(np.c_[stations,xy,g,s,a],3),controls,flush=True)
        stats={'tags':f.tags,'centerline_wkt':line.wkt,'width_m':width,'source_count':_stair_count(f),
               'inside_owner':tiles[owner].polygon.covers(f.geometry),'mesh_rows':own,'centerline':np.c_[stations,xy,g,s,a].tolist(),'overlaps':controls,
               'surveys':{}}
        for flight in FLIGHTS:
            pts=extract(grid,line.buffer(.35*width,cap_style='flat'),flight,classes=(2,))
            np.save(OUT/f'{way}-{flight}.npy',pts)
            g,s,a=heights(pts[:,:2])
            st=shapely.line_locate_point(line,shapely.points(pts[:,:2]))
            visible=np.fmax(g,np.fmax(s,a))
            route=np.fmax(s,a)
            stat={'count':len(pts),'tread_hits':int(np.isfinite(s).sum()),'overlap_hits':int(np.isfinite(a).sum())}
            for name,y in [('ground',g),('tread',s),('route',route),('visible',visible)]:
                stat[name]={'mae':np.nanmean(abs(y-pts[:,2])).item(),'bias':np.nanmedian(y-pts[:,2]).item()}
            print(flight,stat,flush=True)
            for station in stations:
                sel=abs(st-station)<1
                if sel.any():
                    print(station,sel.sum(),np.round([np.nanmedian(c[sel]) if np.isfinite(c[sel]).any() else np.nan for c in (pts[:,2],g,s,a,visible)],3),flush=True)
            stats['surveys'][flight]=stat
        result[way]=stats
    (OUT/'observations.json').write_text(json.dumps(result,indent=2,default=list).replace('NaN', 'null')+'\n')

if __name__=='__main__':
    main()
