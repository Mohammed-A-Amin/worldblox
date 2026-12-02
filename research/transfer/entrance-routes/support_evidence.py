"""Screen outdoor masonry stairways for bare-earth returns on both flanks."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import shapely
from returns_fit import extract
from worldblox import mapdata
from worldblox.grid import Grid
from worldblox.terrain import TerrainFaces

folder=next(Path('build').glob('*preserve-seamguard-balanced-guard-batch*'))
grid=Grid(json.loads((folder/'manifest.json').read_bytes())['bounds_wsen'])
tiles=[(t,TerrainFaces(t.bounds,np.load(folder/'terrain'/(t.key+'.npy')))) for t in grid.tiles()]

def screen(f):
    line=f.centerline
    pts=extract(grid,f.geometry.buffer(1.0).difference(f.geometry.buffer(-.10)),
                'CA_AlamedaCo_3_2021',classes=(2,))
    xy=pts[:,:2]
    at=shapely.line_locate_point(line,shapely.points(xy))
    center=shapely.get_coordinates(shapely.line_interpolate_point(line,at))
    ahead=shapely.get_coordinates(shapely.line_interpolate_point(line,np.minimum(line.length,at+.1)))
    behind=shapely.get_coordinates(shapely.line_interpolate_point(line,np.maximum(0,at-.1)))
    tangent=ahead-behind
    lateral=np.sum((xy-center)*tangent[:,::-1]*[-1,1],axis=1)
    height=np.full(len(xy),np.nan)
    for tile,surf in tiles:
        w,n,e,s=tile.bounds
        v=(xy[:,0]>=w)&(xy[:,0]<=e)&(xy[:,1]>=n)&(xy[:,1]<=s)
        if v.any():height[v]=surf.height(xy[v])
    near=(abs(height-pts[:,2])<=.35)&(at>.05)&(at<line.length-.05)
    bins=[len(np.unique(np.floor(4*at[near & (sg*lateral>0)]/line.length))) for sg in [-1,1]]
    return f.id,dict(length_m=line.length,material=f.material,side_quarters=bins,eligible=min(bins)>=3)

if __name__=='__main__':
    _,sc,_=mapdata.load_map(grid,Path('.cache/osm'))
    features=[f for f in sc.features if f.kind=='steps' and grid.polygon.covers(f.geometry)
              and f.centerline.length>=1 and f.tags.get('surface') in {'concrete','stone','paving_stones','brick','asphalt'}
              and all(f.tags.get(k,default)==default for k,default in [('bridge','no'),('tunnel','no'),('indoor','no'),('level','0'),('layer','0')])]
    with ProcessPoolExecutor(max_workers=4) as pool: result=dict(pool.map(screen,features))
    Path(__file__).with_name('stair-support-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
    print(len(result),sum(r['eligible'] for r in result.values()))
