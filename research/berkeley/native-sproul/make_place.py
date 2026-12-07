"""Pack cached Sproul observations and the two independent Studio generators into a new place."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import shapely
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from worldblox.grid import Grid, METERS_PER_STUD
from worldblox.mapdata import load_map
from worldblox.build import place_features

HERE = Path(__file__).resolve().parent
S = METERS_PER_STUD
STYLES = {
    "Sproul Hall": "Classical",
    "Dwinelle Hall": "Classical",
    "Wheeler Hall": "Classical",
    "Old Art Gallery": "Gallery",
    "Architects & Engineers": "Workshop",
    "César E. Chavez Student Center": "StudentCenter",
}


def compile_data(inputs, cache):
    manifest = json.loads((inputs / "after/manifest.json").read_text())
    grid = Grid(manifest["bounds_wsen"])
    features, scenery, _ = load_map(grid, cache, building_passages=True)
    elevation = np.load(inputs / "after/terrain/r00_c00.npy")
    rgb = np.array(Image.open(inputs / "east-bay-terrain.png").convert("RGB"))
    canopy = np.array(Image.open(inputs / "canopy-classes.png"))
    datum = manifest["assembled_origin_east_up_south_m"][1]

    def height(x, z):
        u = np.clip(x / grid.width * (elevation.shape[1]-1), 0, elevation.shape[1]-1)
        v = np.clip(z / grid.height * (elevation.shape[0]-1), 0, elevation.shape[0]-1)
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        ni, nj = np.minimum(i+1, elevation.shape[1]-1), np.minimum(j+1, elevation.shape[0]-1)
        y = ((1-u+i)*((1-v+j)*elevation[j,i]+(v-j)*elevation[nj,i])
             +(u-i)*((1-v+j)*elevation[j,ni]+(v-j)*elevation[nj,ni]))
        return (y-datum)/S

    def ground_point(x,z):
        return [round(x/S, 2),round(float(height(x,z)), 2),round(z/S, 2)]

    def pixel(image,x,z):
        return image[np.clip((z/grid.height*image.shape[0]).astype(int),0,image.shape[0]-1),
                     np.clip((x/grid.width*image.shape[1]).astype(int),0,image.shape[1]-1)]

    nx,nz = math.ceil(grid.width/S/4),math.ceil(grid.height/S/4)
    x,z = np.meshgrid((4*np.arange(nx)+2)*S,(4*np.arange(nz)+2)*S)
    colors = pixel(rgb,x,z)
    mat = np.full(x.shape,'G')
    mat[np.all(colors==[170,158,145],axis=2)]='P'
    mat[np.all(colors==[111,108,105],axis=2)]='A'
    for kinds,letter in [(('road','steps'),'P'),(('waterway',),'W'),(('bridge',),'P')]:
        for f in scenery.features:
            if f.kind in kinds:
                mat[shapely.intersects_xy(f.geometry,x,z)] = 'A' if f.material=='asphalt' else letter
    building_meta = {m['id']:m for m in manifest['features']}
    buildings, outlines = [], []
    for fid,polys,tags,_ in place_features(features,grid)[0,0]:
        for poly in polys:
            if poly.area < 8:
                continue
            name = tags.get('name',fid)
            poly = orient(poly.simplify(0.18,preserve_topology=True),sign=1)
            outlines.append(poly)
            rings = [poly.exterior,*poly.interiors]
            walls = []
            for ring in rings:
                for a,b in zip(ring.coords,list(ring.coords)[1:]):
                    mid = shapely.Point((a[0]+b[0])/2,(a[1]+b[1])/2)
                    walls.append([ground_point(*a),ground_point(*b),bool(mid.distance(grid.polygon.boundary)<0.03)])
            roof = [[ground_point(*p) for p in list(tri.exterior.coords)[:3]]
                    for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(poly))]
            top = (building_meta[fid]['pieces'][0]['max_roof_elevation_m']-datum)/S
            buildings.append(dict(id=fid,name=name,style=STYLES.get(name,'Workshop'),walls=walls,
                                  roof=roof,top=round(top,2)))
    obstacles=unary_union(outlines).buffer(1.5)
    props=[]
    trees=[]
    for f in scenery.features:
        if f.kind in ('tree','bench','lamp') and grid.polygon.covers(f.geometry):
            px,pz=f.geometry.x,f.geometry.y
            if f.kind=='tree':
                trees.append((px,pz))
            props.append([f.kind,ground_point(px,pz)])
    rng=np.random.default_rng(103)
    for px,pz in rng.uniform([1,1],[grid.width-1,grid.height-1],(600,2)):
        if pixel(canopy,px,pz)!=1 or obstacles.covers(shapely.Point(px,pz)):
            continue
        if mat[min(nz-1,int(pz/S/4)),min(nx-1,int(px/S/4))]!='G':
            continue
        if any((px-tx)**2+(pz-tz)**2<8**2 for tx,tz in trees):
            continue
        trees.append((px,pz))
        props.append(['tree',ground_point(px,pz)])
    return dict(material=[''.join(row) for row in mat], heights=np.round(height(x,z)*10).astype(int).tolist(),
                buildings=buildings,props=props,spawn=ground_point(62,92))


def item(parent, cls, name):
    obj=ET.SubElement(parent,'Item',{'class':cls})
    props=ET.SubElement(obj,'Properties')
    ET.SubElement(props,'string',name='Name').text=name
    return obj,props


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--inputs',type=Path,default=Path('build/east-bay-landcover'))
    parser.add_argument('--cache',type=Path,default=Path('.cache/osm'))
    args=parser.parse_args()
    data=compile_data(args.inputs,args.cache)
    root=ET.Element('roblox',version='4')
    item(root,'Workspace','Workspace')
    storage,_=item(root,'ServerStorage','ServerStorage')
    kit,_=item(storage,'Folder','Worldblox')
    _,p=item(kit,'ModuleScript','Map')
    ET.SubElement(p,'ProtectedString',name='Source').text="return game:GetService('HttpService'):JSONDecode([=["+json.dumps(data,separators=(',',':'))+"]=])"
    for name in ['Landscape','Buildings','Scene']:
        _,p=item(kit,'ModuleScript',name)
        ET.SubElement(p,'ProtectedString',name='Source').text=(HERE/(name+'.luau')).read_text()
    server,_=item(root,'ServerScriptService','ServerScriptService')
    _,p=item(server,'Script','PreviewBootstrap')
    ET.SubElement(p,'ProtectedString',name='Source').text="if not workspace:GetAttribute('WorldbloxBaked') then require(game.ServerStorage.Worldblox.Scene).build() end"
    args.output.parent.mkdir(parents=True,exist_ok=True)
    ET.ElementTree(root).write(args.output,encoding='utf-8',xml_declaration=True)
    print(len(data['buildings']), 'footprints;',len(data['props']),'landscape props;',len(data['heights']), 'terrain rows')


if __name__=='__main__':
    main()
