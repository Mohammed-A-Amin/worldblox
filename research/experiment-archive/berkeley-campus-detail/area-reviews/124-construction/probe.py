from merge_checked_native import *
from benchmark_native import virtual_blobs,geometry_columns
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image,ExifTags
P=Path('build/berkeley-campus-detail')
B=P/'ground-photo-campus-v14-verified'
O=np.asarray(read(B/'Rebuilt/geometry/manifest.json')['assembled_origin_east_up_south_m'])
E=read(Path('build/wall-observability/edges.json'))['features']['w24024679-e0002']
S=np.asarray(E['start']); A=np.asarray(E['axis']); N=np.asarray(E['outward'])

def coords(x):
    return np.stack(((x[...,[0,2]]-S)@A,x[...,1],(x[...,[0,2]]-S)@N),axis=-1)

def blob(mapping,key):
    tag=ET.fromstring(b'<Geometry>'+group_bytes(mapping,'Geometry',key)+b'</Geometry>')
    return virtual_blobs(tag)[key]

def tri(mapping,row):
    return coords((geometry_columns(row,blob(mapping,row['key']))[0]+row['center'])*.28+O)

if __name__=='__main__':
    print(Image.open(P/'area-reviews/124-construction/odac-entrance.jpg').getexif().get_ifd(34853))
    with open_mapping(once(B)) as m:
        manifest=field(m,'manifest')[2]
        row=next(r for r in manifest['meshes'] if r['key']=='mesh_03535')
        l=index_layout(layout(m))
        x=l['facade-w24024679-0-2-2-0'][1]['xyz']
        print('door',coords(np.asarray(x)+O))
        for k,(_,r) in l.items():
            if r.get('wall')=='w24024679-0-2':
                c=coords(np.asarray(r['xyz'])+O)
                if c[1]<79: print(k,r['kit'],c,r['widthScale'])
        t=tri(m,row)
        near=t[(np.abs(t[:,:,2]).max(1)<.45)&(t[:,:,1].min(1)<78)&(t[:,:,0].min(1)<10)&(t[:,:,0].max(1)>0)]
        print('wall triangles'); print(np.round(near,3))
        print('floor candidates',[(r['node'],r['key'],r['center']) for r in manifest['meshes'] if '1363968752' in r['node'] or ('r03_c02' in r['node'] and ('concrete' in r['node'] or 'terrain' in r['node'].lower()))][:50])
