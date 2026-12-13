"""Freeze Berkleaf layer 12 tree positions and selected measurements only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen

root=Path(__file__).resolve().parent
layer=int(sys.argv[1]) if len(sys.argv)>1 else 12
base='https://services2.arcgis.com/iq8zYa0SRsvIFFKz/ArcGIS/rest/services/'
service=base+('Berkleaf_Map_Export_WFL1/FeatureServer/12' if layer==12 else 'TreePoints_MultipatchCurrent/FeatureServer/31')
is_point=layer==12
fields='OBJECTID,Tree_ID,Location,Botanical,Common,Species_Id,F__of_Trunks,Exact_DBH,Exact_Height,Latitude,Longitude'

def get(parameters):
    url=service+'/query?'+urlencode(parameters)
    with urlopen(Request(url,headers={'User-Agent':'Worldblox CS180 tree geometry verification'}),timeout=20) as req:
        raw=req.read()
    data=json.loads(raw)
    if 'error' in data:
        raise RuntimeError(data['error'])
    return url,raw,data

url,raw,receipt=get({'f':'json','where':'1=1','returnIdsOnly':'true'})
(root/f'layer{layer}-object-ids.json').write_bytes(raw)
ids=sorted(receipt['objectIds'])
assert len(ids)==len(set(ids)) and receipt['objectIdFieldName']=='OBJECTID'

def page(i):
    wanted=ids[i:i+500]
    url,raw,data=get({'f':'json','where':f'OBJECTID BETWEEN {wanted[0]} AND {wanted[-1]}', 'outFields':fields,'outSR':4326,'returnGeometry':'true' if is_point else 'false','orderByFields':'OBJECTID'})
    assert not data.get('exceededTransferLimit')
    assert all(('geometry' in row)==is_point for row in data['features'])
    assert [f['attributes']['OBJECTID'] for f in data['features']]==wanted
    return data['features'],{'first_oid':wanted[0],'last_oid':wanted[-1],'count':len(wanted),'sha256':sha256(raw).hexdigest()}

with ThreadPoolExecutor(max_workers=5) as threads:
    pages=list(threads.map(page,range(0,len(ids),500)))
rows=[one for page,_ in pages for one in page]
measurements=root/f'layer{layer}-tree-measurements.json'
measurements.write_text(json.dumps(rows,separators=(',',':'),ensure_ascii=False)+'\n')
(root/f'layer{layer}-capture.json').write_text(json.dumps({'source':service,'ids_query':url,'layer':layer,'service_item_id':'9d53d75f368a41e782faf94705626794' if is_point else 'de564e6486d44bee80e7c56236e310e3', 'record_count':len(rows),'fields':fields.split(','),'geometry_epsg':4326 if is_point else None,'object_ids_sha256':sha256(raw).hexdigest(),'measurements_sha256':sha256(measurements.read_bytes()).hexdigest(),'pages':[page for _,page in pages]},indent=2)+'\n')
print(f'layer {layer} records',len(rows))
