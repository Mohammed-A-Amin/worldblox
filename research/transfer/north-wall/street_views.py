"""Rank street views for one wall target using distance, direction and incidence."""
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from worldblox.grid import Grid

sys.path.append(str(Path(__file__).resolve().parents[2]/'berkeley/kartaview-facades'))
from fetch import retrieve,CACHE


def run():
    catalog=json.load(gzip.open('research/berkeley/kartaview-camera-metadata.json.gz'))
    grid=Grid(catalog['bounds_wsen'])
    # Use the campus frame rather than the source query's bounding box.
    grid=Grid(json.load(open('build/berkeley-rooftop-pool-regeneration/manifest.json'))['bounds_wsen'])
    wall=json.load(open('build/north-gate-wall/profile.json'))
    a,b,n=map(np.array,[wall[k] for k in ('a','b','normal')])
    target=a+1.67*(b-a)/np.linalg.norm(b-a)
    rows=[]
    for values in catalog['rows']:
        row=dict(zip(catalog['columns'],values))
        if row['heading'] is None:continue
        camera=np.array(grid.project(float(row['lng']),float(row['lat'])))
        v=target-camera
        distance=float(np.linalg.norm(v))
        incidence=-v@n/distance
        angle=(np.degrees(np.arctan2(v[0],-v[1]))-float(row['heading'])+180)%360-180
        if distance<65 and incidence>.15 and abs(angle)<53:
            rows.append(dict(row,distance=distance,incidence=incidence,angle=float(angle),rank=distance/(incidence*max(.2,np.cos(np.radians(angle))))))
    groups={}
    for row in sorted(rows,key=lambda x:x['rank']):
        group=groups.setdefault(row['sequenceId'],[])
        if len(group)<3:group.append(row)
    selected=[r for group in groups.values() for r in group]
    root=Path('build/north-gate-street');root.mkdir(exist_ok=True)
    path=root/'retrieval.json'
    prev={r['id']:r for r in json.loads(path.read_text())} if path.exists() else {}
    def get(r):
        old=prev.get(r['id'],{})
        return old if old.get('sha1') and (CACHE/(old['sha1']+'.jpg')).exists() else retrieve(r)
    with ThreadPoolExecutor(max_workers=8) as pool:
        receipts=list(pool.map(get,selected))
    path.write_text(json.dumps(receipts,indent=2))
    images=[]
    for row,receipt in zip(selected,receipts):
        if not receipt.get('sha1'):continue
        im=Image.open(CACHE/(receipt['sha1']+'.jpg')).convert('RGB')
        im.thumbnail((360,220))
        box=Image.new('RGB',(360,240),'white');box.paste(im)
        ImageDraw.Draw(box).text((3,216),f"{row['id']}   {row['distance']:.0f} m   {row['angle']:.0f} deg",fill='black')
        images.append(box)
    if images:
        sheet=Image.new('RGB',(720,240*((len(images)+1)//2)),'white')
        for i,im in enumerate(images):sheet.paste(im,((i%2)*360,(i//2)*240))
        sheet.save(root/'contact.jpg')
    Path(__file__).with_name('street-selection.json').write_text(json.dumps(selected,indent=2))
    print(len(rows),len(groups),len(selected),len(images),flush=True)


if __name__=='__main__':run()
