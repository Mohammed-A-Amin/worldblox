"""Verify frozen CMP counts with unrounded XML positions and maximum bipartite matching."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from xml.etree import ElementTree
import argparse
import json

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive', type=Path, help='Original CMP façade ZIP with images and XML labels')
archive=parser.parse_args().archive
src=Path(__file__).resolve().parents[1] / 'transfer/facade-selection'
published=json.loads((src/'cmp-evaluation.json').read_text())
assert sha256(archive.read_bytes()).hexdigest()==published['zip_sha256']
receipts={(r['source'],r['min_score']):r for r in published['receipts']}
saved=json.loads((src/'cmp-boxes.json').read_text())
counts={t:[0,0,0] for t in (.24,.4)}

def area(rect):
    x,y,X,Y=rect
    return max(0,X-x)*max(0,Y-y)

def iou(a,b):
    overlap=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return overlap/(area(a)+area(b)-overlap) if overlap else 0

def maximum_matches(proposals,targets):
    edges=[[j for j,t in enumerate(targets) if iou(p,t)>=.5] for p in proposals]
    assigned={}
    def accept(i,seen):
        for j in edges[i]:
            if j in seen: continue
            seen.add(j)
            if j not in assigned or accept(assigned[j],seen):
                assigned[j]=i
                return True
        return False
    return sum(accept(i,set()) for i in range(len(proposals)))

with ZipFile(archive) as z:
    names=sorted(n for n in z.namelist() if n.endswith('.jpg') and n[:-4]+'.xml' in z.namelist())[::37][:11]
    assert names==list(saved)
    for name in names:
        item=saved[name]; width,height=item['size']
        assert sha256(z.read(name)).hexdigest()==item['sha256']
        xml=ElementTree.fromstring(b'<annotations>'+z.read(name[:-4]+'.xml')+b'</annotations>')
        targets=[]
        for obj in xml.findall('object'):
            if obj.findtext('labelname','').strip()!='window':continue
            xs=[float(x.text)*width for x in obj.findall('./points/y')]
            ys=[float(x.text)*height for x in obj.findall('./points/x')]
            targets.append([min(xs),min(ys),max(xs),max(ys)])
        for t,tally in counts.items():
            props=[w['box'] for w in item['windows'] if w['score']>=t]
            m=maximum_matches(props,targets)
            row=receipts[(name,t)]
            vals=[m,len(props),len(targets)]
            assert vals==[row[k] for k in ('matched','predictions','reference_windows')],(name,t,vals)
            for i,val in enumerate(vals): tally[i]+=val
print('Independently matched all 22 source+cutoff records at IoU >=0.50',counts,'archive',published['zip_sha256'])
