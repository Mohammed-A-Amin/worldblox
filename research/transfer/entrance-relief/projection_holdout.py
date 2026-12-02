"""Evaluate the frozen exterior patch screen on named footprints excluded from its development set."""
from hashlib import sha256
import json
from pathlib import Path

from transfer_wall_projections import scan
from projection_patch import run as reconstruct
from package_projection_patches import run as export


def save(path,data):
    path.write_text(json.dumps(data,indent=2)+'\n')


def main():
    here=Path(__file__).parent
    base=Path('build/campus-spectral-projections')
    root=Path('build/projection-holdout-data')
    out=Path('build/campus-projection-holdout')
    tested={r['id'] for r in json.loads((here/'wall-projection-transfer.json').read_bytes())}
    fs=json.loads((base/'manifest.json').read_bytes())['features']
    eligible=[f for f in fs if f.get('name') and f['id'] not in tested and f['name'] not in ('Oxford Research Unit','Li Ka Shing Center')]
    selected=sorted(eligible,key=lambda f:sha256(('P331/'+f['id']).encode()).digest())[:24]
    save(here/'projection-holdout-selection.json',dict(buildings=[(f['id'],f['name']) for f in selected],
         rules={p:sha256((here/p).read_bytes()).hexdigest() for p in ['transfer_wall_projections.py','projection_patch.py','package_projection_patches.py']}))
    records=scan(base,root,selected_ids={f['id'] for f in selected})
    save(root/'bands.json',records)
    patches=reconstruct(root,records)
    save(root/'patches.json',patches)
    results=export(base,out,screen=True,spectral=True,root=root,rows=patches)
    save(here/'projection-holdout-grades.json',results)


if __name__=='__main__':
    main()
