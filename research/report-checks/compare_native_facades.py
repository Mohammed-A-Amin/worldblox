"""Read native Washington Square exports and compare them to the original archived scene."""
import argparse
import tempfile
from pathlib import Path
from hashlib import sha256
import json
import collections
import xml.etree.ElementTree as ET
import subprocess

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('fixed',type=Path,help='Fixed-rule export directory containing Generation evidence.json and Roblox Studio/')
parser.add_argument('jev',type=Path,help='Matching Jev export directory')
parser.add_argument('archive',type=Path,help='Original place.rbxlx.zst reference')
parser.add_argument('output',type=Path,help='Destination JSON file')
args=parser.parse_args()
evaluation=Path(__file__).resolve().parents[1]/'transfer/san-francisco/jev-evaluation'
def h(f):return sha256(f.read_bytes()).hexdigest()
def inventory(f):
 tree=ET.parse(f)
 folder=next(x for x in tree.iter('Item') if x.findtext('Properties/string[@name="Name"]')=='FacadeBatches')
 return [r for i in folder.findall('Item') for r in json.loads(i.findtext('Properties/string[@name="Value"]'))]
def load(root):
 f=next((root/'Roblox Studio').glob('*.rbxlx')); receipt=root/'Generation evidence.json'
 d=json.loads(receipt.read_text()); rows=inventory(f)
 return dict(place_sha256=h(f),receipt_sha256=h(receipt),facade_placements=len(rows),recessed_openings=d['recessed_facades']['openings'],walls=d['recessed_facades']['walls']),{r['id']:r for r in d['city_buildings']},rows
a,ar,am=load(args.fixed);b,br,bm=load(args.jev)
if ar.keys()!=br.keys():
 raise ValueError('The fixed and Jev runs must contain the same mapped features')
def counts(rows,fid):return dict(sorted(collections.Counter(x['kit'] for x in rows if x['feature']==fid).items()))
changed=[]
for fid, record in br.items():
 if ar[fid]['family']!=record['family']:
  changed.append(dict(osm_id=fid,before_family=ar[fid]['family'],after_family=record['family'],before_modules=counts(am,fid),after_modules=counts(bm,fid),jev=record['jev']))
archive=args.archive
with tempfile.TemporaryDirectory() as folder:
 archived_path=Path(folder)/'original.rbxlx'
 with archived_path.open('wb') as out:
  subprocess.run(['zstd','-qc','-d',str(archive)],check=True,stdout=out)
 archive_mod=inventory(archived_path)
 original_hash=h(archived_path)
report=dict(study='Washington Square native-place replay',unit='1,146 compiled building and building-part IDs in district x16_z6',readback='Decoded the FacadeBatches from both produced RBXLX files. Counted placed mesh-kit instances for each building ID.',
 baseline_note='Fixed-rule fallback run with no matched cached responses, verified against the original archived district placements.',
 original_archive=dict(place_sha256=original_hash,compressed_sha256=h(archive),matches_all_baseline_placement_records=(am==archive_mod)),
 inputs=dict(washington_square_blinded_sha256=h(evaluation/'pilot/blinded-inputs.jsonl'),placement_question_sha256=h(evaluation/'questions/placement.json'),
             washington_square_returned_sha256=h(evaluation/'pilot/placement-responses.jsonl'), source_project_commit='6f393658281652b117472088debaf26826b2f77b'),
 before=a,after=b,compiled_features=len(ar),cached_responses=sum(x.get('jev',{}).get('status')=='cached' for x in br.values()),
 applied_responses=sum(x.get('jev',{}).get('applied',False) for x in br.values()),family_changes=len(changed),buildings_with_changed_module_counts=sum(x['before_modules']!=x['after_modules'] for x in changed),
 changed_buildings=changed)
args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('changed_buildings','inputs')},indent=2))
