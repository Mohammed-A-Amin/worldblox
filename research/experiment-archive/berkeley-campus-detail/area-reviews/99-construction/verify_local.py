"""Replay on a local copy and compare the packed manifest with v11."""
import json
from pathlib import Path
from native_mclaughlin_entry import NODE, replay_mclaughlin_entry
from surveyed_crossings import checksum

out = Path(__file__).resolve().parent
base = out.parents[1] / 'ground-photo-campus-v11-verified'
source = next(base.glob('Roblox Studio/**/*.rbxlx'))
place = next((out / 'native-copy').glob('*.rbxlx'))
manifest = json.loads((base / 'Rebuilt/geometry/manifest.json').read_text())
before = json.loads(source.with_name('conversion.json').read_text())
report = replay_mclaughlin_entry(place, manifest)
after = json.loads(place.with_name('conversion.json').read_text())
added = after['meshes'].pop()
assert added['node'] == NODE and added['walkable'] is False
after['triangles'] -= added['faces']
assert after == before and report['place_sha256'] == checksum(place)
report['verification'] = 'Local RBXLX replay, decoded triangle round-trip, native wall and terrain probes, and exact original conversion entries including collision.'
(out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
