import json
from pathlib import Path

from merge_checked_native import additions, field, index_layout, layout, open_mapping, scoped_ids
from surveyed_crossings import checksum

root = Path(__file__).resolve().parent
receipt = root / 'receipt.json'
result = json.loads(receipt.read_text())
spec = result['merge_spec']
with open_mapping(Path(spec['baseline'])) as base, open_mapping(Path(spec['patch'])) as patch:
    original = field(base, 'manifest')[2]
    staged = field(base, 'manifest')[2]
    candidate = field(patch, 'manifest')[2]
    _, arrays, images, changed = additions(staged, original, candidate, base, base, patch, spec)
    assert changed and {row['node'] for row in changed} == {'r01_c04_ground'}
    assert not arrays and not images
    assert not scoped_ids(index_layout(layout(base)), patch, None)
assert checksum(Path(spec['baseline'])) == result['baseline_sha256']
assert checksum(Path(spec['patch'])) == spec['patch_sha256']
result['merge_dry_run'] = changed
result['holds'] = json.loads((root / 'holds.json').read_text())['ways']
result['limitations'] = [
    'The 34 treads are inferred from mapped length and were preserved. The two class-2 lidar flights test the walking-surface elevation and do not independently resolve every riser.',
    'Verification used packed native geometry and the merge helper. Studio runtime and player traversal were not exercised.',
]
receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
print(json.dumps(changed, indent=2))
