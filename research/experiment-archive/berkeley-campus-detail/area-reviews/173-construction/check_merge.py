"""Verify the merge selector against the frozen V19 place without writing a merged place."""
from pathlib import Path

from benchmark_native import read
from merge_checked_native import additions, field, index_layout, layout, open_mapping, scoped_ids
from surveyed_crossings import checksum
from worldblox.export import write_json

path = Path(__file__).with_name('receipt.json')
receipt = read(path)
spec = receipt['merge_spec']
assert checksum(Path(spec['patch'])) == spec['patch_sha256']
assert checksum(Path(spec['baseline'])) == receipt['baseline_sha256']
with open_mapping(spec['baseline']) as baseline, open_mapping(spec['patch']) as patch:
    baseline_metadata = field(baseline, 'manifest')[2]
    candidate_metadata = field(patch, 'manifest')[2]
    stage_metadata = field(baseline, 'manifest')[2]
    edits, arrays, images, made = additions(stage_metadata,baseline_metadata,candidate_metadata,baseline,baseline,patch,spec)
    assert len(edits) == len(made) == 7 and not arrays and not images
    assert {r['node'] for r in made} == {'r02_c09_ground'}
    assert not scoped_ids(index_layout(layout(baseline)),patch,None)

receipt['merge_readback'] = made
receipt['merge_scope_check'] = 'Existing native merge helper accepted seven packed chunk replacements in r02_c09_ground and zero other mesh, image or placement additions.'
write_json(path, receipt)
for epoch in ('before','after'):
    for flight in next(iter(receipt[epoch].values()))['surveys']:
        stats = [w['surveys'][flight] for w in receipt[epoch].values()]
        count = sum(s['matched'] for s in stats)
        mae = sum(s['matched']*s['mae_m'] for s in stats)/count
        print(epoch, flight, count, mae)
