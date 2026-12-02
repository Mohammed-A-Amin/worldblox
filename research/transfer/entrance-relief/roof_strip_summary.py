"""Aggregate paired held-flight errors, retaining skips, unchanged sites and regressions."""
import json
from pathlib import Path

def summarize(rows):
    eligible=[r for r in rows if r.get('cells')]
    total=sum(r['cells'] for r in eligible)
    changed=[r for r in eligible if r.get('vertices_changed')]
    def weighted(key):return sum(r[key]*r['cells'] for r in eligible)/total
    return dict(screened=len(rows),graded=len(eligible),cells=total,changed=len(changed),
                improved=sum(r['reopened_mae_m']<r['base_mae_m'] for r in changed),
                worsened=[dict(name=r['building'],increase_m=r['reopened_mae_m']-r['base_mae_m'])
                          for r in changed if r['reopened_mae_m']>r['base_mae_m']],
                cells_weighted_mae_m={k:weighted(k+'_mae_m') for k in ('base','naive','guarded')})
if __name__=='__main__':
    root=Path(__file__).parent
    print(json.dumps({name:summarize(json.loads((root/f'roof-strip-{name}.json').read_bytes())) for name in ('transfer','expanded')},indent=2))
