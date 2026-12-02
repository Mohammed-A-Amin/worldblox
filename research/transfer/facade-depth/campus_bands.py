"""Inventory recurring horizontal survey bands on mapped campus wall runs."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks


def bands(points, length, roof, spacing=.15):
    st, side, z, cls, first, order = points.T
    ground = z[cls==2]
    if len(ground)<4:
        return []
    low = np.median(ground)+2
    bins = np.arange(low, roof-1.5, spacing)
    if len(bins)<4:
        return []
    use=(abs(side)<2.5)&((cls==6)|((cls==1)&(first==1)&(order==1)))
    counts=np.histogram(z[use],bins)[0]
    peaks=find_peaks(counts,prominence=max(12,.4*length),distance=6)[0]
    results=[]
    for i in peaks:
        h=bins[i]+spacing/2
        band=use&(abs(z-h)<.18)
        cells=np.floor(st[band]/2).astype(int)
        occupied,n=np.unique(cells,return_counts=True)
        supported=occupied[n>=3]
        if len(supported)<5 or 2*len(supported)<.45*(length-4):
            continue
        depths=[np.median(side[band][cells==k]) for k in supported]
        if np.quantile(abs(depths-np.median(depths)),.8)>.30:
            continue
        results.append(dict(z=float(np.median(z[band])),side=float(np.median(depths)),stations=len(supported)))
    return results


def run(package, inventory, output):
    manifest=json.loads((package/'manifest.json').read_bytes())
    items={v['id']:v for v in manifest['features']}
    edges=json.loads((inventory/'edges.json').read_bytes())['features']
    primary=np.load(inventory/'primary_lidar.npz')
    older=np.load(inventory/'evaluation_only_lidar.npz')
    proposals=[]
    scanned=0
    for key,edge in edges.items():
        members=[items[k] for k in edge['members'] if k in items]
        heights=[p['min_roof_elevation_m'] for m in members for p in m['pieces'] if p.get('min_roof_elevation_m') is not None]
        if not heights or edge['length_m']<16 or key not in primary:continue
        scanned+=1
        levels=bands(primary[key],edge['length_m'],min(heights))
        repeated=set()
        for a,b,c in combinations(range(len(levels)),3):
            u,v,w=[levels[k]['z'] for k in (a,b,c)]
            if 2.5<v-u<8 and abs((w-v)-(v-u))<.25:
                repeated.update((a,b,c))
        if len(repeated)<3:continue
        evidence=older[key] if key in older else np.empty((0,6))
        rows=[]
        for k in sorted(repeated):
            row=levels[k].copy()
            st,side,z,cls,first,order=evidence.T
            keep=(abs(z-row['z'])<.20)&(abs(side-row['side'])<.35)&((cls==6)|((cls==1)&(first==1)&(order==1)))
            row['older_returns']=int(keep.sum())
            row['older_stations']=len(np.unique(np.floor(st[keep]/2)))
            rows.append(row)
        proposals.append(dict(edge=key,name=next((m['name'] for m in members if m.get('name')),None),
                              members=edge['members'],levels=rows))
    report=dict(mapped_runs=len(edges),screened_runs=scanned,proposals=proposals)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(scanned,len(proposals))
    for p in proposals:print(p['edge'],p['name'],[r['older_stations'] for r in p['levels']])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('package','inventory','output'):parser.add_argument(k,type=Path)
    run(**vars(parser.parse_args()))
