"""Detect connected, independently scanned vertical surfaces in footprint-aligned coordinates."""
import numpy as np
from scipy.ndimage import binary_closing, label
from scipy.signal import find_peaks
from shapely import box, union_all
import trimesh

from worldblox.experiment import mesh_heights


def cutters(shell, data, outward=False, simplify=0, rectangular=False, layered=False):
    pitch=.5
    length=np.linalg.norm(data["b"]-data["a"])
    st,z,n,src=(data[k] for k in ("st","z","side","src"))
    stations=np.arange(.5,length-.5,pitch)
    elevations=np.arange(np.ceil(shell.bounds[0,2]*2)/2,np.floor(shell.bounds[1,2]*2)/2,pitch)
    if len(stations)<3 or len(elevations)<5:
        return [],[]
    x,h=np.meshgrid(stations,elevations)
    base=mesh_heights(shell,np.column_stack((x.ravel(),h.ravel()))).reshape(x.shape)
    # Estimate dominant facade planes only from cells containing a vertically spread,
    # laterally tight set of echoes. A flat roof can otherwise dominate the histogram.
    iz=np.floor((z-elevations[0])/pitch+.5).astype(int)
    ix=np.floor((st-stations[0])/pitch+.5).astype(int)
    ok=(ix>=0)&(ix<len(stations))&(iz>=0)&(iz<len(elevations))
    cells=iz[ok]*len(stations)+ix[ok]
    groups=np.split(np.flatnonzero(ok)[np.argsort(cells)],np.flatnonzero(np.diff(np.sort(cells)))+1)
    measurements=np.full(x.size,np.nan)
    for g in groups:
        if len(g)<4 or np.ptp(z[g])<.17:
            continue
        a,b,c=np.percentile(n[g],[25,50,75])
        if c-a<.18:
            measurements[iz[g[0]]*len(stations)+ix[g[0]]]=b
    measurements=measurements.reshape(x.shape)
    bins=np.arange(-.55,6.15,.05)
    counts,_=np.histogram(measurements[np.isfinite(measurements)],bins)
    peaks,_=find_peaks(counts,prominence=10,distance=5)
    solids=[]; records=[]
    for peak in peaks:
        mid=(bins[peak]+bins[peak+1])/2
        match=abs(measurements-mid)<.13
        if not match.any():
            continue
        depth=float(np.median(measurements[match]))
        # Restrict to the current outer shell. Avoid extending a cut over the skyline.
        if outward:
            # Keep proposed projections attached to the mapped shell and within a
            # metre of it. Farther foreground returns can be a separate structure.
            eligible=(depth>base+.15)&(depth<base+1.)
        else:
            eligible=(base>depth+.15)&(base<depth+4)
        mask=binary_closing(match,structure=np.ones((3,3))) & eligible
        regions,count=label(mask)
        for k in range(1,count+1):
            rows,cols=np.nonzero(regions==k)
            observed=(regions==k)&match
            if observed.sum()<24 or len(np.unique(rows))<5 or len(np.unique(cols))<3:
                continue
            support=np.zeros(len(st),bool)
            support[ok]=observed[iz[ok],ix[ok]]&(abs(n[ok]-depth)<.14)
            ids,qty=np.unique(src[support],return_counts=True)
            if np.count_nonzero(qty>=20)<2:
                continue
            footprint=union_all(box(x[rows,cols]-.25,h[rows,cols]-.25,x[rows,cols]+.25,h[rows,cols]+.25))
            rectangle_evidence=None
            if outward and rectangular:
                # Fill across scan gaps only where returns also support a shared face.
                r0,r1=rows.min(),rows.max()+1
                c0,c1=cols.min(),cols.max()+1
                window=(iz>=r0)&(iz<r1)&(ix>=c0)&(ix<c1)
                cells=(iz[window]-r0)*(c1-c0)+ix[window]-c0
                residual=np.abs(n[window]-depth)
                size=(r1-r0)*(c1-c0)
                near=np.bincount(cells[residual<.18],minlength=size)
                far=np.bincount(cells[residual>.35],minlength=size)
                support_fraction=float(np.mean(near>=2))
                conflict_fraction=float(np.mean((far>=3)&(near==0)))
                accepted=(support_fraction>=.65 and conflict_fraction<=.10 and
                          eligible[r0:r1,c0:c1].all())
                if accepted and layered:
                    from layered import partition
                    selected=partition(cells,n[window],src[window],depth,base[r0:r1,c0:c1])
                    rr,cc=np.nonzero(selected)
                    if len(rr):
                        station=stations[c0+cc]; height=elevations[r0+rr]
                        footprint=union_all(box(station-.25,height-.25,station+.25,height+.25))
                    else:
                        continue
                elif accepted:
                    footprint=box(*footprint.bounds)
                rectangle_evidence=dict(supported_fraction=support_fraction,
                                        conflicting_fraction=conflict_fraction,accepted=bool(accepted))
            if simplify:
                footprint=footprint.simplify(simplify,preserve_topology=True)
            # Limit the solid to this wall-facing interval in station and elevation.
            for poly in getattr(footprint,"geoms",[footprint]):
                start=float(np.min(base[rows,cols])-.05) if outward else depth
                end=depth if outward else float(np.nanmax(base)+1)
                prism=trimesh.creation.extrude_polygon(poly,height=end-start)
                prism.apply_transform([[1,0,0,0],[0,0,1,start],[0,1,0,0],[0,0,0,1]])
                solids.append(prism)
            records.append(dict(depth_m=round(depth,3),area_m2=len(rows)*pitch**2,
                                measured_cells=int(observed.sum()),bounds=list(footprint.bounds),
                                strips=[int(i) for i,v in zip(ids,qty) if v>=20]))
            if rectangle_evidence is not None:
                records[-1]["rectangle"]=rectangle_evidence
                records[-1]["modeled_area_m2"]=float(footprint.area)
    return solids,records
