"""Locate repeating vertical flute shadows in the gaps between registered openings."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from shapely.geometry import Polygon
import trimesh
from valley import runs
from package import mesh_heights,linear_colors


def fit_shafts(photo,survey):
    scale=4
    im=np.asarray(Image.open(photo).convert("L").resize((882*scale,700*scale),Image.Resampling.LANCZOS),float)
    center=survey["canopy_center_station_m"]
    xscale=survey["x_m_per_pixel"]
    lower=[o for o in survey["openings"] if o["row"]=="lower"]+survey["entries"]
    windows=sorted(tuple(round(430+(v-center)/xscale) for v in o["station_m"]) for o in lower)
    records=[]
    for (_,left),(right,_) in zip(windows,windows[1:]):
        x0=(left+1)*scale
        patch=im[290*scale:515*scale,x0:(right-1)*scale]
        band=gaussian_filter1d(patch,4,axis=1)-gaussian_filter1d(patch,1,axis=1)
        profile=band[(350-290)*scale:(416-290)*scale].mean(axis=0)
        peaks=find_peaks(profile,prominence=1.2,distance=6)[0]
        best=[]
        for i,start in enumerate(peaks[:-1]):
            for next_peak in peaks[i+1:]:
                period=next_peak-start
                if period<7 or period>len(profile)/4:
                    continue
                seq=[start,next_peak]
                for p in peaks[peaks>next_peak]:
                    if abs(p-seq[-1]-np.median(np.diff(seq)))<=2:
                        seq.append(p)
                if len(seq)>len(best):
                    best=seq
        if len(best)<5:
            continue
        pitch=np.median(np.diff(best))
        ix=np.arange(max(0,int(best[0]-pitch*.45)),min(len(profile),int(best[-1]+pitch*.45)))
        template=profile[ix]-profile[ix].mean()
        scores=(band[:,ix]-band[:,ix].mean(axis=1)[:,None])@template/(template@template)
        valid=gaussian_filter1d(scores,4)>.35
        sections=[s for s in runs(valid) if s[0]<(350-290)*scale and s[-1]>(428-290)*scale]
        if not sections:
            continue
        section=max(sections,key=len)
        check=band[(430-290)*scale:(449-290)*scale,ix].mean(axis=0)
        corr=float(np.corrcoef(template,check)[0,1])
        if corr<.8:
            continue
        # Follow the pier through the smooth base and capital while both neighboring
        # openings remain darker. Stop at the first sustained loss of edge contrast.
        cx=int(x0+np.mean(best))
        span=int(.72*(right-left)*scale)
        strip=gaussian_filter1d(im[:,cx-span:cx+span+1],2,axis=1)
        mid=np.median(strip[:,span-4:span+5],axis=1)
        contrast=np.minimum(mid-np.median(strip[:,:6],axis=1),mid-np.median(strip[:,-6:],axis=1))
        contrasted=gaussian_filter1d(contrast,3)>35
        bands=[s for s in runs(contrasted) if s[0]<350*scale and s[-1]>440*scale]
        if not bands:
            continue
        silhouette=max(bands,key=len)
        records.append(dict(outline_y=[float(silhouette[0]/scale),float(silhouette[-1]/scale)],x_peaks=((x0+np.array(best))/scale).tolist(),pitch_px=pitch/scale,
                            y_span=[290+section[0]/scale,290+section[-1]/scale],held_correlation=corr))
    return records


def shaft_meshes(records,survey,shell):
    meshes=[]
    for r in records:
        centers=np.array(r["x_peaks"])
        pitch=r["pitch_px"]
        pixels=np.linspace(centers[0]-pitch/2,centers[-1]+pitch/2,len(centers)*10+1)
        stations=survey["canopy_center_station_m"]+(pixels-430)*survey["x_m_per_pixel"]
        top,bottom=survey["threshold_primary_m"]+(551-np.array(r["y_span"]))*survey["y_m_per_pixel"]
        depths=mesh_heights(shell,np.c_[stations,np.full(len(pixels),(top+bottom)/2)])
        if not np.isfinite(depths).all():
            raise ValueError("Fluted shaft extends beyond wall")
        # Single-view brightness locates the grooves. The cross-section is a shallow prior.
        nearest=np.abs(pixels[:,None]-centers).min(axis=1)
        groove=np.maximum(0,np.cos(np.minimum(nearest/pitch,.5)*np.pi))**2
        front=depths+.15-.042*groove
        section=Polygon([*zip(stations,front),(stations[-1],depths[-1]-.02),(stations[0],depths[0]-.02)])
        body=trimesh.creation.extrude_polygon(section,height=top-bottom)
        body.apply_translation([0,0,bottom])
        body.visual.vertex_colors=linear_colors([[169,162,144,255]])[0]
        meshes.append(body)
        for y,join,is_cap in [(r["outline_y"][0],top,True),(r["outline_y"][1],bottom,False)]:
            outer=survey["threshold_primary_m"]+(551-y)*survey["y_m_per_pixel"]
            if (outer-join)*(1 if is_cap else -1)<.05:
                continue
            # The unfluted return is a simplified extrusion. Preserve the detected
            # termination at the adjoining dark openings and join it to the shaft.
            width=stations[-1]-stations[0]
            depth=.19 if is_cap else .14
            block=trimesh.creation.box(extents=[width,depth+.02,abs(outer-join)])
            block.apply_translation([np.mean(stations),np.mean(depths)+(depth-.02)/2,(outer+join)/2])
            block.visual.vertex_colors=linear_colors([[169,162,144,255]])[0]
            meshes.append(block)
    return meshes
