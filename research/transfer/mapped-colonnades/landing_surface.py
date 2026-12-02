"""Trace connected landing cells from observed last returns around a fitted stair."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import binary_closing, label
from scipy.spatial import cKDTree
from shapely import contains_xy, union_all
from shapely.geometry import Polygon

from returns_fit import extract
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def pavement(scene, origin, xy):
    z = np.full(len(xy), np.nan)
    for node in scene.graph.nodes_geometry:
        if node.rsplit('_',2)[-2] not in {'concrete','pavers','brick','gravel','asphalt'} and not node.endswith('_ground'):
            continue
        surface = _world_mesh(scene,[node],origin)
        lo, hi = surface.bounds[:,[0,2]]
        valid = ((xy >= lo) & (xy <= hi)).all(axis=1)
        if valid.any():
            z[valid] = np.fmax(z[valid],mesh_heights(surface,xy[valid]))
    return z


def measure(folder, prior, stairs, output, surveys, smooth=False, fill=False, fusion=None):
    manifest = json.loads((folder/'manifest.json').read_bytes())
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    grid = Grid(manifest['bounds_wsen'])
    _, scenery, _ = load_map(grid,Path('.cache/osm'))
    base = trimesh.load_scene(folder/'campus.glb',process=False)
    summary = {}
    for f in scenery.features:
        if not stairs.get(f.id,{}).get('selected'):
            continue
        levels = np.array(stairs[f.id]['levels_m'])
        a,b = np.array(f.centerline.coords)
        axis = (b-a)/np.linalg.norm(b-a)
        basis = np.column_stack((axis,axis[::-1]*[-1,1]))
        domain = f.geometry.buffer(14)
        def returns(dataset):
            p = extract(grid,domain,dataset,classes=(0,1,2,6,8))
            return p[(p[:,3]==p[:,4]) & (p[:,2]>levels.min()-.35) & (p[:,2]<levels.max()+.35),:3]
        primary = returns(surveys[0])
        held = returns(surveys[1])
        resolution = .40
        coords = np.arange(-14,14.001,resolution)
        u,v = np.meshgrid(coords,coords,indexing='ij')
        xy = np.column_stack((u.ravel(),v.ravel()))@basis.T+a
        tree = cKDTree(primary[:,:2])
        groups = tree.query_ball_point(xy,.36)
        cells = np.full(len(groups),np.nan)
        for j,ids in enumerate(groups):
            if len(ids)<5:
                continue
            pts = primary[ids]
            if np.linalg.eigvalsh(np.cov(pts[:,:2].T)).min()<.007:
                continue
            h = np.median(pts[:,2])
            if np.quantile(abs(pts[:,2]-h),.8) < .08:
                cells[j]=h
        cells=cells.reshape(u.shape)
        components,_=label(np.isfinite(cells))
        near = (u>=-.8)&(u<=f.centerline.length+.8)&(abs(v)<1.0)
        ids = np.unique(components[near & np.isfinite(cells)])
        valid = np.isin(components,ids) & np.isfinite(cells)
        measured=valid.copy()
        if fill:
            # Admit only short gaps bracketed in two dimensions by a nearly level surface.
            observed=xy[valid.ravel()]
            obs_tree=cKDTree(observed)
            obs_z=cells[valid]
            candidates=binary_closing(valid,structure=np.ones((5,5),dtype=bool)) & ~valid
            for i,j in np.argwhere(candidates):
                center=xy[i*len(coords)+j]
                ids=obs_tree.query_ball_point(center,1.25)
                if len(ids)<7:
                    continue
                delta=observed[ids]-center
                angles=np.sort(np.arctan2(delta[:,1],delta[:,0]))
                if np.diff(np.r_[angles,angles[0]+2*np.pi]).max()>=np.pi:
                    continue
                design=np.column_stack((delta,np.ones(len(ids))))
                model=np.linalg.lstsq(design,obs_z[ids],rcond=None)[0]
                if np.max(abs(obs_z[ids]-design@model))>.095 or np.linalg.norm(model[:2])>.11:
                    continue
                valid[i,j]=True
                cells[i,j]=model[2]
        single_flight = valid.copy()
        shift = None
        if fusion is not None:
            from survey_fusion import blocks, extend
            test = blocks(held[:,:2]) == fusion
            shift = extend(xy,cells,valid,held[~test])
            if fusion >= 0:
                held = held[test]
        # Flat patches retain measured level transitions and close around the stair footprint.
        # Quantize only for grouping adjacent coplanar cells into manageable polygons.
        levels_cm = np.zeros_like(cells,dtype=int)
        levels_cm[valid] = np.rint(cells[valid]/.025).astype(int)
        parts=[]
        footprint=[]
        for h in ([] if smooth else np.unique(levels_cm[valid])):
            rectangles=[]
            for i,j in np.argwhere(valid & (levels_cm==h)):
                corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*resolution/2+[u[i,j],v[i,j]]
                rectangles.append(Polygon(np.round(corners@basis.T+a,8)))
            region = union_all(rectangles).difference(f.geometry)
            for poly in getattr(region,'geoms',[region]):
                if poly.geom_type!='Polygon' or poly.area<.001:
                    continue
                mesh=trimesh.creation.extrude_polygon(poly,.14)
                x,s,z=mesh.vertices.T
                mesh.vertices=np.column_stack((x,z+h*.025-.14,s))-origin
                mesh.invert()
                parts.append(mesh)
                footprint.append(poly)
        if smooth:
            for i,j in np.argwhere(valid):
                offsets=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
                uv=offsets*resolution/2+[u[i,j],v[i,j]]
                square=Polygon(uv@basis.T+a)
                clipped=square.difference(f.geometry)
                heights=[]
                for du,dv in offsets:
                    indices=[(k,l) for k in (i,i+du) for l in (j,j+dv)
                             if 0<=k<len(coords) and 0<=l<len(coords) and valid[k,l]]
                    near=[cells[k,l] for k,l in indices if abs(cells[k,l]-cells[i,j])<.07]
                    heights.append(np.mean(near))
                for poly in getattr(clipped,'geoms',[clipped]):
                    if poly.geom_type!='Polygon' or poly.area<.001:
                        continue
                    mesh=trimesh.creation.extrude_polygon(poly,.14)
                    xy2=mesh.vertices[:,:2]
                    frac=np.clip(((xy2-a)@basis-uv[0])/resolution,0,1)
                    x,y=frac.T
                    top=(1-y)*((1-x)*heights[0]+x*heights[1])+y*((1-x)*heights[3]+x*heights[2])
                    mesh.vertices=np.column_stack((xy2[:,0],top+mesh.vertices[:,2]-.14,xy2[:,1]))-origin
                    mesh.invert()
                    parts.append(mesh)
                    footprint.append(poly)
        full=union_all(footprint)
        surf=trimesh.util.concatenate(parts)
        surf.visual.face_colors=[169,164,152,255]
        mesh_file=output/(f.id+'-landing.glb')
        surf.export(mesh_file)
        reload=trimesh.load_mesh(mesh_file,process=False)
        reload.apply_translation(origin)
        eligible=held[contains_xy(domain,held[:,0],held[:,1]) & ~contains_xy(f.geometry,held[:,0],held[:,1])]
        inside=contains_xy(full,eligible[:,0],eligible[:,1])
        ref=eligible[inside]
        p=mesh_heights(reload,ref[:,:2])
        original=pavement(base,origin,ref[:,:2])
        assert np.isfinite(p).all() and np.isfinite(original).all()
        paths=trimesh.load_scene(prior/'observed-paths.glb',process=False).to_geometry()
        paths.apply_translation(origin)
        path_z=mesh_heights(paths,ref[:,:2])
        indices=np.rint(((ref[:,:2]-a)@basis-coords[0])/resolution).astype(int)
        extra=~measured[indices[:,0],indices[:,1]]
        ground=extract(grid,domain,surveys[1],classes=(2,))
        if fusion is not None and fusion >= 0:
            ground=ground[blocks(ground[:,:2])==fusion]
        inside_ground=contains_xy(full,ground[:,0],ground[:,1])
        ground=ground[inside_ground]
        ground_errors=mesh_heights(reload,ground[:,:2])-ground[:,2] if len(ground) else np.array([])
        assert np.isfinite(ground_errors).all()
        summary[f.id]=dict(area_m2=full.area,unfiltered_classified_ground_points=len(ground),
            ground_disagreements_over_half_meter=int((abs(ground_errors)>.5).sum()),
            unfiltered_ground_mae_m=float(np.mean(abs(ground_errors))) if len(ground) else None,primary_returns=len(primary),interpolated_cells=int((valid & ~measured).sum()),
            interpolated_reference_count=int(extra.sum()),interpolated_mae_m=float(np.mean(abs(p[extra]-ref[extra,2]))) if extra.any() else None,reference_in_height_band=len(eligible),
            reference_in_footprint=len(ref),additional_reference_beyond_ribbons=int((~np.isfinite(path_z)).sum()),
            reference_mae_m=float(np.mean(abs(p-ref[:,2]))),reference_p90_m=float(np.quantile(abs(p-ref[:,2]),.9)),
            baseline_same_points_mae_m=float(np.mean(abs(original-ref[:,2]))),faces=len(reload.faces))
        if fusion is not None:
            new=~single_flight[indices[:,0],indices[:,1]]
            summary[f.id]['fusion']=dict(fold=fusion,vertical_shift_m=shift,new_cells=int((valid & ~single_flight).sum()),
                new_probes=int(new.sum()),new_mae_raw_m=float(abs(p[new]-ref[new,2]).mean()) if new.any() else None,
                new_mae_aligned_m=float(abs(p[new]-ref[new,2]-shift).mean()) if new.any() and shift is not None else None)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('campus','prior','stairs','output','grade'):
        p.add_argument(arg,type=Path)
    p.add_argument('surveys',nargs=2)
    p.add_argument('--smooth',action='store_true')
    p.add_argument('--fill',action='store_true')
    p.add_argument('--fusion',type=int,choices=(-1,0,1,2),help='held-out spatial fold; -1 uses every block for the preview')
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    result=measure(a.campus,a.prior,json.loads(a.stairs.read_bytes()),a.output,a.surveys,a.smooth,a.fill,a.fusion)
    a.grade.write_text(json.dumps(result,indent=2)+'\n')
