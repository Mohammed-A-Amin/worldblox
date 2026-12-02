"""Replace terrace patches where a native plane explains more construction-flight cells."""
import json

import manifold3d as mf
import numpy as np
import shapely
import trimesh
from pyproj import Transformer
from shapely.geometry import Polygon

from worldblox.experiment import mesh_heights


def fit_sections(solid, native, grid, origin, floor, footprint, xy, heights, tile_origin, inset, shallow):
    header, feature = map(json.loads,native.read_text().splitlines())
    tr = header['transform']
    xyz = np.array(feature['vertices'])*tr['scale'] + tr['translate']
    lonlat = Transformer.from_crs(32610,4326,always_xy=True).transform(*xyz[:,:2].T)
    plan = np.column_stack(grid.project(*lonlat))
    data = solid.to_mesh64()
    verts = np.asarray(data.vert_properties)[:,:3] + [*origin,floor]
    base = trimesh.Trimesh(verts[:,[0,2,1]],data.tri_verts[:,::-1],process=False)
    terraced = mesh_heights(base,xy)
    masks, wedges, selected = [], [], []
    total = 0
    ceiling=max(xyz[:,2].max(),base.bounds[1,1])-floor+2
    for obj in feature['CityObjects'].values():
        for geom in obj.get('geometry',[]):
            if geom['type']!='Solid' or geom['lod']!='2.2':
                continue
            semantics=geom['semantics']
            for shell,labels in zip(geom['boundaries'],semantics['values'],strict=True):
                for rings,label in zip(shell,labels,strict=True):
                    if semantics['surfaces'][label]['type']!='RoofSurface':
                        continue
                    total+=1
                    ids=np.concatenate(rings)
                    design=np.column_stack([plan[ids]-origin,np.ones(len(ids))])
                    coef,_,rank,_=np.linalg.lstsq(design,xyz[ids,2]-floor,rcond=None)
                    if rank<3 or np.max(abs(design@coef+floor-xyz[ids,2]))>.05:
                        continue
                    region=Polygon(plan[rings[0]], [plan[r] for r in rings[1:]]).buffer(0).intersection(footprint)
                    inside=shapely.contains_xy(region.buffer(-.25),*xy.T)&np.isfinite(terraced)
                    if inside.sum()<10:
                        continue
                    pred=(xy[inside]-origin)@coef[:2]+coef[2]+floor
                    error=abs(pred-heights[inside])
                    gain=np.minimum(abs(terraced[inside]-heights[inside]),2)-np.minimum(error,2)
                    if np.mean(error<.60)<.65 or gain.mean()<.10:
                        continue
                    borders=[]
                    for part in shapely.get_parts(region.buffer(-inset,join_style="mitre")):
                        if part.geom_type=='Polygon':
                            borders.extend(np.asarray(r.coords)[:-1]-origin for r in [part.exterior,*part.interiors])
                    shape=mf.CrossSection(borders,mf.FillRule.EvenOdd)
                    cut_base = max(0., min(terraced[inside].min(), pred.min())-floor-1.) if shallow else 0.
                    if shallow == 'foundation':
                        cut_base = max(0., min(np.min(verts[data.tri_verts[np.asarray(base.face_normals[:,1])>.01],2]),pred.min())-floor-.3)
                    cutter=shape.extrude(ceiling-cut_base).translate([0,0,cut_base])
                    normal=np.array([*coef[:2],-1.])
                    wedges.append(cutter.trim_by_plane(normal,-coef[2]/np.linalg.norm(normal)))
                    masks.append(cutter)
                    selected.append(dict(area_m2=region.area,points=int(inside.sum()),grade=float(np.linalg.norm(coef[:2]))))
    rejected = []
    if tile_origin is not None:
        # Check each combined solid after the same tile-space quantization used by glTF.
        accepted = []
        for cutter, wedge, proposal in zip(masks, wedges, selected, strict=True):
            candidate = ((solid-cutter)+wedge).simplify(.005)
            raw = candidate.to_mesh64()
            pos = np.asarray(raw.vert_properties)[:,:3] + [*origin,floor]
            local = (pos[:,[0,2,1]]-tile_origin).astype(np.float32)
            test = trimesh.Trimesh(local,raw.tri_verts[:,::-1],process=False)
            test.merge_vertices()
            test.update_faces(test.nondegenerate_faces(height=1e-8))
            test.update_faces(test.unique_faces())
            if test.is_volume and not np.any(test.area_faces < 1e-6):
                solid = candidate
                accepted.append(proposal)
            else:
                rejected.append(proposal)
        selected = accepted
    elif masks:
        union=lambda parts: mf.Manifold.batch_boolean(parts,mf.OpType.Add)
        solid=((solid-union(masks))+union(wedges)).simplify(.005)
    return solid, dict(native_planes=total,selected=selected,rejected=rejected)
