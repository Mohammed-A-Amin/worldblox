"""Fit continuous outdoor stairs to mapped routes and locally clear buried treads."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import shapely
from shapely import Polygon, STRtree
import trimesh
from trimesh.visual.texture import TextureVisuals

from worldblox.experiment import mesh_heights
from worldblox.export import PALETTE, linear_colors
from worldblox.mapdata import _handrail_sides, _stairs, _surface_boundary
from worldblox.terrain import TerrainFaces


@dataclass
class Flight:
    feature: object
    tile: object
    start: np.ndarray
    axis: np.ndarray
    across: np.ndarray
    length: float
    half_width: float
    levels: np.ndarray
    footprint: Polygon
    shoulder: Polygon
    old_meshes: list
    old_clearance: np.ndarray
    inspection_points: np.ndarray

    def project(self, station, lateral):
        return self.start + np.asarray(station)[..., None]*self.axis + np.asarray(lateral)[..., None]*self.across

    def cut(self, xy, original):
        delta = xy-self.start
        station = delta@self.axis
        lateral = delta@self.across
        overhang = np.maximum.reduce((-station, station-self.length, abs(lateral)-self.half_width))
        feather = np.clip(1-np.maximum(overhang,0)/.36,0,1)
        centers = (np.arange(len(self.levels))+.5)*self.length/len(self.levels)
        y = np.interp(station,centers,self.levels)
        return np.minimum(original,y-.135)*feather + original*(1-feather)

    def deck(self, xy):
        station=(xy-self.start)@self.axis
        index=np.clip(np.floor(station*len(self.levels)/self.length).astype(int),0,len(self.levels)-1)
        return self.levels[index]


def rect(start, axis, across, lo, hi, width):
    return Polygon([start + station*axis + side*width*across
                    for station,side in ((lo,-1),(hi,-1),(hi,1),(lo,1))])


def fit_flight(feature, tile, terrain, survey, occupied, scenery):
    line=feature.centerline
    if (line.length<1.05 or line.length>19 or _handrail_sides(feature.tags)
            or str(feature.tags.get("layer","0"))!="0" or feature.tags.get("bridge")=="yes"
            or feature.tags.get("tunnel","no")!="no"):
        return None
    points=np.asarray(line.coords)
    start=points[0]
    delta=points[-1]-start
    length=float(np.linalg.norm(delta))
    if length<1.05:
        return None
    axis=delta/length
    across=np.array([-axis[1],axis[0]])
    if length<line.length*.997 or np.max(abs((points-start)@across))>.055:
        return None
    half_width=feature.geometry.area/(2*length)
    if not .46<=half_width<=4.:
        return None
    footprint=rect(start,axis,across,0,length,half_width)
    if footprint.symmetric_difference(feature.geometry).area>max(.05,.026*footprint.area):
        return None
    shoulder=rect(start,axis,across,-.36,length+.36,half_width+.36)
    if not tile.polygon.buffer(-.06).contains(shoulder) or occupied.query(shoulder,predicate="intersects").size:
        return None
    hard_cover = []
    for idx in scenery.index.query(footprint,predicate="intersects"):
        other=scenery.features[idx]
        if other.id!=feature.id and other.kind in {"road","bridge","area","steps"} and other.material not in {"grass","water"}:
            hard_cover.append(other.geometry)
    if hard_cover:
        overlap=footprint.intersection(shapely.union_all(hard_cover))
        if overlap.area>.11*footprint.area:
            return None

    old_meshes=_stairs(feature,tile.polygon,survey,.028)
    if len(old_meshes)<3:
        return None
    old=np.array([mesh.bounds[1,1] for mesh in old_meshes])
    if np.ptp(old)>.235*(len(old)-1)+.18:
        return None
    mids=(np.arange(len(old))+.5)*length/len(old)
    approach_points = start + np.array([-.16,length+.16])[:,None]*axis
    approaches = terrain.height(approach_points)+.021
    endpoints=old[[0,-1]] + np.clip(approaches-old[[0,-1]],-.115,.115)
    levels=np.interp(mids,mids[[0,-1]],endpoints)
    if np.max(abs(levels-old))>.285 or abs(levels[-1]-levels[0])<.052:
        return None
    if np.max(abs(np.diff(levels)))>.218:
        return None
    station,lateral=np.meshgrid((np.arange(len(old))[:,None]+[.1,.4,.6,.9]).ravel()*length/len(old),
                                half_width*np.array([-.88,-.56,0,.56,.88]))
    xy=start+station.ravel()[:,None]*axis+lateral.ravel()[:,None]*across
    strata=np.clip(np.floor(station.ravel()/length*len(old)).astype(int),0,len(old)-1)
    raw=terrain.height(xy)
    clearance=old[strata]-raw
    issues=(clearance<-.015)|(clearance>.21)
    if issues.mean()<.10 or np.max(raw-levels[strata])>.56:
        return None
    if np.any(abs(endpoints-approaches)>abs(old[[0,-1]]-approaches)+1e-6):
        return None
    return Flight(feature,tile,start,axis,across,length,half_width,levels,footprint,shoulder,old_meshes,clearance,xy)


def stair_solid(flight, terrain):
    n=len(flight.levels)
    stations=np.linspace(0,flight.length,n+1)
    xy=flight.project(stations[:,None],np.array([-.99,0,.99])*flight.half_width)
    bottom=float(min(terrain.height(xy.reshape(-1,2)).min(),flight.levels.min())-.17)
    profile=np.array([(0,bottom),(flight.length,bottom)]+[
        (station,flight.levels[k]) for k in range(n-1,-1,-1) for station in (stations[k+1],stations[k])
    ])
    polygon=Polygon(profile)
    triangles=shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
    points=shapely.get_coordinates(triangles).reshape(-1,4,2)[:,:3]
    lookup={tuple(point):i for i,point in enumerate(profile)}
    side=np.array([[lookup[tuple(point)] for point in tri] for tri in points])
    turn=np.linalg.det(profile[side[:,1:]]-profile[side[:,:1]])
    side[turn<0]=side[turn<0,::-1]
    count=len(profile)
    xyz = np.vstack([
        np.column_stack((xz[:,0],profile[:,1],xz[:,1]))
        for xz in (flight.project(profile[:,0],-flight.half_width),
                   flight.project(profile[:,0], flight.half_width))
    ])
    a=np.arange(count)
    b=np.roll(a,-1)
    faces=np.vstack((side[:,::-1],side+count,np.column_stack((a,b,b+count)),
                     np.column_stack((a,b+count,a+count))))
    mesh=trimesh.Trimesh(xyz,faces,process=False)
    mesh.fix_normals()
    if not mesh.is_volume:
        raise ValueError(f"Invalid fitted stair solid {flight.feature.id}")
    return mesh


def face_keys(triangles):
    """Order-independent signatures at a 2 mm resolution, for matching frozen old treads."""
    rounded=np.round(np.asarray(triangles)*500).astype('<i8')
    dtype=np.dtype([("east","<i8"),("up","<i8"),("south","<i8")])
    ordered=np.sort(rounded.view(dtype).reshape(-1,3),axis=1).view('<i8').reshape(-1,9)
    return [tuple(row) for row in ordered]


def terrain_cells(triangle, flights):
    """Split a terrain facet on the stair outline and feather boundary."""
    pieces=[triangle]
    for flight in flights:
        for shape in (flight.shoulder,flight.footprint):
            following=[]
            for polygon in pieces:
                if polygon.intersection(shape).area>1e-9:
                    following.extend(shapely.get_parts(shapely.intersection(polygon,shape,grid_size=1e-6)))
                    following.extend(shapely.get_parts(shapely.difference(polygon,shape,grid_size=1e-6)))
                else:
                    following.append(polygon)
            pieces=[candidate for candidate in following if candidate.area>1e-9]
    return pieces


def sculpt_terrain(terrain, flights, source, tile, origin):
    x0,z0,x1,z1=tile.bounds
    y=terrain.heights
    xs,zs=np.meshgrid(np.linspace(x0,x1,y.shape[1]),np.linspace(z0,z1,y.shape[0]))
    coordinates=np.column_stack((xs.ravel(),zs.ravel()))
    n=np.arange(y.size).reshape(y.shape)
    a,b,c,d=n[:-1,:-1].ravel(),n[:-1,1:].ravel(),n[1:,:-1].ravel(),n[1:,1:].ravel()
    original=coordinates[np.vstack((np.column_stack((a,c,b)),np.column_stack((b,c,d))))]
    patches=STRtree([f.shoulder for f in flights])
    trimmed=[]
    for tri in original:
        polygon=Polygon(tri)
        active=patches.query(polygon,predicate="intersects")
        if not len(active):
            trimmed.append(tri)
            continue
        pieces=terrain_cells(polygon,[flights[i] for i in active])
        facets=shapely.get_parts(shapely.constrained_delaunay_triangles(pieces))
        trimmed.extend(shapely.get_coordinates(facets).reshape(-1,4,2)[:,:3])

    xy,idx=np.unique(np.asarray(trimmed).reshape(-1,2).round(6),axis=0,return_inverse=True)
    top=idx.reshape(-1,3)
    signed=np.linalg.det(xy[top[:,1:]]-xy[top[:,:1]])
    top=top[np.abs(signed)>1e-9]
    reverse=signed[np.abs(signed)>1e-9]>0
    top[reverse]=top[reverse,::-1]
    xy,perimeter=_surface_boundary(xy,top)
    original_y=terrain.height(xy)
    moved=original_y.copy()
    for flight in flights:
        moved=np.minimum(moved,flight.cut(xy,original_y))

    # Keep the stored post coordinates exact where roof and sidewalk seams meet the tile.
    for dim,target in ((0,x0),(0,x1),(1,z0),(1,z1)):
        xy[np.abs(xy[:,dim]-target)<.000002,dim]=target
    vertices=np.vstack((np.column_stack((xy[:,0],moved,xy[:,1])),
                        np.column_stack((xy[:,0],original_y-2,xy[:,1]))))
    l,r=perimeter.T
    size=len(xy)
    faces=np.vstack((top,top[:,::-1]+size,np.column_stack((r,l,l+size)),
                     np.column_stack((r,l+size,r+size))))
    uv=np.column_stack(((xy[:,0]-x0)/(x1-x0),(z1-xy[:,1])/(z1-z0)))
    mesh=trimesh.Trimesh(vertices-origin,faces,process=False)
    mesh.visual=TextureVisuals(uv=np.vstack((uv,uv)),material=source.visual.material)
    if not mesh.is_volume or not np.isfinite(mesh.vertex_normals).all():
        return None
    return mesh


def refine_ground(scene, grid, scenery, survey, origin, geometry_dir, *, features=()):
    """Update the assembled scenery only. The survey cache and exported tile seams stay pinned."""
    tiles=list(grid.tiles())
    by_tile=STRtree([tile.polygon for tile in tiles])
    occupied=STRtree([geometry for _,geometry,_ in features])
    terrains={}
    candidates=defaultdict(list)
    for feature in sorted(scenery.features,key=lambda f:f.id):
        if feature.kind!="steps":
            continue
        covering=by_tile.query(feature.geometry,predicate="within")
        if len(covering)!=1:
            continue
        tile=tiles[int(covering[0])]
        if tile.key not in terrains:
            terrains[tile.key]=TerrainFaces(tile.bounds,np.load(geometry_dir/"terrain"/(tile.key+".npy")))
        terrain=terrains[tile.key]
        flight=fit_flight(feature,tile,terrain,survey,occupied,scenery)
        if flight is not None and all(flight.shoulder.disjoint(other.shoulder) for other in candidates[tile.key]):
            candidates[tile.key].append(flight)

    report=[]
    for tile_key, flights in candidates.items():
        by_material=defaultdict(list)
        for node in scene.graph.nodes_geometry:
            if node.startswith(tile_key+"_") and node.rsplit("_",1)[-1].isdigit():
                by_material[node[len(tile_key)+1:].rsplit("_",1)[0]].append(node)
        terrain=terrains[tile_key]
        key_by_node={}
        for material in {f.feature.material for f in flights}:
            for node in sorted(by_material[material]):
                matrix,key=scene.graph[node]
                key_by_node[node]=face_keys(scene.geometry[key].triangles+matrix[:3,3])
        selected=[]
        drops=defaultdict(set)
        for flight in flights:
            desired=Counter(face_keys(np.concatenate([m.triangles for m in flight.old_meshes])-origin))
            strikes=[]
            for node in by_material[flight.feature.material]:
                for index,signature in enumerate(key_by_node[node]):
                    if desired[signature]>0 and index not in drops[node]:
                        strikes.append((node,index))
                        desired[signature]-=1
            if any(desired.values()):
                continue
            for node,index in strikes:
                drops[node].add(index)
            selected.append(flight)
        if not selected:
            continue
        tile=selected[0].tile
        terrain_node=tile.key+"_ground"
        tf,terrain_key=scene.graph[terrain_node]
        cuts=[f for f in selected if np.any(terrain.height(f.inspection_points)>f.deck(f.inspection_points)+.01)]
        cut_ids={f.feature.id for f in cuts}
        inspected={}
        if cuts:
            adjusted=sculpt_terrain(terrain,cuts,scene.geometry[terrain_key],tile,origin+tf[:3,3])
            if adjusted is None:
                continue
            # Grade the meshed export, including the original width instead of just its centerline.
            for f in selected:
                region_points=f.inspection_points-origin[[0,2]]-tf[[0,2],3]
                hit=mesh_heights(adjusted,region_points)+origin[1]+tf[1,3]
                if not np.isfinite(hit).all() or (hit>f.deck(f.inspection_points)+.01).any():
                    adjusted=None
                    break
                inspected[f.feature.id]=hit
            if adjusted is None:
                continue
            scene.geometry[terrain_key]=adjusted

        for node,indices in drops.items():
            if not indices:
                continue
            matrix,key=scene.graph[node]
            mesh=scene.geometry[key].copy()
            keep=np.ones(len(mesh.faces),dtype=bool)
            keep[list(indices)]=False
            if not keep.any():
                scene.delete_geometry(key)
            else:
                mesh.update_faces(keep)
                mesh.remove_unreferenced_vertices()
                scene.geometry[key]=mesh
        for index, f in enumerate(selected):
            mesh=stair_solid(f,terrain)
            ground_height=inspected.get(f.feature.id,terrain.height(f.inspection_points))
            stair_bottom=mesh.bounds[0,1]
            gap=np.maximum(0,stair_bottom-ground_height)
            # Survey/build origin is shared by all tiles; the source node moves us into tile space.
            mesh.apply_translation(-origin-tf[:3,3])
            swatch=np.array([*PALETTE[f.feature.material],255],dtype=np.uint8)
            mesh.visual.vertex_colors=linear_colors(swatch[None])[0]
            node=f"{tile.key}_{f.feature.material}_{900+index}"
            scene.add_geometry(mesh,node_name=node,geom_name=node,transform=tf)
            report.append(dict(feature=f.feature.id,tile=tile.key,node=node,treads=len(f.levels),
                               missing_support_m=max(0,float(f.old_clearance.max())-.18),
                               fitted_support_gap_m=float(gap.max()),
                               baseline_buried_probes=int((f.old_clearance<-.015).sum()),
                               fitted_buried_probes=int((ground_height>f.deck(f.inspection_points)+.015).sum()),
                               probe_count=len(f.old_clearance),ground_cut=f.feature.id in cut_ids,
                               footprint_m2=f.footprint.area,max_riser_m=float(np.max(abs(np.diff(f.levels))))))
    return dict(flights=report, count=len(report), tiles=len({r["tile"] for r in report}),
                walkable_nodes=[r["node"] for r in report],
                treads=sum(r["treads"] for r in report),
                baseline_buried_probes=sum(r["baseline_buried_probes"] for r in report),
                fitted_buried_probes=sum(r["fitted_buried_probes"] for r in report),
                maximum_fitted_support_gap_m=max((r["fitted_support_gap_m"] for r in report),default=0),
                inspected_probes=sum(r["probe_count"] for r in report))
