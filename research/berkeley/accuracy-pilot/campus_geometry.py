"""Measure unchanged contacts and paired roof error on reloaded pilot geometry."""

from collections import Counter

import numpy as np
import shapely
import trimesh

from research.berkeley.roofer.foundations import bottom, stations
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.terrain_fit import raster_centers


def world_vertices(scene, node):
    transform,key=scene.graph[node]
    return trimesh.transform_points(scene.geometry[key].vertices,transform)


def audit(old, new, old_manifest, new_manifest, survey, origin, polygons, holdouts):
    old_hosts=feature_nodes(old,old_manifest["features"],None)
    new_hosts=feature_nodes(new,new_manifest["features"],None)
    terrain=[node for node in old.graph.nodes_geometry if node.endswith("_ground")]
    ground=_world_mesh(old,terrain,origin)
    new_ground=[node for node in new.graph.nodes_geometry if node.endswith("_ground")]
    identical_ground = set(terrain) == set(new_ground) and all(
        np.array_equal(world_vertices(old,node),world_vertices(new,node)) for node in terrain
    )
    thresholds = {node for node in old.graph.nodes_geometry if "_mapped_doors" in node}
    after_thresholds = {node for node in new.graph.nodes_geometry if "_mapped_doors" in node}
    changed_doors=sorted(thresholds ^ after_thresholds | {
        node for node in thresholds & after_thresholds
        if not np.allclose(world_vertices(old,node),world_vertices(new,node),atol=1e-5,rtol=0)
    })
    foundation, paired_roofs = {}, {}
    for key in sorted(polygons.keys() & old_hosts.keys() & new_hosts.keys()):
        # Material finishing can emit the same shell as separate wall and roof meshes.
        suffixes=("_building","_building-wall-finish")
        names=[n for n in old_hosts[key] if n.endswith(suffixes)]
        updated=[n for n in new_hosts[key] if n.endswith(suffixes)]
        if not names or not updated:
            continue
        poly=polygons[key]
        a,b=_world_mesh(old,names,origin),_world_mesh(new,updated,origin)
        xy=stations(poly)
        if len(xy):
            level=mesh_heights(ground,xy)
            before,after=bottom(a,xy)-level,bottom(b,xy)-level
            common=np.isfinite(before)&np.isfinite(after)
            foundation[key]=dict(stations=len(xy),common=int(common.sum()),
                                 lost=int((np.isfinite(before)&~np.isfinite(after)).sum()),
                                 new_gaps=int((common&(before<=.3)&(after>.3)).sum()))
        if key not in holdouts:
            continue
        xy=raster_centers(poly.bounds,1,(.5,.5))
        truth=survey.reference_surface(*xy.T)
        rgb=survey.color(*xy.T)[:,0].astype(float)
        nir=survey.nir(*xy.T).astype(float)
        valid=(shapely.contains_xy(poly.buffer(-1),*xy.T)&np.isfinite(truth)
               &((nir-rgb)/np.maximum(1,nir+rgb)<=.28)
               &(truth>survey.ground(*xy.T)+2.5))
        first,second=mesh_heights(a,xy[valid]),mesh_heights(b,xy[valid])
        common=np.isfinite(first)&np.isfinite(second)
        paired_roofs[key]=dict(
            eligible=int(valid.sum()), paired=int(common.sum()),
            lost=int((np.isfinite(first)&~np.isfinite(second)).sum()),
            before_p90_m=float(np.quantile(abs(first[common]-truth[valid][common]),.9)) if common.any() else None,
            after_p90_m=float(np.quantile(abs(second[common]-truth[valid][common]),.9)) if common.any() else None,
        )
    totals=Counter()
    for item in foundation.values():
        totals.update(item)
    return dict(identical_terrain=identical_ground, mapped_door_meshes=len(thresholds),
                changed_mapped_door_meshes=changed_doors, foundation_totals=dict(totals),
                foundation_by_building=foundation, paired_roofs=paired_roofs)
