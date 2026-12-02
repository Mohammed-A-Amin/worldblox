"""Cut a tread-shaped pocket in the terrain, leaving both outside landings intact."""
import manifold3d as mf
import numpy as np
import shapely
import trimesh
from shapely.geometry import box
from shapely.ops import substring
from trimesh.visual.texture import TextureVisuals

from worldblox import mapdata
from worldblox.terrain import TerrainFaces, terrain_mesh


def cut_builder(grid, survey_type, *, gated, shared, low_relief, end_margin, tread_slopes, short_profiles=None):
    _, scenery, _ = mapdata.load_map(grid, ".cache/osm", building_passages=True)
    steps = [f for f in scenery.features if f.kind == "steps"]
    index = shapely.STRtree([f.geometry for f in steps])

    def build(tile, survey, **kwargs):
        mesh, heights = terrain_mesh(tile, survey, **kwargs)
        cutters = []
        ground = TerrainFaces(tile.bounds, heights) if gated else None
        footprint = box(*tile.bounds)
        for i in index.query(footprint, predicate="intersects"):
            feature = steps[i]
            line = feature.centerline
            if line.length < .1:
                continue
            half = feature.geometry.area / (2*line.length)
            count = mapdata._stair_count(feature)
            run = line.length/count
            centers = shapely.get_coordinates(shapely.line_interpolate_point(line, (np.arange(count)+.5)*run))
            fitted = survey_type(survey, feature)
            center_ground = fitted.ground(*centers.T)
            slopes_by_tread = tread_slopes(feature, fitted, centers)
            edges = np.linspace(0,line.length,count+1)
            profile = (short_profiles or {}).get(feature.id)
            if profile:
                from short_flight import boundaries
                edges = boundaries(feature,profile)
                centers = shapely.get_coordinates(shapely.line_interpolate_point(line,(edges[:-1]+edges[1:])/2))
                center_ground = profile["upper_landing_height_m"] + np.arange(len(centers))*profile["rise_m"] - mapdata._surface_offset(feature,low_relief)
                slopes_by_tread = np.zeros_like(centers)
            for k, elevation in enumerate(center_ground):
                # Compare protecting a short landing strip with stopping at the mapped end.
                start, end = max(end_margin, edges[k]), min(line.length-end_margin,edges[k+1])
                if end <= start:
                    continue
                shape = substring(line,start,end).buffer(half,cap_style="flat",join_style="round",quad_segs=3)
                if not footprint.intersects(shape):
                    continue
                slope = slopes_by_tread[k]
                floor = float(elevation) - .012
                if gated:
                    # The maximum over a piecewise-linear surface is attained at a
                    # clipped facet vertex, even when a grid edge crosses a tread.
                    top = float(elevation) + mapdata._surface_offset(feature, low_relief)
                    cells = ground.polygons.query(shape, predicate="intersects")
                    pieces = shapely.intersection(ground.polygons.geometries.take(cells), shape)
                    vertices = shapely.get_coordinates(pieces)
                    crosses_edge = shared and not footprint.covers(shape)
                    if not crosses_edge and (not len(vertices) or (ground.height(vertices) - (vertices-centers[k]) @ slope).max() < top - .008):
                        continue
                    floor = top - .04
                rings = [np.asarray(r.coords)[:-1] for part in shapely.get_parts(shape)
                         for r in [part.exterior, *part.interiors]]
                solid = mf.CrossSection(rings,mf.FillRule.EvenOdd).extrude(4)
                # Cross-section coordinates use east/south. Map extrusion to world up.
                cutters.append(solid.transform([[1,0,0,0],[slope[0],slope[1],1,floor - centers[k] @ slope],[0,1,0,0]]))
        if not cutters:
            return mesh, heights
        original = mf.Manifold(mf.Mesh64(np.ascontiguousarray(mesh.vertices), np.ascontiguousarray(mesh.faces,dtype=np.uint64)))
        result = mf.Manifold.batch_boolean([original,*cutters],mf.OpType.Subtract)
        if result.status() != mf.Error.NoError or result.is_empty():
            raise RuntimeError(f"Terrain cut failed for {tile.key}: {result.status()}")
        result = result.to_mesh64()
        cut = trimesh.Trimesh(result.vert_properties[:,:3], result.tri_verts, process=False)
        if mesh.visual.kind == "texture":
            w,n,e,s = tile.bounds
            uv = np.column_stack(((cut.vertices[:,0]-w)/(e-w),(s-cut.vertices[:,2])/(s-n)))
            cut.visual = TextureVisuals(uv=uv,material=mesh.visual.material)
        else:
            cut.visual.vertex_colors = mesh.visual.vertex_colors[0]
        return cut, heights
    return build
