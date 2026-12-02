"""Fit experimental stair and handrail heights to the assembled control's terrain."""
from contextlib import nullcontext
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import shapely

from landing_fit import approach_planes, slopes
from worldblox import mapdata
from worldblox.grid import Grid
from worldblox.terrain import TerrainFaces

region = "cambridge" if "--cambridge" in sys.argv else "berkeley"
control = Path("build") / (region + "-bike-stands")
manifest = json.loads((control / "manifest.json").read_bytes())
grid = Grid(manifest["bounds_wsen"])
tiles = [(t, TerrainFaces(t.bounds, np.load(control / "terrain" / (t.key + ".npy"))))
         for t in grid.tiles()]


class StairSurvey:
    def __init__(self, source, feature):
        self.source = source
        self.feature = feature

    def __getattr__(self, name):
        return getattr(self.source, name)

    def ground(self, x, z):
        xs, zs = np.broadcast_arrays(x, z)
        xy = np.column_stack((xs.ravel(), zs.ravel()))
        offsets = [xy]
        if edge_fit:
            line = self.feature.centerline
            half = self.feature.geometry.area / (2 * line.length)
            stations = shapely.line_locate_point(line, shapely.points(xy))
            run = line.length / mapdata._stair_count(self.feature)
            for end in (-.49, .49):
                at = np.clip(stations + end * run, 0, line.length)
                points = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
                ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(at+.01,line.length)))
                behind = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(at-.01,0)))
                tangent = ahead - behind
                normal = tangent[:, ::-1] * [-1, 1] / np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-9)
                offsets.extend((points-half*normal, points+half*normal))
        height = np.maximum.reduce([self.terrain_height(points) for points in offsets])
        if anchor:
            line = self.feature.centerline
            if self.feature.id not in anchor_cache:
                anchor_cache[self.feature.id] = approach_adjustments(self)
            stations = shapely.line_locate_point(line,shapely.points(xy))
            offsets = anchor_cache[self.feature.id]
            if distribute:
                # Bound the extra height increment between adjacent tread centers.
                n = mapdata._stair_count(self.feature)
                difference = np.clip(offsets[1]-offsets[0],-.005*(n-1),.005*(n-1))
                u = np.clip((stations*n/line.length-.5)/max(1,n-1),0,1)
                height += offsets.mean() + difference*(u-.5)
            else:
                weights = np.clip(1-np.column_stack((stations,line.length-stations))/1.5,0,1)
                height += (weights @ offsets) / np.maximum(1,weights.sum(axis=1))
        count = self.feature.tags.get("step_count", "")
        sign = {"up": 1, "down": -1}.get(self.feature.tags.get("incline"))
        if rise_cap and sign and count.isdecimal() and 2 <= int(count) <= 160:
            line = self.feature.centerline
            n = int(count)
            if self.feature.id not in rise_cache:
                centers = shapely.get_coordinates(shapely.line_interpolate_point(line, (np.arange(n)+.5)*line.length/n))
                z = self.terrain_height(centers)
                offsets = anchor_cache[self.feature.id]
                difference = np.clip(offsets[1]-offsets[0],-.005*(n-1),.005*(n-1))
                base = z + offsets.mean() + difference*np.linspace(-.5,.5,n)
                target = (base[0]+base[-1])/2 + sign*.15*(np.arange(n)-(n-1)/2)
                correction = target-base
                rise_cache[self.feature.id] = correction * min(1,rise_cap/max(1e-9,np.max(np.abs(correction))))
            stations = shapely.line_locate_point(line,shapely.points(xy))
            height += np.interp(stations*n/line.length-.5,np.arange(n),rise_cache[self.feature.id])
        return height.reshape(xs.shape)

    def terrain_height(self, xy):
        out = np.asarray(self.source.ground(*xy.T)).reshape(-1).copy()
        for tile, terrain in tiles:
            xmin, zmin, xmax, zmax = tile.bounds
            inside = (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= zmin) & (xy[:, 1] <= zmax)
            if inside.any():
                out[inside] = terrain.height(xy[inside])
        return out


distribute = "--distribute" in sys.argv
anchor = "--anchor" in sys.argv or distribute
rise_cap = float(sys.argv[sys.argv.index("--rise-cap")+1]) if "--rise-cap" in sys.argv else 0.
if rise_cap and not distribute:
    raise ValueError("Count trial uses the distributed control")
rise_cache = {}
anchor_cache = {}
if anchor:
    buildings, mapped, _ = mapdata.load_map(grid, ".cache/osm", building_passages=True)

def approach_adjustments(survey):
    feature = survey.feature
    line = feature.centerline
    span = line.length / mapdata._stair_count(feature)
    width = feature.geometry.area / line.length
    offsets = []
    for at_start in (True,False):
        end = np.asarray(line.coords[0 if at_start else -1])
        station = span/2 if at_start else line.length-span/2
        inner = np.asarray(line.interpolate(station).coords[0])
        outward = end-inner
        outward /= max(np.linalg.norm(outward),1e-9)
        across = outward[::-1]*[-1,1]
        # Sample the actual mapped approach beyond the flight across its central width.
        xy = end + .35*outward + np.array([-.3,0,.3])[:,None]*width*across
        surface = survey.terrain_height(xy)
        for i,point in enumerate(shapely.points(xy)):
            heights = [0.]
            for idx in mapped.index.query(point,predicate="intersects"):
                f = mapped.features[idx]
                if f.kind not in {"area","road","grove"} or f.tags.get("level","0") != "0" or f.tags.get("layer","0") != "0" or f.material=="water":
                    continue
                heights.append(mapdata._surface_offset(f,region=="berkeley"))
            surface[i] += max(heights)
        nominal = survey.terrain_height(inner[None,:])[0]+mapdata._surface_offset(feature,region=="berkeley")
        offsets.append(np.clip(np.median(surface)-nominal,-.20,.20))
    return np.asarray(offsets)

plane_cache = {}
crossfall = float(sys.argv[sys.argv.index("--crossfall")+1]) if "--crossfall" in sys.argv else 0.0


def tread_slopes(feature, survey, centers):
    if not crossfall:
        return np.zeros_like(centers)
    if feature.id not in plane_cache:
        plane_cache[feature.id] = approach_planes(feature, survey, crossfall)
    return slopes(feature.centerline, centers, plane_cache[feature.id])


fit_landings = "--fit-landings" in sys.argv
join_landings = "--join-landings" in sys.argv
trim_approaches = "--trim-approaches" in sys.argv
batch_flights = "--batch-flights" in sys.argv
balance_ends = "--balance-ends" in sys.argv
seam_guard = "--guard-seams" in sys.argv
join_guard = "--guard-joins" in sys.argv
short_profiles = {}
if "--short-flight" in sys.argv:
    from short_flight import geometry as measured_stair
    evidence = json.loads(Path(__file__).with_name("tread-evidence.json").read_bytes())
    short_profiles[evidence["way"]] = evidence["short_flight"]
    if batch_flights:
        batch=json.loads(Path(__file__).with_name("batch-profiles.json").read_bytes())
        short_profiles.update({fid:r["profile"] for fid,r in batch.items() if "profile" in r})
        if join_guard:
            rejected=json.loads(Path(__file__).with_name("batch-join-rejections.json").read_bytes())
            if seam_guard:
                seam=json.loads(Path(__file__).with_name("batch-seam-grade.json").read_bytes())["results"]
                old,new=seam.values()
                rejected=[fid for fid,r in new.items() if r.get("joins_over_20cm",0)>old[fid].get("joins_over_20cm",0)]
            for fid in rejected:
                short_profiles.pop(fid,None)

support_ids = set()
if "--grounded-treads" in sys.argv:
    evidence = json.loads(Path(__file__).with_name("stair-support-evidence.json").read_bytes())
    support_ids = {fid for fid,row in evidence.items() if row["eligible"]}

junction_support = "--junction-support" in sys.argv
junction_areas = {}
if junction_support:
    steps=[f for f in mapped.features if f.kind=="steps"]
    index=shapely.STRtree([f.geometry for f in steps])
    for i,f in enumerate(steps):
        hits=index.query(f.geometry,predicate="intersects")
        overlaps=[f.geometry.intersection(steps[j].geometry) for j in hits if i!=j]
        junction_areas[f.id]=shapely.union_all([area for area in overlaps if area.area>.01])
cut_support=None
if "--cut-support" in sys.argv:
    from cut_support import CutSupport
    cut_support=CutSupport(next(Path("build").glob("*preserve-seamguard-balanced-guard-batch-trim-endfit-shortflight-risk")))

def fit(function):
    def generate(feature, tile, survey, *args, **kwargs):
        stair_survey = StairSurvey(survey, feature)
        if feature.id in short_profiles:
            meshes = list(measured_stair(feature,tile,survey,short_profiles[feature.id],function.__name__ == "_stair_rails",join_landings or fit_landings))
        else:
            meshes = function(feature, tile, stair_survey, *args, **kwargs)
        if function.__name__ == "_stairs" and feature.id in support_ids:
            for mesh in meshes:
                half = len(mesh.vertices)//2
                underside = mesh.vertices[half:]
                grade = stair_survey.terrain_height(underside[:,[0,2]])
                # Only extend shallow slabs. Retain large spans where support is uncertain.
                if np.isfinite(grade).all() and np.max(underside[:,1]-grade) <= 1.2:
                    mesh.vertices[half:,1] = np.minimum(underside[:,1],grade-.08)
                    refine = cut_support is not None
                    if refine and junction_support:
                        boundary_xy=shapely.multipoints(underside[:,[0,2]]).convex_hull
                        refine = (tile.boundary.distance(boundary_xy)>.01 and
                                  junction_areas[feature.id].intersects(boundary_xy))
                    if refine:
                        xy=underside[:,[0,2]]
                        samples=np.vstack([xy,mesh.triangles_center[:,[0,2]],xy.mean(axis=0)])
                        low=cut_support.minimum(samples)
                        if low is not None and np.max(underside[:,1])-low<1.2:
                            mesh.vertices[half:,1]=np.minimum(mesh.vertices[half:,1],low-.06)
        if feature.id in short_profiles:
            return meshes
        if not crossfall:
            return meshes
        meshes = list(meshes)
        line = feature.centerline
        n = mapdata._stair_count(feature)
        if line.length < .1:
            return meshes
        centers = shapely.get_coordinates(shapely.line_interpolate_point(line, (np.arange(n)+.5)*line.length/n))
        slopes_by_tread = tread_slopes(feature, stair_survey, centers)
        for mesh in meshes:
            xy = mesh.vertices[:,[0,2]]
            if function.__name__ == "_stairs":
                middle = xy.mean(axis=0, keepdims=True)
                stations = shapely.line_locate_point(line,shapely.points(middle))
            else:
                stations = shapely.line_locate_point(line,shapely.points(xy))
            indices = np.clip((stations*n/line.length).astype(int),0,n-1)
            mesh.vertices[:,1] += np.sum((xy-centers[indices])*slopes_by_tread[indices],axis=1)
        return meshes
    return generate


edge_fit = "--edge-fit" in sys.argv
destination = "build/" + region + "-terrain-fit-stairs" + ("-edges" if edge_fit else "")
terrain_patch = nullcontext()
if "--cut" in sys.argv or "--gated" in sys.argv:
    from worldblox import build
    from terrain_cut import cut_builder
    gated = "--gated" in sys.argv
    destination += "-cut-gated" if gated else "-cut"
    shared = "--shared" in sys.argv
    if shared:
        destination += "-shared"
    end_margin = 0 if "--full" in sys.argv else .15
    if end_margin == 0:
        destination += "-full"
    terrain_patch = patch.object(build, "terrain_mesh", cut_builder(grid, StairSurvey, short_profiles=short_profiles, gated=gated, shared=shared, end_margin=end_margin, tread_slopes=tread_slopes, low_relief=region == "berkeley"))

cover_patch = nullcontext()
if "--clip-grass" in sys.argv:
    destination += "-grass"
    path_entries = "--path-entries" in sys.argv
    if path_entries:
        destination += "-entries"
    source_map = mapdata.load_map
    def clip_grass(*args, **kwargs):
        if path_entries:
            kwargs["path_entries"] = True
        buildings, scenery, sources = source_map(*args, **kwargs)
        stairs = shapely.STRtree([f.geometry for f in scenery.features if f.kind == "steps"])
        flight_areas = shapely.union_all([f.geometry for f in scenery.features if f.kind=="steps" and f.id in short_profiles])
        for f in scenery.features:
            if trim_approaches and f.kind=="road" and f.tags.get("highway") in {"footway","path","pedestrian"} and f.tags.get("layer","0")=="0" and f.tags.get("level","0")=="0":
                if f.geometry.intersects(flight_areas):
                    f.geometry = f.geometry.difference(flight_areas)
            if f.kind not in {"area","grove"} or f.material != "grass":
                continue
            hits = stairs.query(f.geometry, predicate="intersects")
            if len(hits):
                f.geometry = f.geometry.difference(shapely.union_all(stairs.geometries.take(hits)))
        scenery.index = shapely.STRtree([f.geometry.buffer(8) if f.kind in mapdata.POINT_PROPS else f.geometry for f in scenery.features])
        return buildings, scenery, sources
    cover_patch = patch.object(mapdata, "load_map", clip_grass)

if anchor:
    destination += "-distributed" if distribute else "-anchor"
if rise_cap:
    destination += f"-count{rise_cap:g}"
grid_patch = nullcontext()
if "--count-ground" in sys.argv:
    from count_ground import fit_posts, post_offsets
    from worldblox import build
    cap = float(sys.argv[sys.argv.index("--count-ground")+1])
    protected = "--protect-buildings" in sys.argv
    adjustments = fit_posts(tiles,mapped.features,cap,buildings if protected else ())
    original_grid = build.ground_grid
    def fitted_grid(*args,**kwargs):
        x,z,y = original_grid(*args,**kwargs)
        return x,z,y+post_offsets(x,z,adjustments)
    grid_patch = patch.object(build,"ground_grid",fitted_grid)
    for tile, terrain in tiles:
        w,n,e,s = tile.bounds
        x,z = np.meshgrid(np.linspace(w,e,terrain.cells[0]+1),np.linspace(n,s,terrain.cells[1]+1))
        terrain.heights = terrain.heights + post_offsets(x,z,adjustments)
    destination += f"-groundcount{cap:g}" + ("-protected" if protected else "")
survey_patch = nullcontext()
build_survey_patch = nullcontext()
if "--dem" in sys.argv:
    from dem import DEMSurvey
    from worldblox import build, survey as survey_module
    if "--count-ground" in sys.argv:
        raise ValueError("DEM trial controls terrain independently")
    observed = DEMSurvey(survey_module.prepare_survey(grid,Path(".cache/worldblox"),source="global"),grid,"england" if "--england-dem" in sys.argv else "usgs")
    if "--dsm" in sys.argv:
        if "--england-dem" in sys.argv:
            from dem import snapshot
            from scipy.ndimage import map_coordinates
            samples,details=snapshot(grid,"england-surface")
            def measured_surface(x,z):
                x,z=np.broadcast_arrays(x,z)
                m=details["margin_m"]
                return map_coordinates(samples,[z.ravel()+m,x.ravel()+m],order=1,mode="constant",cval=np.nan,prefilter=False).reshape(x.shape)
            observed.surface=measured_surface
            observed.provenance["surface"]=details
        else:
            flight=survey_module.prepare_survey(grid,Path(".cache/worldblox"),source="alameda")
            observed.surface=flight.surface
            observed.provenance["surface"]=flight.provenance["primary_lidar"]
        observed.provenance["surface_role"]="measured above-ground surface, roof height observations"
        destination += "-dsm"
    survey_patch = patch.object(survey_module, "prepare_survey", return_value=observed)
    build_survey_patch = patch.object(build,"prepare_survey",return_value=observed)
    dense = "--dense-grid" in sys.argv
    spacing = float(sys.argv[sys.argv.index("--post-spacing")+1]) if "--post-spacing" in sys.argv else 4.48
    def dem_grid(bounds,survey,**kwargs):
        w,n,e,s = bounds
        nx,nz = np.ceil(np.array([e-w,s-n])/spacing).astype(int)*(2 if dense else 1)
        x,z = np.meshgrid(np.linspace(w,e,nx+1),np.linspace(n,s,nz+1))
        return x,z,observed.ground(x,z)
    if join_landings:
        from short_flight import landing_grid
        dem_grid=landing_grid(dem_grid,grid,observed,mapped.features,short_profiles)
    grid_patch = patch.object(build,"ground_grid",dem_grid)
    tiles = [(tile,TerrainFaces(tile.bounds,dem_grid(tile.bounds,observed)[2])) for tile in grid.tiles()]
    if fit_landings:
        if balance_ends:
            parent=next(Path("build").glob("*preserve-guard-batch-trim-endfit-shortflight-risk"))
            approaches=json.loads((parent/"flight-approaches.json").read_bytes())
        for f in mapped.features:
            if f.kind!="steps" or f.id not in short_profiles:
                continue
            p=short_profiles[f.id]
            heights=[]
            for end,other in [(0,1),(-1,-2)]:
                pt=np.asarray(f.centerline.coords[end])
                direct=pt-np.asarray(f.centerline.coords[other])
                direct/=np.linalg.norm(direct)
                xy=pt+.08*direct+np.linspace(-.4,.4,5)[:,None]*f.geometry.area/f.centerline.length*direct[::-1]*[-1,1]
                heights.append(float(np.median(StairSurvey(observed,f).terrain_height(xy)))+.014)
            if balance_ends and f.id in batch and f.id in approaches:
                n=mapdata._stair_count(f)
                primary=np.array([p["upper_landing_height_m"],p["upper_landing_height_m"]+n*p["rise_m"]])
                outside=np.array(approaches[f.id])
                # Closest primary profile consistent with the spread of the adjoining surface.
                tolerance=np.maximum(.06,np.ptp(outside,axis=1)/2+.002)
                heights=np.clip(primary,outside.max(axis=1)-tolerance,outside.min(axis=1)+tolerance)
            proposed_rise=(heights[1]-heights[0])/mapdata._stair_count(f)
            if batch_flights and f.id in batch and not .08<=np.sign(p["rise_m"])*proposed_rise<=.24:
                del short_profiles[f.id]
                continue
            p["upper_landing_height_m"]=heights[0]
            p["rise_m"]=(heights[1]-heights[0])/mapdata._stair_count(f)
    destination += "-dem1" + ("-dense" if dense else "") + (f"-post{spacing:g}" if spacing != 4.48 else "")
if crossfall:
    destination += f"-crossfall{crossfall:g}"

fixture_masks = None
if "--mask-host" in sys.argv:
    if not {"--dsm", "--skylights"}.issubset(sys.argv):
        raise ValueError("Host roof masking requires measured surfaces and mapped skylights")
    from observe import outlines
    responses = json.loads((control/"sources.json").read_bytes())["map"]["responses_sha256"]
    fixture_masks = shapely.STRtree([poly for _, poly, tags in outlines(grid, responses) if "fixme" not in tags])

preserve_measured = "--preserve-measured" in sys.argv
risk_gaps = "--risk-plane-gaps" in sys.argv
screen_gaps = "--screen-plane-gaps" in sys.argv
regional_gaps = "--fill-plane-gaps" in sys.argv
campus_mode = "--campus-roofs" in sys.argv
plane_inputs = {}
if "--return-planes" in sys.argv:
    from returns_fit import sample as plane_sample, screened_fill
    plane_features, _, _ = mapdata.load_map(grid, ".cache/osm", building_passages=True)
    if "--campus-roofs" in sys.argv:
        root = Path(".cache/return-roofs-campus")
        expected = json.loads(Path("research/transfer/return-roofs/campus-coverage.json").read_bytes())
        for groups in build.place_features(plane_features,grid).values():
            for fid,parts,_,_ in groups:
                cells = np.load(root/f"{fid}-primary.npy")
                if len(cells) != expected[fid]["primary"]["plane_cells"]:
                    raise ValueError(f"Coverage mismatch for {fid}")
                for part in parts:
                    use = shapely.intersects_xy(part,cells[:,0],cells[:,1])
                    if use.sum() >= max(20,.12*part.area):
                        plane_inputs[part.wkb] = cells[use]
    for fid, footprint, tags in ([] if "--campus-roofs" in sys.argv else plane_features):
        path = Path(".cache/return-roofs-transfer" if "--transfer-roofs" in sys.argv else ".cache/return-roofs") / f"{fid}-primary.npy"
        if path.exists():
            cells = np.load(path)
            if len(cells) >= max(20, .12*footprint.area):
                plane_inputs[footprint.wkb] = cells
fit_local_roofs = "--fit-local-roofs" in sys.argv
gallery_profiles = {}
if "--colonnades" in sys.argv:
    from colonnade import fit as fit_gallery, carve as carve_gallery
    hosts, routes, _ = mapdata.load_map(grid, ".cache/osm")
    for route in routes.features:
        if (route.kind != "road" or route.tags.get("highway") != "footway"
                or route.tags.get("covered") != "colonnade"
                or route.tags.get("layer","0") != "0" or route.tags.get("level","0") != "0"
                or [route.tags.get("colonnade:"+s) for s in ("left","right")].count("open") != 1):
            continue
        for fid,poly,_ in hosts:
            if poly.covers(route.centerline) and grid.polygon.covers(poly):
                profile=fit_gallery(grid,route,poly,observed,floor_profile="--gallery-floor" in sys.argv)
                if profile:
                    gallery_profiles[poly.normalize().wkb]=profile
    observed.provenance["mapped_colonnades"]=list(gallery_profiles.values())
building_patch = nullcontext()
if "--dsm" in sys.argv:
    original_building = build.build_building
    def observed_building(poly,tags,survey,*args,**kwargs):
        cells = plane_inputs.get(poly.wkb)
        if cells is None and plane_inputs and not campus_mode:
            cells = next((v for k,v in plane_inputs.items() if shapely.from_wkb(k).equals(poly)),None)
        fill_risk = None
        if risk_gaps and cells is not None:
            difference = survey.surface(cells[:,0],cells[:,1]) - cells[:,2]
            finite = difference[np.isfinite(difference)]
            if len(finite)>=20:
                fill_risk = float(np.mean(finite>1.0))
        mask = None
        if fixture_masks is not None:
            hits = fixture_masks.query(poly, predicate="intersects")
            if len(hits):
                mask = shapely.union_all(fixture_masks.geometries.take(hits))
        class BuildingObservations:
            def __getattr__(self,key):
                return getattr(survey,key)
            def surface(self,x,z):
                measured = survey.surface(x,z) if cells is None else plane_sample(cells,x,z)
                if screen_gaps and cells is not None:
                    measured = screened_fill(cells,x,z,measured,survey.surface)
                if (regional_gaps or (fill_risk is not None and fill_risk<.10)) and cells is not None and np.isnan(measured).any():
                    measured = np.where(np.isfinite(measured), measured, survey.surface(x,z))
                return measured if mask is None else np.where(shapely.intersects_xy(mask,x,z),np.nan,measured)
            def color(self,x,z):
                return None
        sampled = BuildingObservations()
        pieces, receipt = original_building(poly,tags,sampled,*args,**kwargs)
        if cells is not None:
            count = len(cells)
            if preserve_measured and receipt["roof_method"] == "tag or height prior":
                cells = None
                pieces, receipt = original_building(poly,tags,sampled,*args,**kwargs)
                receipt["planar_fit_fallback"] = "candidate lacked usable measured roof"
            receipt["planar_return_cells"] = count
        if fill_risk is not None:
            receipt["fraction_high_first_returns"] = fill_risk
        if fit_local_roofs:
            from local_roofs import fit_local
            mesh, stats = fit_local(pieces[0][1], poly, sampled)
            pieces[0] = (pieces[0][0], mesh)
            receipt["local_roof_trial"] = stats
            receipt["max_roof_elevation_m"] = float(mesh.bounds[1,1])
        profile=gallery_profiles.get(poly.normalize().wkb) if gallery_profiles else None
        if profile and len(pieces)==1:
            pieces[0]=(pieces[0][0],carve_gallery(pieces[0][1],profile))
            receipt["mapped_colonnade"]=profile
        return pieces, receipt
    building_patch=patch.object(build,"build_building",observed_building)

skylight_patch = nullcontext()
if "--skylights" in sys.argv:
    from generate import skylight_builder
    source_hashes=json.loads((control/"sources.json").read_bytes())["map"]["responses_sha256"]
    flat="--flat-skylights" in sys.argv
    scenery_builder = skylight_builder(grid,source_hashes,observed,build.build_scenery,flat)
    if "--mapped-columns" in sys.argv:
        from columns import builder as column_builder
        scenery_builder = column_builder(grid,source_hashes,observed,scenery_builder,masonry="--masonry-profile" in sys.argv)
        destination += "-columns"
    skylight_patch=patch.object(build,"build_scenery",scenery_builder)
    destination += "-skylights" + ("-plane" if flat else "")
    if fixture_masks is not None:
        destination += "-hostmask"

if "--return-planes" in sys.argv:
    destination += "-returnplanes" + ("-transfer" if "--transfer-roofs" in sys.argv else "")
if campus_mode:
    destination += "-campus"
if preserve_measured:
    destination += "-preserve"
if junction_support:
    destination += "-junctions"
if cut_support is not None:
    destination += "-cutbase"
if support_ids:
    destination += "-groundedtreads"
if seam_guard:
    destination += "-seamguard"
if balance_ends:
    destination += "-balanced"
if join_guard:
    destination += "-guard"
if batch_flights:
    destination += "-batch"
if trim_approaches:
    destination += "-trim"
if fit_landings:
    destination += "-endfit"
if join_landings:
    destination += "-joined"
if short_profiles:
    destination += "-shortflight"
if risk_gaps:
    destination += "-risk"
if screen_gaps:
    destination += "-screened"
if regional_gaps:
    destination += "-fillgaps"
if fit_local_roofs:
    destination += "-localroofs"

if "--output" in sys.argv:
    destination = sys.argv[sys.argv.index("--output") + 1]

with skylight_patch, building_patch, build_survey_patch, survey_patch, grid_patch, cover_patch, terrain_patch, patch.object(mapdata, "_stairs", fit(mapdata._stairs)), patch.object(mapdata, "_stair_rails", fit(mapdata._stair_rails)):
    if region == "cambridge":
        from worldblox import build
        sys.argv = ["build", "--bounds", *map(str, grid.bounds), "--output", destination]
        with patch.object(build, "load_map", mapdata.load_map):
            build.main()
    else:
        sys.argv = ["curb_width_build.py", "--all-local", "--low-relief", "build/berkeley-pillar-hydrants",
                    "research/transfer/world-feature-inventory/curb-widths-berkeley.json", destination]
        runpy.run_path("research/transfer/world-feature-inventory/curb_width_build.py", run_name="__main__")

if batch_flights:
    (Path(destination)/"flight-profiles.json").write_text(json.dumps(short_profiles,indent=2)+"\n")
