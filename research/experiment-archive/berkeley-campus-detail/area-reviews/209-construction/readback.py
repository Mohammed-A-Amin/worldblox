"""Summarize the distinct visual deck, packed route ties, and independent survey support."""
from hashlib import file_digest
import json
import numpy as np
from shapely import LineString

from probe import BASE, FLIGHTS, HERE, IDS, MANIFEST, ORIGIN, geometry_columns, line, load_place, once, packed_hits, WAYS

EXPECTED = '45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94'
WOOD = 'r02_c06_wood_11'

def highest(hits, predicate):
    return next((hit[0] for hit in hits if predicate(hit)), None)

def by_way(packed, pid):
    raw = json.loads((HERE/f'{pid}-probe.json').read_bytes())
    length = raw['length_m']
    centers = dict(zip(raw['stations'],raw['hits'][4::9],strict=True))
    deck = lambda h: h[1] == WOOD
    road = lambda h: h[2] and '_asphalt_' in h[1]
    terrain = lambda h: h[2] and h[1].endswith('_ground')
    center = [{'station_m':s,'wood_top_m':highest(h,deck),'packed_ground_top_m':highest(h,terrain),
               'packed_asphalt_top_m':highest(h,road),
               'other_collidable_hits': [v for v in h if v[2] and not (road(v) or terrain(v))]}
              for s,h in sorted(centers.items()) if 0 <= s <= length]
    interior = [r for r in center if 0 < r['station_m'] < length and r['wood_top_m'] is not None]
    slope, intercept = np.polyfit([r['station_m'] for r in interior],[r['wood_top_m'] for r in interior],1)
    start_z,end_z = np.polyval([slope,intercept],[0,length])
    surveys = {}
    for f in FLIGHTS:
        station,offset,z,cls = np.load(HERE/f'{pid}-{f}.npz')['points'].T
        corridor = (station >= 0)&(station <= length)&(abs(offset)<=1.0)
        existing_grade = np.interp(station,[0,length],[start_z,end_z])
        near = corridor & (abs(z-existing_grade)<=.25) & np.isin(cls,[1,2,17])
        surveys[f] = dict(**raw['survey'][f],corridor_returns=int(corridor.sum()),
                          classified_bridge_returns=int((corridor&(cls==17)).sum()),
                          within_25cm_of_existing_deck_samples=np.round(np.c_[station[near],offset[near],z[near],cls[near]],3).tolist(),
                          within_25cm_station_thirds=np.histogram(station[near],bins=np.linspace(0,length,4))[0].tolist())
    route = line(WAYS[pid])
    joins = []
    for index, records in enumerate(raw['joins'].values()):
        endpoint = np.asarray(route.coords)[[0,-1][index]]
        for record in records:
            approach = LineString(record['coordinates'])
            station = approach.project(route.boundary.geoms[index])
            sign = 1 if station < approach.length/2 else -1
            distance = np.array([0.,.10,.25,.50,1.,1.5])
            points = np.asarray([approach.interpolate(station+sign*d).coords[0] for d in distance])
            np.testing.assert_allclose(points[0],endpoint,atol=.000001)
            hits = packed_hits(packed,route,points)
            floors = [highest(h,road) for h in hits]
            joins.append(dict(approach_way=f"w{record['way']}",surface=record['tags']['surface'],
                              distance_from_join_m=distance.tolist(),asphalt_top_m=floors,
                              packed_first_surface_m=[highest(h,lambda v: v[2]) for h in hits],
                              wood_join_top_m_extrapolated=round([start_z,end_z][index],4)))
    return dict(centerline_east_south_m=raw['centerline'],tags=raw['way']['tags'],length_m=length,
                centerline_packed_readback=center,approaches=joins,surveys=surveys)

def main():
    path = once(BASE)
    with path.open('rb') as stream:
        digest = file_digest(stream,'sha256').hexdigest()
    assert digest == EXPECTED
    packed = load_place(path)
    meta,_,blobs,*_ = packed
    rows = []
    for row in meta['meshes']:
        if row['node'] != WOOD:
            continue
        payload = blobs[row['key']]
        triangles = (geometry_columns(row,payload)[0].astype(float)+row['center'])*meta['metersPerStud']+ORIGIN
        import hashlib
        rows.append(dict(metadata=row,blob_sha256=hashlib.sha256(payload).hexdigest(),
                         bounds_east_up_south_m=[triangles.min(axis=(0,1)).tolist(),triangles.max(axis=(0,1)).tolist()]))
    assert rows and all(not r['metadata'].get('walkable') for r in rows)
    record = dict(status='hold',baseline=str(path.resolve()),baseline_sha256=digest,native_candidate=None,
        merge_spec=None,changed_nodes=[],changed_placements=[],
        world_frame_manifest=str((BASE/'Rebuilt/geometry/manifest.json').resolve()),
        world_frame={key:MANIFEST[key] for key in ('bounds_wsen','assembled_origin_east_up_south_m','meters_per_stud')},
        source_notes=dict(osm='.cache/osm/a34cccfeb0fa9cfd8466a8b1.json', lidar='.cache/worldblox/survey/raw/<flight>/ept-data',
            profile='Non-withheld EPT returns with original classifications. Near-grade proximity screens the existing deck hypothesis only.',
            authored_geometry='worldblox/mapdata.py build_scenery and _bridge generate visible bridge bodies. The fallback interpolates endpoint terrain and raises it by 0.38 m.',
            runtime='worldblox/data/studio/preview.luau hydrates source mesh rows and maps walkable directly to CanCollide. Collision is inferred from serialized runtime flags and packed triangles.',
            material='Both OSM bridge ways are tagged wood and both hit the same packed wood row. All directly connected mapped approaches are tagged asphalt. Timber species and rail construction are unverified.'),
        packed_wood_rows=rows,ways={f'w{pid}':by_way(packed,pid) for pid in IDS},
        hold_reasons={
          'w1224670945':'The wood span is already rendered and its north end stands roughly 0.28 m above the adjacent path. The dense 2021 flight provides scattered low returns but no classified bridge or consistent deck trace across the full span. Nearby 2018 returns do not independently resolve the deck.',
          'w1224670947':'The east reach of the existing deck is buried under packed terrain, while the west end sits above the asphalt approach. Returns below, around and above existing grade do not trace a deck plane across the span in either flight.'},
        release_condition='Obtain identifiable deck surface and edge observations along each span and surveyed adjacent path ties. Replace only the equivalent wood components in the shared packed row, preserve asphalt route branches, and verify the serialized crossing lanes and collision clearance.',
        limitations=['Vertical ray analysis of packed geometry from disk. No Studio physics or field observation.',
                     'A near-grade hit can come from terrain, vegetation or bridge structure. Proximity alone cannot label a deck.',
                     'No new bridge grade or collision proxy met the evidence gate.'])
    (HERE/'receipt.json').write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':
    main()
