# San Francisco source inventory

The city selection includes all mapped land in San Francisco County (FIPS 06075). It spans the peninsula, offshore islands and small pieces along the Bay. The empty ocean between them does not have to be generated. The selection uses the 2026 Census geography. It is a statistical boundary and cannot establish property ownership. [U.S. Census TIGER/Line](https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html)

## Boundary

The compiler dissolves the 7,705 county faces marked `LWFLAG=L` and retains holes. The 104 water faces supply the outer county limit when clipping mapped structures over water. The input uses NAD83. The output uses WGS84 longitude/latitude. The 20 disconnected polygons total 120.8243 km² in UTM 10N. The entire envelope is west −123.108020°, south 37.693065°, east −122.327917°, north 37.863203°. Generating every location in that rectangle would extend far beyond the city. [2026 county faces archive](https://www2.census.gov/geo/tiger/TIGER2026/FACES/tl_2026_06075_faces.zip)

## Buildings, streets and mapped details

The input is the Northern California OSM snapshot for December 6, 2026 at 21:21:20 UTC. A first crop retains complete ways and multipolygon members. A second exact pass clips to the county. Streets, rails, buildings, mapped bridges and piers can be over water. Other features must intersect the land or an inland water hole. Feature rows preserve OSM IDs, tags and absolute WGS84 geometry. IDs prefixed with `n`, `w` and `r` identify OSM nodes, ways and relations. [Geofabrik Northern California](https://download.geofabrik.de/north-america/us/california/norcal.html) · [Dated PBF](https://download.geofabrik.de/north-america/us/california/norcal/norcal-261206.osm.pbf) · [© OpenStreetMap contributors, ODbL](https://www.openstreetmap.org/copyright)

| Indexed source objects | Count |
| --- | ---: |
| Building footprints | 161,503 |
| Separately tagged building parts | 1,674 |
| Highway ways including roads, paths and steps | 76,273 |
| Mapped areas including land cover, parks, water and piers | 9,632 |
| Trees recorded as individual nodes | 10,917 |
| Entrances | 1,837 |
| Public-space props and transport nodes | 35,567 |
| Rail segments | 796 |
| Linear structures, including walls and fences | 4,228 |
| Linear waterways | 97 |
| **Total** | **302,524** |

These are source-object counts. Features can occupy several tiles, and a street can consist of many ways. Parents and separately mapped building parts may overlap. Of the parent footprint records, 139,846 have a `height` tag, 3,198 list `building:levels`, 314 give a roof shape, 412 list a building material and 120 have a start date. The road rows include 48,676 footways, 2,637 step ways, 734 bridge-tagged segments and 393 tunnel-tagged segments. The counts measure tag coverage. The values have not been independently surveyed. The area index includes large nature reserves as well as ground surfaces. A reserve boundary alone gives no evidence for assigning a grass or paving material.

## Checks on the frozen inputs

- The OSM download matches the publisher's MD5. The source PBF SHA-256 is `c65b09c1fc189785a75e78be54dbf86ae85a1fc92604f09460517018344f30e7`. The county ZIP SHA-256 is `0d4feb0959e3c84817a6c0aa4506aecd3019c9a7ca288188d6a83408f7ec0f85`. [Publisher checksum](https://download.geofabrik.de/north-america/us/california/norcal/norcal-261206.osm.pbf.md5)
- SQLite integrity passed. The features table and its spatial index each contain 302,524 rows. The index SHA-256 is `36e3afc36c3aa040e834f875549a916dd331e783d275980cf65c4863a8fcfe56`. Four unreadable source geometries were skipped across the broader crop, two buildings and two areas. Their overlap with the city could not be determined.
- Nineteen of the 20 land pieces intersect at least one indexed object. One small offshore rock around 37.7272° N, 123.0322° W contributes a terrain mask with no indexed feature. The largest Southeast Farallon land polygon intersects 13 building footprints and 20 roads or paths. Alcatraz intersects 26 footprints and 60 roads or paths. Treasure Island and Yerba Buena Island form a joined land polygon with 304 footprints and 764 roads or paths. The small portion of Angel Island intersecting San Francisco contains nine footprints and two roads or paths.
- Independent spot lookups found Transamerica Pyramid (`w24222973`), Golden Gate Park (`w158602261`), Golden Gate Bridge centerline (`w537838948`), and an I-80 Bay Bridge centerline (`w497579295`). These checks establish that the source geometry was indexed. Rendering and collision checks belong to the compiled place.

## Reproduce the source index

Use Python 3.12 with the project dependencies, Fiona 1.10.1 and Python osmium 4.2.0. The source run used osmium-tool 1.19.1 to crop the regional snapshot before indexing. Omitting `--osmium` processes the complete regional PBF and needs more memory. Paths below are relative to the repository root.

```sh
python -m pip install fiona==1.10.1 osmium==4.2.0
python research/transfer/san-francisco/city_sources.py .cache/san-francisco --osmium osmium
```

The source files, `land.geojson`, `features.sqlite` and `inventory.json` stay under `.cache/san-francisco/`. The inventory includes the version and hash of each primary source, row counts and per-island intersection counts. The `features` table stores `id`, `kind`, `tags` as JSON and `geom` as WKB. Its `rowid` joins to `spatial.id` for bounding-box queries.

## Additional city inputs

DataSF publishes individual footprint shapes and a LiDAR-derived median above-ground height field, `hgt_median_m`. This value describes the median surface over a footprint. A tower tip, a sloped roof or a parapet may rise above it. The city lists its footprint data under the Open Data Commons Public Domain Dedication and License. The city evidence adapter fetches matching inputs and terrain tiles separately. [City building footprints and field descriptions](https://data.sf.gov/Geographic-Locations-and-Boundaries/Building-Footprints/ynuv-fyni) · [DataSF license metadata](https://data.sfgov.org/api/views/ynuv-fyni) · [Elevation tiles](https://registry.opendata.aws/terrain-tiles/) · [City evidence adapter](city_evidence.py)

The detailed North Beach city-profile run uses the global adapter. Its 634.11 × 643.76 m grid has 25 tiles, 1,082 resolved footprint/part records and 797 mapped scenery features. The generator hashes the original OpenStreetMap responses before parsing. The 8 m sampled global grid uses Copernicus GLO-30 surface elevations and ESA WorldCover 2021 v200 10 m classes throughout. Its terrain snapshot SHA-256 is `bf6862414254ee3d77bfe8d8af6bd3ae07b9aa467edbc768ea2f6b08f2905e46`. The global DEM captures building and tree influence and cannot independently grade pavement or individual roof elevation. [Copernicus DEM](https://registry.opendata.aws/copernicus-dem/) · [ESA WorldCover](https://esa-worldcover.org/en/data-access)

## Independent terrain sample

The verifier selects a nearby mapped building, road and footway in each of seven named mainland zones. It also selects one building and footway on Southeast Farallon Island. It checks the actual shipped mesh at the selected locations. The mainland controls come from the 2023 USGS San Francisco 1 m bare-earth DEM, published August 26, 2024. They are separate from the lower-resolution Terrain Tiles input. The 2023 product does not cover the two selected Farallon points. Dates, grid resolution and vertical reference can all contribute to a difference. [USGS 3DEP San Francisco project](https://portal.opentopography.org/usgsDataset?dsid=CA_SanFrancisco_1_B23) · [USGS National Map](https://apps.nationalmap.gov/downloader/)

To freeze the USGS controls before grading, use the command below from the repository root. It stores GeoTIFF source URLs and ETags, pixel positions, WGS84 sample coordinates and raw values in `.cache/san-francisco/qa-reference-usgs.json`. The decoder can use the Python `zstandard` package or the `zstd` executable.

```sh
PYTHONPATH=. python research/transfer/san-francisco/verify_city.py --prime-survey-check
PYTHONPATH=. python research/transfer/san-francisco/verify_city.py \
  'build/san-francisco/San Francisco.rbxlx' --output build/san-francisco/independent-verification.json
```

## Earlier citywide preview comparison

These two earlier outputs used the separate streaming preview compiler. The detailed city-profile generation below uses the Berkeley/Fremont compiler. We decoded the first complete preview and the preview release independently of their exporter. The detailed tile count went from 2,127 to 2,132. Both builds cover all 20 Census land polygons at the interior probes. The added detail keeps the same terrain heights at 178,611 seam comparisons across 3,954 adjacent tile pairs.

| Measured from the packed geometry | First citywide pass | Release |
| --- | ---: | ---: |
| Total packed detail triangles | 8,492,289 | 9,745,618 |
| Street fixture triangles | 0 | 1,246,708 |
| Water surface triangles | 0 | 3,446 |
| Downward-facing ground triangles | 92 across 67 tiles | 0 |
| Ground triangles collapsed in horizontal projection | 42 | 0 |

The release has 745,417 wall layout strips. Their dimensions and window arrangements are inferred. All 15 travel locations and the initial spawn had ground or pavement under their coordinates in the final mesh. Actual player movement requires a separate Studio check.

The decoded terrain differed from the independent 2023 USGS pixels by a median absolute 0.068 m and a maximum 0.316 m across 21 mainland checks. Three checks each cover the Richmond, Sunset, Ocean Beach, Golden Gate Park, Lake Merced, Bayview and Hunters Point. The Farallon footway and building hit the shipped geometry. They fall outside the 2023 mainland ground survey.

Nine named buildings had solid projected-footprint intersection-over-union scores of 0.978 to 0.999. The Transamerica Pyramid has an open truss base and a recessed lobby. Its roof and truss projection scored 0.763 IoU. Its decoded ground-contact envelope measured 54.51 × 54.61 m. Its center lies 0.01 m from the mapped parent centroid, and its apex is 260.0 m above the ground. USGS describes a 53 × 53 m base. The first model also placed a generic roof through the specialty model. The release removes that overlapping shell. [SF landmark features](https://media.api.sf.gov/documents/r0246-26.pdf) · [USGS structural survey](https://pubs.usgs.gov/pp/pp1552/pp1552c/pp1552c.pdf)

At three lateral positions on the Golden Gate main span, the packed roadway was within 0.09 m of the frozen model design. The two Bay Bridge deck heights were each within 0.02 m of their design at the three checked positions. These results measure the packed bridge geometry against the declared design. The centerline also hit the Golden Gate deck 12 m and 2 m inside its county cutoff and cleared the deck at 2 m and 12 m outside. Surveyed clearances would require separate observations.

The full local results in `build/san-francisco/independent-verification.json` include both mesh levels, component coverage, one record per detailed tile, building probes, deck elevations, source comparisons and travel targets. The tested place SHA-256 is `391dd17eb3a084182ff4369dc698b26cd2212cd1a62d16b40d420ce2f2d0f909`.

## Inputs for the detailed district compiler

The detailed district route uses `research/berkeley/accuracy-pilot/rebuild_campus.py` and its city-profile path. Its inputs are original OSM nodes, way references and relation members. The flat SQLite geometry index used in the earlier preview cannot reproduce these relationships. The new source preparer reads the dated Northern California PBF, indexes node coordinates and tags, entire way node lists and relevant multipolygons, then prepares an API-shaped snapshot for each requested district. Complete outer/inner member ways, tagged point features and the parser's surrounding context are available to the stock map loader. The snapshot header identifies the originating PBF and observation date. The apparent OSM API request in the stock cache is a cache key; the equivalent local extract comes from Geofabrik.

The detailed city profile uses the original global terrain sampler. The preparer caches two Copernicus GLO-30, two GLO-90, two ESA WorldCover and one NOAA fallback GeoTIFF, including the Farallon side of the longitude boundary. Actual sources used by each district appear in its survey provenance. For the frozen North Beach bounds, using the cached TIFFs produced the same ground array, land-cover array, source versions, checksum and provenance as windowing the remote COGs with the original reader.

```sh
PYTHONPATH=. python research/transfer/san-francisco/district_sources.py
PYTHONPATH=. python research/transfer/san-francisco/district_sources.py \
  --bounds -122.4132 37.7971 -122.4060 37.8029
```

Use the separate `.cache/san-francisco/detailed-cache` directory for `rebuild_campus.py --cache`. The one-time source indexer uses Python osmium 4.2.0, and the tiling driver can call `prime_district(grid, run_cache, source)` before handing that cache to the ordinary compiler. This preserves the Berkeley/Fremont roof, facade, sidewalk and native packaging path.

The primitive index contains 3,929,218 nodes and 482,795 ways. Of the input relations, 1,825 met the unmodified map parser's surface criteria. Every referenced member way for these relations is present. On the North Beach test rectangle the offline and live-API snapshots produced exactly the same 1,082 resolved building geometries and tags and exactly the same 797 mapped scenery geometries. The map source records agreed on every field except the response digests, which differ because the encoded input JSON has different provenance. Four additional mainland/offshore selections exercised the stock parser with network access disabled. The global survey tests also verify reading a frozen raster while retaining its public URL and source version.
