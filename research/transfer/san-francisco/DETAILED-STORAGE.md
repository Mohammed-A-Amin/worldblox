# Open a detailed San Francisco district

Each district is an independent native Studio place produced by the existing city-profile streetscape compiler. The archive stores all bytes of its original XML. Mesh positions, normals, UVs, textures, collision flags, recessed openings, reusable kit meshes and their individual placements survive compression. The compiler applies one fixed geographic scale of 0.28 meters per stud.

From the repository root, choose a district ID from the generated `build/san-francisco-detailed/index.json`. For example, the district containing the northern part of North Beach has ID `x16_z6`. Run the command below with Python and the standard `zstd` executable on PATH. Open the resulting file in Studio when you want to inspect it.

```sh
PYTHONPATH=. python research/transfer/san-francisco/district_store.py restore-index \
  build/san-francisco-detailed/index.json x16_z6 \
  "build/san-francisco-detailed/North Beach.rbxlx"
```

The helper verifies the SHA-256 of the output against the compiler receipt before installing it. An existing identical file is reusable. It preserves a different existing file and reports the mismatch. To transfer one district, copy its complete `districts/ID/` directory and the city index, or use the `restore ARCHIVE OUTPUT --sha256 HASH` command independently. Studio can open the recovered XML file directly.

You can also choose any location by WGS84 longitude and latitude. This example restores the district containing Washington Square in North Beach.

```sh
python3 research/transfer/san-francisco/district_store.py restore-at \
  build/san-francisco-detailed/index.json -122.4103 37.8006 \
  "build/san-francisco-detailed/North Beach.rbxlx"
```

The local release's `Roblox Studio/` folder contains one directly openable place per district. To materialize the same collection on another machine, run the command below after copying the city index and its district archives. Each file is checked against its compiler hash.

```sh
python3 research/transfer/san-francisco/district_store.py restore-all \
  build/san-francisco-detailed/index.json "build/san-francisco-detailed/Roblox Studio"
```

## How the places fit together

The index records each district's WGS84 rectangle, archive-relative path, hashes, sizes and facade count. District Studio coordinates have a local origin near the center of the district. For each axis separately, multiply the district coordinate in studs by `local_to_shared_scale` and add `shared_origin_studs`. The Y offset restores the district elevation datum. The small X/Z scale adjustment converts the district’s local projection to the common city frame. A one-tile fixture had less than 0.000001 stud discrepancy at all four corners. This is placement metadata for comparing or assembling districts. Opening a district reconstructs the original standalone district.

The compressor archives each complete place independently, using streaming Zstandard at level 6. No custom runtime, downloaded assets or new decoder runs in the game. The archival process re-inflates the file and checks its complete byte stream. Two measured cases show why disk estimates must account for the amount of geometry and reuse within a district.

| Verified original place | Original bytes | Archived bytes | Ratio |
| --- | ---: | ---: | ---: |
| Berkeley campus native P516 | 139,730,182 | 39,376,062 | 3.55× |
| North Beach one-tile, 384 facade kit placements | 15,687,148 | 1,698,171 | 9.24× |

The real North Beach test used the stock `rebuild_campus.py --city-profile ... --streetscape` command on WGS84 bounds `-122.4091 37.7986 -122.40785 37.7996`. The original compiler fitted 319 recessed openings and reported zero unsupported placements. The XML was archived and verified in 0.106 seconds and restored and verified in 0.025 seconds on the test laptop. No Studio session is needed to reproduce the storage checks.

## Check the city release

```sh
PYTHONPATH=. python research/transfer/san-francisco/verify_district_store.py \
  build/san-francisco-detailed/index.json \
  build/san-francisco-detailed/selection.json \
  .cache/san-francisco/land.geojson \
  --output build/san-francisco-detailed/coverage.json
```

The verifier compares frozen selections and bounds, verifies both hashes for every archived place, streams each XML to count stored placements and kits, and reconciles named native mesh nodes with the source feature IDs. The geometry manifest’s clipped flags distinguish a district appearance from a unique building component. Multiple components and parts can belong to one OSM building. The report separately counts unique component IDs, repeated district appearances, additional OSM parents represented by their parts, and raw county IDs lacking a corresponding generated feature. The county raw inventory and detailed OSM compiler have different topology filters. The original buildings, roofs and facades retain the limitations of the source data.

Land coverage uses the geometric union of successfully verified rectangles against each Census land component. Rectangles cover water and can straddle the municipal boundary. Land coverage confirms the geographic selection; it does not measure shoreline geometry or demonstrate seam-free walkability. Regional height, frontage classification and any terrain seam checks remain separate from this storage test.

## Compare adjoining terrain

```sh
PYTHONPATH=. python research/transfer/san-francisco/verify_district_terrain.py \
  build/san-francisco-detailed --output build/san-francisco-detailed/terrain-seams.json
```

This reads the ground vertices embedded in each original place, places them in the shared metric frame, and checks the horizontal rectangle and endpoints of every district. Along each shared edge it compares surface elevation at every distinct post from either side using linear interpolation. The report includes every adjacent pair, the worst vertical difference, the mean across all compared posts and how many differ by over 10 cm. Decoded edge profiles are cached by the original place checksum so a growing build can be rechecked quickly.
