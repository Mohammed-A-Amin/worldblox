# Rotterdam building survey transfer

At a 70 × 50 m query window in Delfshaven, Rotterdam, the Netherlands' 3DBAG service returned **17 buildings**. The response contains 18 LoD2.2 building parts reconstructed from the 2022 AHN5 point cloud according to their source attributes. Our adapter generated the roofs and wall surfaces directly from their 3D coordinates. No photographs, landmark clicks, generative guesses or agent judgments were used. The aggregate building envelope measures **34.782 m east–west, 54.757 m north–south and 17.835 m vertically**. The API selects objects intersecting the query, so we keep complete returned buildings around its edge. [Regional API query](https://api.3dbag.nl/collections/pand/items?bbox=90392,435903,90462,435953&limit=100) · [3DBAG API documentation](https://docs.3dbag.nl/en/delivery/webservices/) · [automated reconstruction method](https://doi.org/10.14358/PERS.21-00032R2)

The importer keeps three semantic material groups per part with every source object ID in the nodes. It decodes the publisher's 1 mm quantization, triangulates polygon rings with their holes and original winding, then subtracts a single metre origin. Native horizontal axes follow the RD New projected grid, and the vertical coordinate is height above the Dutch NAP datum. glTF axes are projected east, up, and south. Ground in this sample falls above 1 m NAP. This distinction matters when aligning a separate Dutch terrain survey. The GLB embeds its source CRS, datum-preserving origin, axes, credit and license. [CityJSON 2.0 specification](https://www.cityjson.org/specs/2.0.1/) · [3DBAG formats](https://docs.3dbag.nl/en/delivery/cityjson/)

| What was checked | Result |
| --- | --- |
| Semantic source polygons | 71 roofs, 253 walls, 18 building bases |
| Serialized GLB | 54 named mesh nodes, 950 triangles, 3 illustrative PBR colors |
| Source-to-GLB geometry | Maximum emitted vertex to corresponding source vertex and maximum source ring vertex to exported face both below 0.0000021 m |
| Independent API request for one of the 17 buildings | The publisher's single-building response used a different quantization origin. Its three exported mesh groups agreed within 0.00000042 m |
| Mesh dimensions in project units | 124.22 studs east–west, 195.56 studs north–south, 63.70 studs vertically at 0.28 m per stud |
| Khronos validator | 0 errors and 0 warnings |
| Provider-reported LoD2.2 reconstruction RMSE | 0.204–0.788 m across 17 buildings, median 0.405 m |

The micrometre comparisons measure preservation of the provider's reconstructed geometry. The RMSE is the provider's fit metric. We have no new ground-truth survey or Studio import measurement for this Dutch block. The model includes two nearly collinear roof sliver triangles whose normals point downward, with a combined area of 0.00138 m². The receipt records these with the other checks. [Verification receipt](receipt.json) · [single-building cross-check](https://api.3dbag.nl/collections/pand/items/NL.IMBAG.Pand.0599100000064286)

## Running it

The local result is `build/rotterdam-cityjson/buildings.glb`. The adapter is a standalone regional source path, independent of the default Berkeley pipeline. It accepts CityJSON 2.0 documents or 3DBAG-style single/collection CityJSONFeature API envelopes with a quantization transform and an explicit metric east/north/up CRS. It selects LoD2.2 Building or BuildingPart solids and requires roof, wall or ground semantic labels on their faces. It preserves all returned qualifying objects in the supplied response. This adapter reads one local document and implements no API pagination. Large requests should supply a complete regional source using the provider's bulk or pagination tools. [3DBAG web service and pagination](https://docs.3dbag.nl/en/delivery/webservices/)

From the project root, in its Python environment:

```sh
folder=build/rotterdam-cityjson
mkdir -p "$folder"
url='https://api.3dbag.nl/collections/pand/items?bbox=90392,435903,90462,435953&limit=100'
curl -fsSL "$url" -o "$folder/rotterdam.json"
python -m worldblox.cityjson_buildings "$folder/rotterdam.json" "$folder/buildings.glb" \
  --source-url "$url" --credit '© 3DBAG by tudelft3d and 3DGI' \
  --credit-url https://docs.3dbag.nl/en/copyright/ \
  --license-url https://creativecommons.org/licenses/by/4.0/
curl -fsSL 'https://api.3dbag.nl/collections/pand/items/NL.IMBAG.Pand.0599100000064286' \
  -o "$folder/single-feature.json"
python -m pytest -q tests/test_cityjson_buildings.py
```

The full per-node receipt is emitted beside the GLB. For a fresh survey-grade replay, save the Khronos validator JSON report for the same GLB as `build/rotterdam-cityjson/gltf-validation.json`, then run `PYTHONPATH=. python research/transfer/rotterdam/verify.py build/rotterdam-cityjson build/rotterdam-cityjson/rechecked.json`. Compare the geometric metrics and digests to the checked-in receipt. The service is live and can publish new survey or release bytes over time.

## Using the same strategy elsewhere

The Dutch service supplies measured roof shape and reconstructed walls. As with any LoD2 building source, exact facade openings, roof equipment, texture, terrain and vegetation require additional evidence. The semantic material colors in this export are placeholders. A source-selection agent can download comparable licensed regional geometry, prove its coverage, verify metric coordinates and select it ahead of a procedural roof. The area around the buildings still needs its own terrain and canopy sources. The tests and round-trip checker establish support for this input contract and region. Other cities' GML, 3D Tiles, multi-solids, unclassified walls, geographic angles or unfixed vertical frames require separately verified input paths. [3DBAG data model](https://docs.3dbag.nl/en/schema/concepts/) · [CityJSON](https://www.cityjson.org/)

## Does the Berkeley roof refinement help here?

Reuse the supplied 3DBAG roof on these blocks. A second local fit to an AHN5 surface raster made the typical large errors worse in both selections. After the first trial we wrote down this choice and tested it on another block about 2.2 km away. Across 53 scored buildings, both blocks used the same Berkeley fitter and zero individually edited roofs. This measures transfer within one regional data provider. [Frozen comparison and second-block selection](roof-transfer-protocol.md) · [First block](roof-transfer.json) · [Second block](roof-second.json)

| Output on exactly the same interior raster cells | Delfshaven, 16 buildings / 3,445 cells | Second block, 37 buildings / 8,976 cells |
| --- | ---: | ---: |
| Supplied 3DBAG roof | 0.405 m | 0.256 m |
| Supplied roof plus fixed Berkeley refit | 0.493 m | 0.303 m |
| Flat roof at median construction height | 2.011 m | 1.165 m |
| Triangles per method in roof-only comparison assets | 304 | 401 |

Each entry in metres is the average of the buildings' 90th-percentile absolute discrepancies against AHN4. A lower value means better height agreement. On the second block the refit worsened ten roofs by over 5 cm and improved two by that margin. One supplied roof exceeded 2 m versus two after refitting. The original source returned 40 buildings there. Two themselves came from AHN4 and were excluded to avoid grading against their construction source. One further building had seven paired cells, below the 20-cell floor. One of the 17 first-block buildings had no interior sites after the one-metre edge buffer. The reference is a different airborne acquisition. Rasterization, trees, rooftop equipment and capture dates can affect both comparisons. The provider evaluated historical clouds when selecting its source. [AHN products and vertical datum](https://www.ahn.nl/dataroom) · [Sheet 37HN1 acquisition index](https://geotiles.citg.tudelft.nl/tiles/html/37HN1.html)

The second block also exposed two publisher-supplied wall faces with only two distinct points and a repeated endpoint in a valid wall. The importer now records the collapsed source faces, preserves the area of the valid wall and drops the zero-area triangle. This let the complete block import with zero per-building geometry edits. Rebuilding the original block produced the identical GLB. [Source adapter](../../../worldblox/cityjson_buildings.py) · [Crossing rings, repeated endpoints and valid-area regressions](../../../tests/test_cityjson_buildings.py)

To repeat, first import the original block as above. Cache the two DSM products under `build/rotterdam-cityjson`, then run the following. The code emits three roof-only comparison assets and a receipt per block. The supplied whole-building scene remains available in each build directory. [AHN5 DSM, Het Waterschapshuis, CC BY](https://basisdata.nl/hwh-ahn/AHN5/03a_DSM_50cm/2023_R_37HN1.TIF) · [AHN4 DSM, CC0](https://basisdata.nl/hwh-ahn/ahn4/03a_DSM_0.5m/R_37HN1.zip) · [Grader source](roof_transfer.py)

```sh
export PYTHONPATH=.
curl -fsSL https://basisdata.nl/hwh-ahn/AHN5/03a_DSM_50cm/2023_R_37HN1.TIF -o build/rotterdam-cityjson/ahn5-dsm.tif
curl -fsSL https://basisdata.nl/hwh-ahn/ahn4/03a_DSM_0.5m/R_37HN1.zip -o build/rotterdam-cityjson/ahn4-dsm.zip
python research/transfer/rotterdam/roof_transfer.py --output build/rotterdam-cityjson/roof-transfer.json
cmp build/rotterdam-cityjson/roof-transfer.json research/transfer/rotterdam/roof-transfer.json
folder=build/rotterdam-roof-second
mkdir -p "$folder"
url='https://api.3dbag.nl/collections/pand/items?bbox=91380,433920,91480,434020&limit=100'
curl -fsSL "$url" -o "$folder/rotterdam.json"
python -m worldblox.cityjson_buildings "$folder/rotterdam.json" "$folder/buildings.glb" \
  --source-url "$url" --credit '© 3DBAG by tudelft3d and 3DGI' \
  --credit-url https://docs.3dbag.nl/en/copyright/ --license-url https://creativecommons.org/licenses/by/4.0/
python research/transfer/rotterdam/roof_transfer.py --folder "$folder" --assets "$folder/roof-transfer" --output "$folder/roof-transfer.json"
cmp "$folder/roof-transfer.json" research/transfer/rotterdam/roof-second.json
```

### Can a small queue safely skip individual reviews?

We calibrated a cheap score on the two measured blocks above, froze its thresholds, then selected three disjoint 100 m windows before opening their inputs. The score compares each supplied roof against the same AHN5 acquisition family that informed it. The independent grader checks AHN4. Three windows returned 86 distinct buildings. Nine used AHN4 or AHN3 for construction and were excluded. Of 77 eligible buildings, 65 had enough construction support for a score. Twelve went to an evidence queue. The first window returned zero buildings. [Protocol and thresholds](routing-protocol.md) · [Export-bound inputs, per-feature results and source hashes](roof-screen.json)

| Frozen definition of a discrepancy | Individual reviews proposed among 65 scoreable roofs | Known discrepancies caught | Known discrepancies outside the queue |
| --- | ---: | ---: | ---: |
| Per-building p90 above 1 m | 2 | 2 of 7 | 5 |
| Per-building p90 above 2 m | 2 | 2 of 4 | 2 |

The score singled out two real survey disagreements, yet it missed roofs that fit their construction source closely. The two misses at the 2 m threshold had construction discrepancies of 0.62 m and 0.20 m, versus 3.99 m and 5.76 m on the earlier flight. A discrepancy establishes disagreement across sources. Its cause and present-day geometry still need adjudication. Both alerts and all four measured discrepancies above 2 m occurred in one window containing 11 scored roofs. A single follow-up that acquires independent evidence for that whole block could cover all four. That last observation is retrospective. The smaller queue has not earned automatic acceptance, and no agent calls or paid labor were measured. [Selective classification and the risk–coverage tradeoff](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)

The screen can be replayed with the two DSM products cached as above. It follows the provider's pagination, checks source digests and requires disjoint parent IDs. The query pages were small enough to count the unique CityObjects and compare with the reported total.

```sh
export PYTHONPATH=.
python research/transfer/rotterdam/roof_screen.py --prepare --output build/rotterdam-screen/replay.json
cmp build/rotterdam-screen/replay.json research/transfer/rotterdam/roof-screen.json
```

© 3DBAG by tudelft3d and 3DGI. Changes by WorldBlox include LoD selection, triangulation, local coordinate conversion, semantic grouping and illustrative colors. For a future public browsable map, the publisher also calls for visible credit at the bottom right. [3DBAG attribution and copyright](https://docs.3dbag.nl/en/copyright/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
