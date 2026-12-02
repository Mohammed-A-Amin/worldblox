# Fit terrain while preserving route contact

`python -m worldblox.build --fit-ground-preserve-routes` runs the conservative ground fit through the normal generator. It requires direct bare-earth observations. The compiler uses the same fitted posts for each tile’s terrain, draped roads, fields and entrance placement. The standard build and the original `--fit-ground` option remain available.

The original unconstrained fit creates eight new buried centerline samples in the combined fitted campus and creates 24 new gaps above 30 cm relative to the original campus. The optimizer can move an existing terrain triangle underneath a staircase whose treads were placed separately. A same-material wall, plaza, lamp or bench that intersects a draped path can also become the highest material at a walking probe. [Original paired comparison](../../terrain-fit/joint-walk.json)

The new rule takes the regular Huber fit, then restores the three original vertex heights on every terrain triangle touched by a fixed stair or bridge deck. It also protects the overlap between a route footprint and a fixed surface or prop of the same material. Preserving those three vertices keeps the whole triangle fixed at all intervening positions. Ordinary draped paths continue to follow the fitted ground elsewhere. The two-metre search around mapped lamp and bench centers covers their present procedural templates. The rule takes each tile’s source geometry and measured ground, with no local feature IDs, independent-flight scores, or previous exported scene. [Production code](../../../worldblox/route_constraints.py) · [Robust fitting experiment](../../terrain-fit/README.md) · [Triangulation-based elevation fitting](https://www.nist.gov/publications/triangulation-based-l1-fitting-terrain-surfaces)

## Method selection

We compared 1,016,943 screened, earlier-flight ground returns against the same primary input and terrain mesh budget for every option. Western columns 0–4 contain 503,631 samples and eastern columns 6–10 contain 439,560. Column 5 is a buffer. These Berkeley samples and many route diagnostics have been exposed in previous studies. The third column is a geographic regression check. The fit itself uses only the production survey. [Primary Alameda LiDAR](https://www.fisheries.noaa.gov/inport/item/71712) · [Earlier northern California LiDAR](https://www.fisheries.noaa.gov/inport/item/58957) · [Mask comparison](mask-comparison.json)

| Ground fit | Locked interior posts out of 59,675 | West p90 | East p90 | All p90 |
| --- | ---: | ---: | ---: | ---: |
| Original campus | – | 11.75 cm | 12.99 cm | 12.22 cm |
| Unconstrained Huber | 0 | 10.93 cm | 11.52 cm | 11.11 cm |
| Protect only stairs and bridges | 2,904 | 10.95 cm | 11.58 cm | 11.16 cm |
| **Protect rigid route surfaces and crossings** | **4,828** | **10.97 cm** | **11.76 cm** | **11.23 cm** |
| Protect every road and walkway | 29,044 | 11.65 cm | 12.78 cm | 12.08 cm |

The selected conservative fit keeps 89.3% of the unconstrained whole-campus reduction in p90 error, with a 0.12 cm penalty relative to the unconstrained fit. The measured outcomes for the narrower and broader masks in the table concern terrain fit alone. Only the selected mask was built and verified for the complete circulation and landmark workflow. It protects the whole footprint and shared-material crossings without requiring all roads to freeze.

## Complete campus validation

The normal stage-one CLI produced byte-identical geometry to the research build for all 66 tile GLBs, all 66 height arrays, the campus assembly and the placed South Hall assembly. Applying the experimental second-stage clearance guard twice produced identical final GLB bytes. The original geometry inventory has 1,066 nodes. All original node transforms and all 58 detailed South Hall recursive mesh/material signatures survive in the final model. Terrain and newly draped scenery account for changes outside the landmark. The second stage retains all 1,000 nonterrain mesh signatures from stage one, all 166 embedded images, and all 12 explicit tangent streams. The 66 ground solids are watertight and consistently wound. The largest terrain mesh has 6,664 triangles and the largest asset mesh has 18,936. The full glTF passed the Khronos validator with zero errors and warnings. [CLI equivalence](normal-cli.json) · [Source-to-final asset and survey checks](export-ground.json) · [Validator](validator.json)

The grade on the **actual final GLB faces** yielded 0.112309 m p90 across the 1,016,943 independent returns, down from 0.122202 m. Returns with more than 20 cm discrepancy fell from 36,670 to 28,164. On eastern Berkeley the final p90 was 0.117539 m. This measures surveyed ground discrepancy. Survey epochs and coverage limit interpretation as present-day accuracy. [Exported-face grade](export-ground.json)

The first-stage constrained fit preserved the original classifications at all 19,263 centerline points with zero new burials or gaps above 30 cm. Adding the second-stage stair/bridge adjustment resolved 30 centerline burials and 79 additional off-center burials across 57 distinct Berkeley ways without adding any new buried samples or gaps above 30 cm across 101,271 probes. There were still 421 buried observations, including repeated samples on the same features. On Oakland’s four tiles the frozen pair of rules resolved six out of 42 buried probes with zero new failures across 1,877 probes. That transfer covers another Bay Area survey pair and has no bridges. The observed reductions count geometric disagreements and require no per-way overrides. They do not measure model API calls or labor savings. [Berkeley centerlines](centerline.json) · [Both regions and off-center counts](../../review-groups/way-cost.json)

## Reproduce

From the repository root, activate its Python 3.12 environment. Use the recorded Berkeley inputs in `.cache/`, the previously generated `build/south-hall-final` landmark, and a fresh output path. The production option fits the coarse terrain. The separate experimental command refines the selected corridors and places the previously verified South Hall asset. Both commands below are reproducible without an inference API.

```sh
method=research/berkeley/constrained-ground-fit
build=build/berkeley-route-preserving
stage2=build/berkeley-route-preserving-stairs
python -m worldblox.build --fit-ground-preserve-routes --survey-canopy \
  --policy worldblox/data/policies/roof-v1.json --output "$build"
mkdir -p "$stage2"
sh "$method/place_guard.sh" "$build" "$stage2" /absolute/path/to/node_modules/gltf-validator
PYTHONPATH=. python "$method/grade_export.py" "$stage2/export-ground.json" "$stage2/guarded-campus.glb"
python -m pytest -q tests/test_route_constraints.py tests/test_terrain_fit.py tests/test_compile.py tests/test_entrances.py
```

The export grade additionally reads the original `build/berkeley-groundcover-canopy` assembly. `grade_ground.py` replays the mask comparison using that baseline and the unconstrained `build/berkeley-fitted-terrain` height arrays. [Regional protocol and input data](../../terrain-fit/protocol.md) · [Second-stage algorithm and transfer](../circulation-refinement/README.md)

## Graded control for subsequent building experiments

`compose_receipt.py` compares the original campus GLB, the standalone landmark, its verified placement in a parent GLB and a derived GLB. For every South Hall component it checks mesh, encoded materials and images, and that the world transform equals its standalone transform shifted by the two geographic origins. It checks the parent's entire known difference from the original placed campus, restricts the new difference to explicitly authorized mesh names, and runs the Khronos validator on the derived asset. The `--terrain-only` rule permits changes to the 66 named ground meshes; a different research stage must instead supply specific node names through `--scope` with `modified`, `added`, `removed` and `moved` lists. A previous composite receipt can be the next verified parent. This verifier supports the flat static glTF format used by these campus assets.

```sh
method=research/berkeley/constrained-ground-fit
base=build/constrained-ground-fit/native
stage2=build/constrained-ground-fit/native-stage2
control=build/constrained-ground-fit/guarded-control-proof/placement.json
PYTHONPATH=. python "$method/compose_receipt.py" "$base" build/south-hall-final \
  "$base/with-south-hall.glb" "$base/with-south-hall.json" "$stage2/guarded-campus.glb" "$control" \
  --terrain-only --operation 'terrain clearance guard' --derivation-receipt "$stage2/guarded-campus.json" \
  --validator-module /absolute/path/to/node_modules/gltf-validator
python -m worldblox.campus_review "$base" --assembly "$stage2/guarded-campus.glb" \
  --placement-receipt "$control" --photo-inventory build/area-review/commons-building-photos.json \
  --camera-catalog research/berkeley/kartaview-camera-metadata.json.gz \
  --facade-packet research/berkeley/south-hall/facade-packet.json --rebind-placed-facade \
  --output build/constrained-ground-fit/guarded-control-review
```

The six review files bind all 400 building IDs and 66 tile packets to the final guarded GLB. The campus-wide standard environment sample includes 50,105 ground positions and has 0.262323 m p90 error; the separate low-slope raw-return benchmark covers 1,016,943 locations and has 0.112309 m p90 error. South Hall is the one building with a registered façade measurement. [Review output digests](guarded-control-review.json)
