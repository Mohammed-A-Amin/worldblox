# P25 · Retaining-wall terrain profiles

OSM identifies a retaining wall's horizontal position and puts the lower side on the right in way direction. The campus ways supply no measured heights. The two candidates use only OSM and ordinary global terrain to synthesize a vertical difference. The local surveys grade the exports. [OSM convention](https://wiki.openstreetmap.org/wiki/Tag:barrier%3Dretaining_wall)

Sample centerlines every 2 m, testing terrain 1.5 m to either side. Reopen the ordinary and candidate campus GLBs and intersect upward terrain triangles at each station. Compare their signed differences to direct bare-earth cells in the two Alameda acquisitions. Each wall receives one median absolute error, then the report takes the median across walls. Separate stations along one wall can be correlated. A 3 m transect includes normal slope, and acquisition dates, raster sampling and vegetation can affect the reference. This metric does not measure wall-face height directly. [Baseline and sample locations](grade.json)

The unconstrained trial raises the presumed high side and lowers the low side to approximate a 0.50 m difference on the existing terrain grid, with a 7 m influence radius and maximum 0.50 m post displacement. A 0.90 m target performed worse in the preliminary numerical comparison. That comparison used the same acquisitions, so the two flight results are development evidence. The protected trial applies the same rule while preserving posts within a terrain-cell diagonal of stair footprints. Both are terrain-profile experiments. Neither creates a separate vertical retaining-wall face.

| Quantity | Ordinary | Unconstrained | Stair-protected |
| --- | ---: | ---: | ---: |
| Median wall error, 2018; 39 ways / 411 stations | 0.792 m | 0.620 m | 0.699 m |
| Median wall error, 2021; 38 ways / 449 stations | 0.683 m | 0.659 m | 0.698 m |
| Previously exposed tread centers now buried | — | 35 | 0 |

The 6,896 stair probes use the actual ground and corresponding paving triangles, requiring agreement with modeled tread elevation within 5 mm. The first build changed clearance by over 2 cm at 350 centers. The protected build had zero such changes. Keep both candidates experimental. The protected result offers inconsistent accuracy across flights, and a visible vertical wall needs a terrain edge that follows the mapped line. [First candidate](paired.json) · [Protected candidate](paired-protected.json) · [Stair probes](stairs-protected.json)

Replay from the repository root with the project environment and PYTHONPATH set to the root. Run grade.py, generate.py, paired.py and stairs.py in that order. Repeat the final three with --preserve-stairs. Verify each output directory with python -m worldblox.verify. Use the existing walking-detail Blender renderer on both outputs with the saved matching camera.

## P26 · A vertical face along the mapped line

The next candidate builds a closed strip of soil above the existing terrain triangles on the high side of each simple mapped retaining wall. Its outer edge rises 0.50 m and tapers back to the original ground over 2 m. Both dimensions are estimates. The strip follows tile boundaries and clips away from buildings, roads, steps, bridges and water; it leaves a 10 cm clearance at protected footprints. The original terrain layer remains in the export. Overlapping banks are allocated in stable source ID order. The ordinary generator does not enable this research layer.

At 664 in-bounds test stations, cast a horizontal ray from the low side 20 cm above the original terrain. Require a near-vertical face within 5 cm of the mapped centerline. These rays measure mesh fidelity to the source line. The independent airborne checks still use paired samples 1.5 m to either side and measure relative ground elevation. They do not resolve narrow faces reliably. The stepped profile appears at walking distance, but a universal 0.50 m rise and untuned bank width cannot establish the actual cross-section. The trial also does not handle wall gates or introduce surveyed height values.

Use breakline.py to build the campus, paired.py --breakline and stairs.py --breakline to evaluate the delivered surface, and faces.py and unchanged.py for face and mesh-preservation checks. The first render rounded the wall rim because it averaged vertex normals. A second build split every face into separate vertices and failed topology checks on four mesh groups. The final variant uses the existing planar-shading exporter on the connected soil geometry. [Face checks](faces.json) · [Airborne transects](paired-breakline.json) · [Tread clearances](stairs-breakline.json) · [Original mesh preservation](mesh-preservation.json)
