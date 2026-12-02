# F25 · Berkeley Greek Theatre stage wall from architectural elevations

The two original wing walls and the central stage wall still distinguish the Greek Theatre from a generic building shell. The experimental GLB reconstructs **the central wall, its three door openings and twelve engaged column envelopes**. It covers 40.33 m horizontally and 12.54 m from the stage to the cornice. The stage floor, wings, seating bowl, interior, working door leaves and fine carvings are outside this model. The campus build remains unchanged. [Checked measurements](results.json) · [Source and credit register](sources.json)

## Archival evidence

The City of Berkeley location facet of the Library of Congress HABS/HAER/HALS collection returned 11 records, including two Lawrence Berkeley laboratory records. The list supplied no Greek Theatre measured building set. The UC Berkeley historic-structure report includes the 1903 drawings themselves. PDF pages 306–308 show the plan, section and complete stage elevation. Page 312 shows the front-left and rear-right elevations at greater scale. Pages 314–315 and 318–323 include portal, wing, plan and section details. The 2007 architect’s field report describes the built form, including three central-wall openings, two wing openings, engaged columns and details left unbuilt. The modern venue lists a playing surface 127 by 28 ft, a different measurement from the long architectural wall. The January 1915 trade publication prints a perspective and plan that also depict unbuilt elements. [LOC inventory](https://www.loc.gov/collections/historic-american-buildings-landscapes-and-engineering-records/?fa=location:california%7Clocation:berkeley) · [Drawing](https://capitalstrategies.berkeley.edu/sites/default/files/2021lrdpeir_addendum5-greek-theatre-final-with-appendices-locked.pdf#page=312) · [Built condition](https://capitalstrategies.berkeley.edu/sites/default/files/2021lrdpeir_addendum5-greek-theatre-final-with-appendices-locked.pdf#page=166) · [1915 period plate](https://www.usmodernist.org/AECA/AECA-1915-01.pdf#page=59) · [Venue dimensions](https://calperformances.org/venue-rental/greek-theatre/)

## How the geometry was generated

1. Read the printed 25 ft dimension between the column-base and abacus levels on the native 5,100 × 3,312 scan. At the normalized 1,300 px sheet width this gives 0.04446 m per pixel. Digitize the floor, cornice, front center axis, six left-hand column axes and clear central and side apertures. Restore the opposing half by symmetry and compare it to the separate full elevation. The modeled segment stops just outside the outermost column on each side. It excludes the projecting wing returns.
2. Extrude one wall polygon with three physical cutouts. The 2007 report describes an approximately 2 ft wall thickness and 3½ ft column diameter. The twelve half-round columns use a simplified tapered envelope. Their centerlines and vertical placement come from the drawing. Their precise taper, extrusion depth, colour and face offsets have no independent present-day measurement. The middle opening is 2.45 × 5.47 m and the side openings are 1.24 × 2.82 m each.
3. Align the wall with the longest common edge of the two mapped stage/backstage parts, 40.43 m long, independently of the photo controls. Use the 2021 survey at 33 stage-side transects to estimate the floor elevation, 122.84 m in the primary survey. The local right-handed asset is X along the stage toward the northwest, Y up and Z toward the audience. The registered asset bakes the same meshes into regional east/up/south metres. To compose with the current full-campus GLB, subtract its manifest’s `assembled_origin_east_up_south_m` from regional vertex positions. The local-to-regional matrix is in the receipt. [Implementation](stage.py) · [Metric and geographic receipt](results.json)

## What independent observations support

| Check | Observation |
| --- | --- |
| Front-facing 2009 photo, three independent aperture targets | A planar transform uses four column-axis endpoints, excluding all door coordinates. Predicted-to-observed aperture IoU is 0.771 left, 0.912 center and 0.807 right. All three exceed 0.75. The investigator saw both sources and manually digitized the controls and targets. The photograph supplies an independent acquisition rather than a blind benchmark. |
| Drawing height vs two airborne acquisitions | The drawing predicts 12.537 m. Across 33 stations each, median crest-to-deck height is 12.860 m in 2021 and 12.850 m in 2018, differences of +0.323 m and +0.313 m. The grader uses a ±3 m horizontal corridor to capture the crest and compares height to the nearby stage within each acquisition. |
| Raw crest position vs mapped line | 9,546 non-ground returns in 2021 and 584 in 2018 passed the same 1 m height and ±4 m horizontal bands. Each flight supported 33 stations. Median station q90 toward the audience is 0.283 m behind the map line in 2021 and 0.287 m behind in 2018. The respective strip centers lie 1.382 and 1.543 m behind it. A broad roof strip supplies weaker evidence for the position of the vertical wall and its doors. |
| Final binary geometry | Each GLB has 13 closed, consistently wound parts, 828 triangles and zero Khronos errors, warnings or infos. Across corresponding serialized vertices, the maximum rigid-transform error is 0.061 mm. Fifteen normal rays passed through the three voids and nine adjacent control rays hit solid geometry. Each GLB carries the source/rights register in glTF scene extras. |

The 2009 frontal photograph shows all three opening positions. The 1906 Library of Congress panorama shows a stage-side opening and part of the main wall. A separate oblique 2007 upload has temporary event scaffolding. Only the frontal image was used for the numerical opening test. The results validate the ratios and gross height of this section. They leave the precise wall-normal door locations, aperture recess depths, current open/closed state and appearances unresolved. [2009 CC BY-SA photo](https://commons.wikimedia.org/wiki/File:Hearst_Greek_Theatre_(Berkeley,_CA).JPG) · [1906 LOC image and rights](https://www.loc.gov/item/2007663412/) · [2007 public-domain image](https://commons.wikimedia.org/wiki/File:MooreGreekTheaterUCBerkeley.JPG) · [Raw crest measurements](crest.py)

## Cost and transfer

This reconstruction used one local archive search, manual reading of one dimensioned elevation with an overall drawing as a cross-check, selection of two OSM parts, four photo registration points and three held-out aperture outlines. No site-specific machine learning or model API calls were needed. The affine scaling, mirrored openings, clipping, extrusion, two-flight checks and mesh verification can be reused; discovering interpretable drawings, matching the intended wall, and identifying controls remain localized work. This trial provides no workforce-time estimate or automated coverage rate for the other 399 campus buildings.

The archive supplies public access to the report. We established no open redistribution license for its PDF or scanned elevation. The GLBs contain newly constructed geometry, neutral display colors and source credits. The separately published 1915 plan provides historical context. The 2009 photograph carries CC BY-SA 3.0 and the LOC lists no known publication restrictions on the 1906 image. Full source files remain in the local cache. [Source register](sources.json)

## Reproduce

Run from the repository root with the Worldblox dependencies and pinned Berkeley survey cache. The raw-return check uses the same source reader as the Hilgard trial. These commands write two standalone meshes, their georeferencing sidecar and validation receipts. `GLTF_VALIDATOR` may point to an installed `gltf-validator` Node package. The generated meshes are available in `build/measured-elevations/export/`.

```sh
export PYTHONPATH=.
python research/berkeley/measured-elevations/stage.py build/measured-elevations/export
python research/berkeley/measured-elevations/verify.py build/measured-elevations/export
python research/berkeley/measured-elevations/crest.py build/measured-elevations/export
node research/berkeley/measured-elevations/validate.cjs build/measured-elevations/export
```
