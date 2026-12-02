# Recovering stairs by fitting the ground underneath

One survey-driven terrain correction reduced the number of Berkeley stairways with a buried centerline sample from **71 to 54** on the full campus with fitted ground and the detailed South Hall. It also improved a separate four-tile test around Oakland's Cleveland Cascade. Both tests reuse the same generator and clearance settings. There were no per-stair or per-bridge edits.

## What changes in the mesh

The compiler builds flat stair treads from a primary ground survey. Its original 4.48 m terrain triangles can cross a depression in that survey and cover a tread. The correction subdivides terrain triangles near mapped stairs and bridges, samples the finer survey, and tapers vertical adjustments over the outer 0.5 m of the corridor. A neighboring tile makes the same subdivision decision at a shared edge. The idea follows work on fitting terrain and transportation surfaces to a common physical boundary. Our mesh approximates those boundaries. [OGC CityGML terrain intersections](https://docs.ogc.org/is/20-010/20-010.html) · [TUM transportation and terrain guide](https://tum-gis.github.io/road2citygml3/guideline/guideline.html)

Three iterations exposed a tradeoff between recovering steps and opening gaps below other objects.

1. Subdivide twice and move the ground toward the finer survey. Both an unrestricted version and a version permitting only lowering cleared 22 of 26 western stair probes. Each introduced one ordinary-road gap larger than 30 cm.
2. Limit lowering to observed ground and 8 cm below the emitted walking surface. On the fitted campus, 84 buried stair samples fell to 33 and six bridge samples fell to five. One road sample and two stair samples acquired a gap above 30 cm. No additional gap crossed 50 cm.
3. For each moving terrain triangle, intersect the projected geometry with the actual upward triangles of the mapped route materials. Limit lowering using the greatest pre-existing clearance over their intersection, with a 1 mm numerical margin below 30 cm. Protect the shared vertices of every affected triangle. This candidate recovers fewer treads but prevented all new 30 cm gap crossings in both cities. Terrain data must support every movement.

Each candidate preserves existing horizontal positions, step counts, route meshes and the 1:1 coordinate frame. The 8 cm and 30 cm values are modeling thresholds. Current route meshes merge materials, so a concrete wall or another concrete path can conservatively limit the adjustment. An absence of vertical intersections at the sampled locations does not establish real-world tread placement, accessibility, or Roblox collision behavior.

## Results

| Full fitted Berkeley campus | Earlier mesh | Guarded mesh |
| --- | ---: | ---: |
| Centerline stair samples below terrain, out of 860 | 84 | 65 |
| Stairways with a buried centerline | 71 | 54 |
| Centerline bridge samples below terrain, out of 122 | 6 | 6 |
| Offset stair samples below terrain, out of 3,340 | 330 | 266 |
| Offset bridge samples below terrain, out of 522 | 20 | 18 |
| Offset road or path samples below terrain, out of 78,146 | 0 | 0 |
| Offset stair samples buried more than 50 cm | 41 | 31 |
| Offset bridge samples buried more than 50 cm | 8 | 7 |
| Worst centerline stair burial | 1.581 m | 1.348 m |
| Worst centerline bridge burial | 0.912 m | 0.854 m |
| Independent terrain 90th-percentile absolute error on the common 2,823 changed-area cells | 0.360 m | 0.339 m |

The final GLB passed 19,263 historical centerline probes and 82,008 newly positioned off-center probes with zero **new** burials and zero new gaps over 30 cm. The remaining burials above are unresolved. The offset audit uses both sides of each mapped segment, at one quarter of its inferred width capped at 1 m. Stations are spaced at most 2 m apart with a 0.37 fractional bin offset, and material was present at every probe. Ground cover, vegetation and water totals matched when regraded on the complete candidate. [Independent round-trip audit](assembly-audit.json) · [Environment grade](environment.json)

The western 45% of the focus area was used for first-pass development. The eastern 45% and intervening buffer were excluded. Complete ways were assigned by extent. The contact-limited second candidate repaired 41 of 67 eastern stair samples on the previous campus mesh, then revealed off-ground gaps. Developing the third safeguard after that check exposes the eastern area; its reported Berkeley numbers are regression diagnostics. The later offset probes and Oakland data were collected after freezing the third candidate. No independent survey observations entered the geometry correction. The earlier class-2 ground returns measure local ground agreement, with uncertainty from physical changes, vegetation and survey registration. [Fitted campus results](fitted-measurements.json) · [Previous placed campus results](placed-measurements.json)

## Geographic transfer

A four-tile region around **Cleveland Cascade in Oakland** was chosen from the city's park inventory before inspecting its surveys. The campus's two survey IDs returned zero class-2 ground measurements in the selected region, even though catalog outlines intersected it. We kept the region and located different 3DEP datasets with actual returns. The construction adapter used the 2019 QL1 observations in Alameda work unit 2. The older USGS San Francisco coastal survey was reserved for checking terrain. The datasets measured 21,061 common 1 m cells including the source halo. This check uses a different city and survey pair within the Bay Area. [Oakland parks](https://www.oaklandca.gov/Community/Parks-Facilities/Parks) · [3DEP EPT coverage index](https://github.com/hobuinc/usgs-lidar/tree/master/boundaries) · [Alameda work units](https://www.fisheries.noaa.gov/inport/item/79240) · [USGS coastal lidar project report](https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/laz/geoid18/1406/supplemental/usgs2010_SanFranBay_ProjectReport.pdf)

Of 35 staircase centerline probes, burials fell from eight to six. Of 146 fresh offset staircase probes, burials fell from 27 to 25; those deeper than 50 cm fell from four to two. All 1,390 offset road probes stayed above terrain. No sampled road or stair acquired a new burial or crossed the 30 cm elevated threshold. Independent p90 ground error across 84 measured corridor cells fell from 0.294 m to 0.277 m. There were no mapped bridges in this test. These modest results include all four tiles and illustrate that automated terrain adjustment addresses only part of the geometry problem. [Oakland grade](oakland-measurements.json) · [Oakland assembled audit](oakland-audit.json)

## Asset and replay

The Berkeley candidate starts from the fitted campus with the 58-mesh South Hall. It appends private terrain geometry buffers to the GLB and retains the original materials, encoded images, normals, tangents and transforms on unrelated meshes. All 1,000 nonterrain objects matched by recursive content fingerprints. The original 166 embedded images and all 12 explicit tangent streams were preserved. Each of 66 textured terrain solids passed watertightness and winding checks and all 115 shared terrain seams matched. The compacted version uses 136,624 terrain top triangles, up from 127,424. It adds 9,200 top triangles across the entire region. Maximum audited height difference due to compaction and GLB quantization was under 0.05 mm. The largest closed tile has 6,328 triangles. The validator reported zero errors and warnings. [Verified assembly receipt](assembly.json) · [Khronos validator result](gltf-validation.json)

Use the project environment from the repository root. The two campus surveys are Alameda County and the Northern California wildfire acquisition. Use the existing cache to reproduce the historical OSM and survey bytes. The reference flight only enters the scoring stage. [Alameda LiDAR](https://www.fisheries.noaa.gov/inport/item/71712) · [Earlier Northern California LiDAR](https://www.fisheries.noaa.gov/inport/item/58957) · [OpenStreetMap steps](https://wiki.openstreetmap.org/wiki/Key:step_count)

```sh
export PYTHONPATH=.
trial=build/circulation-replay
scripts_research=research/berkeley/circulation-refinement
mkdir -p "$trial"
python "$scripts_research/evaluate.py" --build build/berkeley-fitted-terrain --patch-dir "$trial/tops" --output "$trial/measurement.json"
cmp "$trial/measurement.json" "$scripts_research/fitted-measurements.json"
python "$scripts_research/assemble.py" build/berkeley-fitted-terrain "$trial/tops" "$trial/measurement.json" "$trial/fitted-campus.glb"
python "$scripts_research/audit.py" build/berkeley-fitted-terrain "$trial/fitted-campus.glb" "$trial/tops" --output "$trial/audit.json"
cmp "$trial/audit.json" "$scripts_research/assembly-audit.json"

python "$scripts_research/build_transfer.py" --output "$trial/oakland"
python "$scripts_research/evaluate.py" --build "$trial/oakland" --patch-dir "$trial/oakland-tops" --output "$trial/oakland-measurement.json"
python "$scripts_research/assemble.py" "$trial/oakland" "$trial/oakland-tops" "$trial/oakland-measurement.json" "$trial/oakland.glb"
python "$scripts_research/audit.py" "$trial/oakland" "$trial/oakland.glb" "$trial/oakland-tops" --output "$trial/oakland-audit.json"
```

The assembled candidates are local research outputs. Roblox Studio rendering and runtime physics have not been graded. The upstream generator still emits the original terrain unless this separate refinement is run. All agent work here developed and tested shared rules. These results measure changes in geometry and the inspection queue; production agent calls or labor savings were not measured.
