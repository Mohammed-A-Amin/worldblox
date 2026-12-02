# P177–178 · Valley Life Sciences north elevation

The previous two trials could not establish the boundaries of recessed wall bands from airborne returns. This trial tests whether a nearly frontal photograph can supply a missing elevation drawing. The 2017 source is Daniel L. Lu (dllu), [Exterior of the Valley Life Sciences Building](https://commons.wikimedia.org/wiki/File:Exterior_of_the_Valley_Life_Sciences_Building_dllu.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The photo-derived coordinates and relief are adaptations under that license. The source image checksum, changes and attribution accompany the export.

1. Select the north wall from the semicircular forecourt in the aerial image. Use a pinned, near-frontal photograph. Manually identify the search bands, landing, top ornaments, and three canopies. Inside the bands threshold image intensity and find contiguous dark openings. Exclude the tree-covered edge and three lower entry bays.
2. Use primary-survey roof ornament pitch for horizontal scale and three canopy centers for origin. Use primary landing and crest elevations for vertical scale. Against older survey canopy returns, horizontal center discrepancies were 0.29, 0.12 and 0.02 m absolute. The center canopy height discrepancy was 0.56 m. Those are landmark checks, not errors measured at window corners.
3. P177 placed ten upper panels and seven tall lower bays on the wall with positive relief. P178 measured horizontal bright edges in the lower bays and required agreement within two pixels in five of the seven bays plus support in each receiving bay. This emitted 45 physical rails. Width, depth and color are modeling assumptions. Vertical frame bars on lower bays follow the visible central division. Sealed panels preserve the original host shell. One upper bay may be a louver.
4. Reimported tile and assembly depths match at 34 probes to 0.1 mm, and emitted front heights agree with the intended shell-relative specification to 1 mm. Campus verification reloaded 1,059 meshes, 2,095,744 triangles, all 66 tiles and reported zero topology defects. Two matched 1.65 m walking views show the bays and rails clearly. The entrance, ornate masonry, and roof silhouette are still missing detail. A single frontal affine calibration leaves perspective and depth uncertainty. The research adapter needs manual landmarks and has no transfer result yet.

From the repository root, using the project Python environment, place the original in build/valley-photo/exterior.jpg and use the two preprocessed facade strips from the preceding trials. Use a new output directory for each package.

```sh
python research/transfer/front-photo/valley.py build/valley-photo/exterior.jpg build/facade-strips/valley research/transfer/front-photo/valley.json
PYTHONPATH=. python research/transfer/front-photo/package.py build/berkeley-campus-wall-colors build/berkeley-campus-valley-bays research/transfer/front-photo/valley.json build/facade-strips/valley-0-19.npz
blender -b -P research/berkeley/walking-detail/render.py -- build/berkeley-campus-wall-colors build/berkeley-campus-valley-bays
```

## P179–181 · North entrance from the forecourt

P179 used the three photo anchors as search windows in the 2021 Alameda LiDAR. Across three canopies, 554 returns supplied width, front edge and top. Of 29 older returns selected near those tops, 25 fell inside the reconstructed outlines. Their per-canopy median absolute top errors were 8–9 cm. The older observations are sparse and selected in a height window. Fascia thickness and color are estimated.

P180 extracted elevation profiles from the 2021 returns in a 26 m × 15 m rectangle. A piecewise constant fit along the direction of travel produced 13 level surfaces, including two landings. The first sidewalk render exposed two problems: a floating base and a tread width that collapsed at an isolated noisy sample. P181 seated the solids below local exported terrain and allowed one missing 25 cm lateral sample when tracing a consistent tread. The photo-derived jambs and transoms supply three sealed door assemblies. Thresholds follow the top landing. Grille detail, stone ornament, approach rails and side cheek walls remain unresolved.

[Export grade](approach-grade.json) compares the highest upward-facing exterior geometry below the canopy at the older survey's profile locations. Cells overlap and are correlated. Median absolute error on all 337 paired stair cells fell from 1.464 m to 0.100 m, p90 from 2.700 m to 0.190 m. The 292 forecourt cells beyond the last riser were unchanged. Both exports cover all cells. The 66-tile candidate passed the standard verifier and both fixed cameras rendered in Blender. The package is a research candidate with a manually registered elevation.

To reproduce after P178, run the following from the project root:

```sh
r=research/transfer/front-photo
base=build/berkeley-campus-wall-colors
candidate=build/berkeley-campus-valley-entries
strip=build/facade-strips/valley-0-19.npz
profile=build/valley-photo/stair-profiles.json
export PYTHONPATH=.
python "$r/landing_profile.py" "$base" "$strip" "$r/valley.json" "$profile" CA_AlamedaCo_3_2021 USGS_LPC_CA_NoCAL_Wildfires_B5b_2018
python "$r/package.py" "$base" "$candidate" "$r/valley.json" "$strip" --canopy-reference build/facade-strips/valley-1-19.npz --stair-profiles "$profile"
python "$r/grade_approach.py" build/berkeley-campus-valley-bays "$candidate" "$strip" "$r/valley.json" "$profile" "$r/approach-grade.json"
blender -b -P research/berkeley/walking-detail/render.py -- build/berkeley-campus-valley-bays "$candidate"
```

## P182–185 · Transfer to mapped campus flights

Test population: all 79 tagged and directed stairways in the existing two-survey transfer cache. That cache had previously excluded returns farther than 1 m from terrain. This experiment does not cover unmapped flights, stairs hidden under trees, or the general population of campus paths. No street photographs or agent edits were used. Construction used the newer returns, while the older survey was reserved for scoring.

- P182 applied the same unconstrained level segmentation used at Valley, then screened for adequate coverage, agreement with the tagged rise count, plausible directed rises and an approach mismatch within 20 cm. Only one flight survived. Its 44 older returns improved from 21.4 to 9.5 cm mean absolute error on isolated tread meshes. [Unconstrained results](transfer-free.json)
- P183 used 7.5 cm longitudinal bins and fitted the tagged number of levels while allowing each tread a different run. Ten flights passed. Mean absolute error on their 211 older returns fell from 12.2 to 9.5 cm on the isolated meshes. Five flights improved and five regressed. These figures alone cannot establish integrated campus quality. [Count-constrained results](transfer-counted.json)
- P184 replaced the complete brick components on the only flight selected by both methods. A sidewalk render showed grass protruding through the new treads. Actual campus error fell to 14.0 cm, against the isolated 9.25 cm. An additive overlay would have produced 22.0 cm.
- P185 carved the portion occupied by those treads out of the intersecting landscape solids. The full assembly matched the isolated 9.25 cm on all 44 reference returns. The camera confirms that grass no longer covers the lower steps. The source terrain height raster still describes the previous terrain; the pocket exists in the delivered GLB solids. Thin stair undersides and adjacent ground support need checking. The package passed the 66-tile verifier. Unmatched paved boundary area increased from 0.08328 to 0.08685 m². Keep this as a transfer experiment until the tile-border discrepancy and remaining transfer regressions have been addressed.

Reproduce with PYTHONPATH=. and the project Python from the repository root:

```sh
r=research/transfer/front-photo
base=build/berkeley-campus-valley-entries
python "$r/stair_transfer.py" "$base" .cache/flight-transfer build/stair-transfer-valley
python "$r/stair_transfer.py" "$base" .cache/flight-transfer build/stair-transfer-counted --counted
python "$r/package_stair_transfer.py" "$base" build/stair-transfer-counted build/berkeley-campus-transferred-stair
python "$r/package_stair_transfer.py" "$base" build/stair-transfer-counted build/berkeley-campus-transferred-pocket-v2 --pocket
blender -b -P research/berkeley/walking-detail/render.py -- "$base" build/berkeley-campus-transferred-pocket-v2
```

## P186–188 · Local terrain cuts and supported stair solids

The extra unmatched area in P185 was confined to the south asphalt border of tile r01_c03 (0.003574 m² symmetric difference). The measured flight sits inside the tile. P186 limited boolean differences to intersecting connected components, retained unrelated solids and restored original vertex positions when boolean coordinates moved less than 0.1 mm. The full verification reported 0.0832787 m² unmatched paved area, equal to the pre-trial campus, and retained P185's 9.25 cm walking-height MAE on the 44 older returns.

P187 sampled a 5 × 5 grid inset from the edges of each of 32 treads. A thin slab left 125 of 800 probes more than 5 cm above generated ground, with a maximum air gap of 39 cm. Each tread base now extends below the minimum sampled terrain and below the preceding tread top. P188 models this section as a single closed extrusion to avoid overlapping riser faces. The same 800 reopened GLB locations showed zero positive air gaps, zero top-height change at the probes, and zero landscape incursions greater than 1 cm. The section follows the measured walking surface; the hidden foundation remains an approximation. The final campus reloads 66 tiles with clean topology. Two cameras compare the base and candidate at pedestrian eye height. The terrain height raster and physics behavior in Roblox Studio were not validated as stair collision geometry.

[Before support](support-local-stair.json) · [Extended individual treads](support-seated-transfer.json) · [Continuous flight](support-solid-transfer.json)

```sh
r=research/transfer/front-photo
base=build/berkeley-campus-valley-entries
out=build/berkeley-campus-supported-flight
export PYTHONPATH=.
python "$r/package_stair_transfer.py" "$base" build/stair-transfer-counted "$out" --pocket --localized --supported --continuous
python "$r/stair_support.py" "$out" build/stair-transfer-counted
blender -b -P research/berkeley/walking-detail/render.py -- "$base" "$out"
```

## P189–191 · Seat existing handrail posts on delivered stair surfaces

P189 identified 841 post-shaped tubes inside exactly one mapped, rail-tagged stair footprint across the frozen campus. It sampled the center and perimeter vertices of each bottom cap against exported paving of the stair's tagged material. On 723 caps the sampled elevations had less than 2.5 cm spread. Three of these posts ended 2.7–19.1 cm above their support on the transferred flight. P190 also accepted two internally flat levels separated by 7.5–26 cm, as occurs where a cap straddles a riser. This classified another 92 post bases. Across both cases, 22 posts on 17 flights extended to 2.5 cm below the lowest sampled paving height. At a riser, contact with the upper tread may already have existed. This count describes full-base support. The largest prior lower-side gap was 33.4 cm. The other 26 detected posts lacked classified support. Other metalwork, ambiguous or untagged flights, and posts of other dimensions were outside the audit.

The readback independently rediscovered the posts from the new GLB. It confirmed the target embedment and preserved top elevation within 0.1 mm on all 22. All 66 tiles reloaded with zero topology defects. The previous 800 tread probes retained zero positive air gap and zero landscape incursions above 1 cm. Both fixed cameras rendered. The walking-height result concerns the stairs; post-to-paving attachment is a check of geometric consistency.

P191 tested whether airborne returns resolve the handrail height on w224673580. The OSM tag confirms presence only. In a 20 cm wide corridor following the modeled axis, 215 usable returns from 2021 and eight from 2018 yielded zero within 40 cm vertically of the grip. Both 40 cm lateral controls were also empty at grip height. These observations do not establish the real handrail's side, design or height. The existing horizontal layout and grip height remain procedural estimates.

[Post-by-post measurements](rail-contacts.json) · [Two-survey counts](rail-observability.json)

```sh
r=research/transfer/front-photo
base=build/berkeley-campus-supported-flight
out=build/berkeley-campus-rail-contacts
export PYTHONPATH=.
python "$r/rail_contacts.py" "$base" "$out" --include-risers
python "$r/rail_observability.py" "$out" w224673580 "$r/rail-observability.json"
python "$r/stair_support.py" "$out" build/stair-transfer-counted
blender -b -P research/berkeley/walking-detail/render.py -- "$base" "$out"
```

## P192–195 · Repeated ornament on the registered north elevation

P192 screened all ten lower openings for diagonal lattices using two directional peaks in the spectrum of a contrast-normalized crop. A per-opening test found two real grilles, missed the reflective right transom and mistook one ordinary window for a grille. P193 used the strongest two-direction exemplar and tested translated neighboring patches against it. Alignment used the middle rows; the end rows were scored separately. The two receiving transoms scored 0.59 and 0.60 correlation on their reserved rows. The other seven openings failed the repetition test. The exemplar's self-correlation supplies no validation. Clipping both phase-aligned line families to the previously registered panels produced 85 straight 3D bars. Two camera renders and readback of the 85 bar centers checked the first package.

P194 searched the nine spaces between adjacent openings for recurring vertical grooves, finding shafts in seven. A separate band of rows reproduced the horizontal groove pattern with correlations of 0.94–0.99. The two weaker right-side spaces were omitted. P194's walking view showed the grooved sections ending in mid-wall. P195 followed contrast against the adjacent dark glazing above and below the grooves, adding simplified smooth end sections. This recovered different base elevations where the two longer piers flank the central door. The final addition has 3,244 triangles; the whole 66-tile export passed verification. It does not establish ornament depth, stone color, or the carved shape of the capitals. One photograph supplies both fit and image-space checks. No independent second facade or camera validates transfer. The registration, search rows and approximate motif size were set for this elevation.

[Feature fits and panel classifications](ornament-grade.json). The original photo and the licensing for its derived geometry are credited at the start of this document and in sources.json.

```sh
r=research/transfer/front-photo
photo=build/valley-photo/exterior.jpg
fits=build/valley-photo/grilles.json
base=build/berkeley-campus-rail-contacts
out=build/berkeley-campus-entry-piers
export PYTHONPATH=.
python "$r/grille.py" "$photo" "$r/valley.json" "$fits"
python "$r/package_grilles.py" "$base" "$r/valley.json" "$fits" build/facade-strips/valley-0-19.npz build/berkeley-campus-valley-entries/cameras.json "$out" --photo "$photo"
blender -b -P research/berkeley/walking-detail/render.py -- "$base" "$out"
```

## P196–203 · Roof silhouette and transfer beyond Valley

P196 found a run of 29 compact surveyed crowns over 61 m of the north wall. Fifteen unobstructed sky silhouettes supplied a median frontal profile. The count extends beyond the visible part of the photograph using repeated survey returns. Elliptical cross-sections and finish are priors. Four older high returns supplied limited independent validation. The initial sidewalk render barely showed the crowns because the original roof projected in front of them. P197 cut the outer ledge to its primary-survey level. Against 185 older samples within the ledge window, mean height error fell from 24.0 to 15.7 cm. The lower level improved, while the upper-level subset regressed. P198's additional raised cap averaged 17.0 cm and was set aside. The Valley package used for transfer is build/berkeley-campus-crest-ledge.

P199 searched 231 cached wall strips, excluding the duplicate wider Valley extraction. A sliding height and outward-depth band searched for at least six compact regularly spaced clusters with substantially more high returns at the centers than between them. The strongest accepted run per wall was scored on the older flight. Seven walls qualified: three at Valley and all four at Evans. Evans wall 0 had older hits at eight of eight candidates and zero hits at its seven intervening midpoints. The other Evans walls had hits at three or four centers. The scan requires precomputed wall coordinates but no photo or manually selected absolute elevation. A sparse or negative result does not demonstrate absence of geometry. [All candidates](crest-transfer.json)

P200 placed 25 survey-fitted boxes across Evans Hall. Comparing only the small return windows around the boxes improved three walls; the fourth regressed. A fixed walking view showed that the underlying roof silhouette was still jagged. P201 measured the top plane in closely spaced longitudinal bins and reconstructed a continuous outline on wall 0. Its narrow two-level cut missed the outer lip; older error rose from 0.52 to 1.14 m. P202 widened the high-return band and recovered intermediate ledge heights where the survey supported them. This reduced the same wall's older error to 0.32 m. An intermediate chain applying the narrow variant to the other three walls was also run; it regressed on wall 3 and was discarded.

P203 applied the layered version to all four faces and regraded the final GLB against the unmodified Evans shell. Across a common vertical window extending from 4.75 m below the detected top to 0.6 m above it, 1,423 paired older wall samples improved from 1.117 to 0.747 m mean absolute error. Fifteen additional intersections appeared. All four mean errors improved. The 90th percentile worsened on two walls, and 130 paired samples worsened by more than 25 cm. Vertical rays measure the top visible surface and can include returns below an overhang. Scores do not validate individual windows or materials. Intermediate shelf width, fit bandwidths, and support thickness remain procedural assumptions. Two pedestrian cameras rendered from the final 66-tile package. Fixed views still show broad blank wall panels. The general scan transfers; the choice of flat ledges and this envelope fitter still needs evaluation on another building.

[Final four-wall measurements](evans-final-roof-grade.json). Reproduce from the project root using the project Python and PYTHONPATH=.:

```sh
r=research/transfer/front-photo
python "$r/roof_crest.py" build/berkeley-campus-entry-piers build/valley-photo/exterior.jpg "$r/valley.json" build/facade-strips/valley build/berkeley-campus-crest
python "$r/parapet_edge.py" build/berkeley-campus-crest build/facade-strips/valley build/berkeley-campus-crest-ledge
python "$r/crest_transfer.py" build/facade-strips "$r/crest-transfer.json"
base=build/berkeley-campus-crest-ledge
python "$r/package_crest_transfer.py" "$base" "$r/crest-transfer.json" build/facade-strips evans r6411209 build/berkeley-campus-evans-crest
camera=build/berkeley-campus-evans-crest/cameras.json
for wall in 0 1 2 3; do
  out="build/evans-layered-reproduction-$wall"
  python "$r/crest_envelope.py" "$base" "$r/crest-transfer.json" build/facade-strips/evans r6411209 "$wall" "$camera" "$out" --layered
  base="$out"
done
python "$r/grade_crest_transfer.py" build/berkeley-campus-crest-ledge "$base" build/facade-strips/evans r6411209 "$r/evans-final-roof-grade.json"
blender -b -P research/berkeley/walking-detail/render.py -- build/berkeley-campus-crest-ledge "$base"
```

### P204–208 • Evans south window reconstruction

The initial continuous wall-depth fits had mixed transfer. One face lacked older returns, one worsened from 1.529 to 1.533 m and the south improved from 1.210 to 1.026 m on its sampled subset. For the window experiment we started from the four-face roof-edge export and registered [Gabriel Classon's May 2022 tower photograph](https://commons.wikimedia.org/wiki/File:Evans_Hall_from_Sather_Tower_(52081220749).jpg), used under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Original image SHA-1 is ca823929af40c8be9c31240b5fc69c48ae7d63bc.

Fourteen manually located survey-matched roof tips and two traced vertical edges constrain registration. Four held-out roof tips reproject within 0.44–1.84 pixels at 820 px image width. Ground-level vertical registration has no independent control. The detector rectifies five wall bays at their surveyed depths, finds repeated horizontal and vertical edges, and requires local support for each opening. A first pass proposed 77 rectangles including overlaps. Repeated jambs yielded 65 openings. Fitting jamb spacing on the clearer middle floors yielded 82. The export cuts the host wall and seats pane, frame and mullion geometry. Window depths are construction priors.

Replay from the archived roof-edge campus and the original image:

```sh
python research/transfer/front-photo/evans_windows.py build/evans-photo/tower.jpg research/transfer/front-photo/crest-transfer.json build/facade-strips/evans build/evans-photo-v2
PYTHONPATH=. python research/transfer/front-photo/package_evans_windows.py build/berkeley-campus-evans-all-levels-3 build/evans-photo-v2/windows.json build/facade-strips/evans build/berkeley-campus-evans-south-windows
```

On 270 paired older-survey samples the original, 65-opening and 82-opening versions scored 1.178, 0.936 and 0.890 m mean absolute south wall-depth error. The final 90th percentile fell from 2.175 to 1.991 m. The older flight was consulted across iterations. These scores evaluate the combined backing surface and window geometry. Individual window dimensions, exact glass depth, unobserved floors and automatic registration on new buildings remain unverified.

### P209–211 • Transfer from the south elevation to the west

On the west face, the tower photo gave only 5.3–7.3 source pixels per metre in the least-resolved direction across seven bays. The detector accepted zero openings. On the south it reproduced all 82 previous window records exactly (37.0–39.7 pixels/m). This resolution measurement uses the smaller singular value of the local projection Jacobian. It does not measure occlusion.

Inspected eight alternative Commons photographs and selected [Evans hall 2.jpg by Mizzlbrd](https://commons.wikimedia.org/wiki/File:Evans_hall_2.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), original SHA-1 e0c42c9a7d534d73f91a313423a98f3a5e9d6221. Registered the lawn exposure to eight west roof tips using six for fitting, two for testing, two vertical guides and EXIF priors. The two test tips reprojected within 0.75 and 0.94 pixels at 820 px image width. Local worst-direction resolution was 26.1–29.7 source pixels/m. The detector proposed 112 openings. Cross-bay storey-height agreement removed two false top-floor rectangles visible on blank wall. Frame sections, glass depth and colors are estimated. The retained 110 rectangles are candidates, not a count of all real windows.

Replay after fetching the credited original:

```sh
python research/transfer/front-photo/evans_windows.py build/evans-west-photo/candidate-5.jpg research/transfer/front-photo/crest-transfer.json build/facade-strips/evans build/evans-west-lawn --wall 2 --lawn
PYTHONPATH=. python research/transfer/front-photo/package_evans_windows.py build/berkeley-campus-evans-south-windows build/evans-west-lawn/windows.json build/facade-strips/evans build/berkeley-campus-evans-two-views
```

220 pane/frame depth probes passed after GLB readback. The complete export reloaded 1,063 meshes in 66 tiles. On 1,075 paired older-survey samples, west wall-depth MAE fell from 0.575 to 0.436 m and p90 from 1.939 to 1.390 m. Two fixed walking-camera renders show missing windows, alternating surface colors, blocky upper relief and an unfinished ground floor. This is an incremental exterior candidate. Studio inspection and independent street-height window measurements remain open. Both buildings' lighting/material treatment and registration transfer to other buildings still need work.

### P212–214 • Recovering missed openings from the same exposure

The first same-column template pass added seven windows to the 110-opening version, but reused an erroneous horizontal span in the centre bay. Inspection of the rectified photograph showed a glazing bar had been selected as the outer edge. The paired variant widens the accepted range of measured jamb peaks and scores pairs by their spacing relative to the adjacent opening. The direct detector then found 114 windows. A separate template pass requires agreement of two other storeys at the same location. It checks the score against intermediate blank walls in that column. This added five openings. The detector uses previously generated openings as exemplars and makes no API calls.

The diagnostic hid every fifth detected opening. The template stage recovered the upper edge within 25 cm for 13 of 23. This checks recovery of known positives in the same photo, not precision on new buildings. The 112 intermediate blank regions set the acceptance threshold and are not independent test negatives. The previous and current campus GLBs were rendered at identical west-facing cameras. On the same 1,075 older wall samples, mean absolute error changed from 0.436 to 0.429 m, while the 90th percentile rose from 1.390 to 1.392 m. Primary-survey mean error fell from 0.351 to 0.341 m. All 238 pane/frame depth probes passed; the complete 66-tile research export is build/berkeley-campus-evans-paired.

```sh
python research/transfer/front-photo/evans_windows.py build/evans-west-photo/candidate-5.jpg research/transfer/front-photo/crest-transfer.json build/facade-strips/evans build/evans-west-paired --wall 2 --lawn --paired
python research/transfer/front-photo/repeated_openings.py build/evans-west-paired build/evans-west-paired-recovery
PYTHONPATH=. python research/transfer/front-photo/package_evans_windows.py build/berkeley-campus-evans-south-windows build/evans-west-paired-recovery/windows.json build/facade-strips/evans build/berkeley-campus-evans-paired
```
