# Can a shared generator recover an unseen side of a building?

The existing ETH3D courtyard reconstruction left a gray wing blank. This study tests camera selection, wall geometry and facade relief separately. A box in a photograph is scored in image coordinates. Its wall-plane error is measured in metres. For surface depth the grader samples the actual exported triangles, including their gaps. [Benchmark photographs, poses and laser files](https://www.eth3d.net/datasets) · [Survey coordinates and co-visibility filtering](https://www.eth3d.net/documentation)

## Three photographs per construction packet

**F31.** Freeze the selection before reading the additional images. The original packet, the three spatially nearest eligible cameras and the packet maximizing shared target rays each matched **zero of eight** on each of two test photographs. They did reconstruct 14, one and 12 windows elsewhere. Nineteen of 75 proxy samples appeared with useful triangulation angles in a reference and one peer of the visibility-selected packet. Zero appeared with both peers. This tests the difference between a camera's field of view and actual evidence for the intended wall. [Preregistration](protocol.md) · [Selected cameras](selection.json) · [Every result](results.json)

**F33.** Let any source camera propose an unused window and test separate wall planes. The extension still matched zero bays on the new wing. On the two original camera groups it raised repeated observations from 47 to **56 of 67**, while marked solid-wall overlap rose from 789 to **2,668 square pixels** and in-scope unmatched predictions rose from one to two. The dominant-plane-only control produced the same observation counts. Retain the original solver as a control. [Method](planes-protocol.md) · [All additions and grades](planes-results.json)

**F34.** Reuse a close, calibrated photograph as an anchor, with the same two peer construction images. Switch the anchor and held-out views in separate folds. This also produced zero windows. To inspect why, the evaluator independently fitted a wall to 23 laser-supported masonry stations in photo 0308 and projected the eight manually marked bays into the source photos. At the original 0.42 box-overlap gate, the baseline had zero bays supported by two source cameras, nearest had zero, the pose-coverage packet had three, and the on-target packet had **six**. This is a conditional opportunity count allowing arbitrary pairings, including some partially visible envelopes. The physical solver still produced an empty result. The first anchor had zero and one usable triangulated sparse feature with its two peers. [Registration](anchor-protocol.md) · [Fold results](anchor-results.json) · [All reference projections](observability-results.json)

## Put the wall in the right place

**F35.** Fit a Manhattan wall direction to construction-only features, search for two possible orthogonal walls, and estimate one offset jointly from several one-to-one window tracks. Once placed, fit each rectangle so its projection agrees with the observed boxes. This added four matched window observations across 16 in the two gray-wing folds. It also added four unmatched proposals in the scored areas. A separate laser station put the matched rectangles **2.43–2.75 m** from their actual wall. Requiring texture corroboration made the policy abstain on both folds. The geometric-only method is unsuitable as a source of metric aperture locations here. [Method](layout-protocol.md) · [Geometry and camera grades](layout-results.json) · [Second-station wall tests](survey-courtyard-grades.json)

**F36.** Compress the first terrestrial scan into 0.5 m cells. Fit actual upright surfaces near the construction-photo proposals. Use those planes with the same one-to-one camera matching and upright rectangles. The second scanner supplies the independent wall check. On the two earlier empty views the method matched **3/8 and 2/8**, with one unmatched in-scope proposal total and zero overlap with marked solid areas. The centers of the five matched observations lay **1.4–3.5 cm** from their respective scanned masonry planes. These numbers measure depth at the visible masonry surface. The study did not independently establish the glazing depth or the full 3D coordinates of those window corners. Requiring local scanner support made no difference on these two groups. On the original nine views the methods retained 47/67. With the survey absent all six tested packets retained the exact original mesh or the original empty outcome. One construction station and one grading station share the same survey registration. [Frozen survey method](survey-protocol.md) · [Courtyard construction](survey-courtyard-seal.json) · [Physical measurements](survey-courtyard-grades.json) · [Other site's frozen construction](survey-facade-seal.json)

On the separate facade scene, the whole-frame sparse-first control matched 26 of 50 observations (20/33 and 6/17). Supplying measured wall planes and checking local support yielded **29 of 50** (22/33 and 7/17) with zero unmatched visible predictions and zero hits on 20 sampled solid-wall points. Requiring both a photo match and a median quad-perimeter distance within 10 cm of the second scanner gives 19/50 for the original and 20/50 for the local variant. The second scanner sees different surfaces from the pooled multi-station reference. The other-site photos and sparse reconstruction use six original detector passes. [Photo-only layout transfer](site-grades.json) · [Separate station and visual grades](survey-facade-grades.json)

## Build measured surface relief

**F37.** Cut a metric patch around every accepted aperture in the selected folds. Project a single scanner's returns into a local wall coordinate system. Keep repeatable depths within 20 cm forward and 60 cm backward and connect neighboring measured samples with a maximum 12 cm depth change. This generates native triangles wherever the scanner resolves the surface. The resulting surface patches are open at their unobserved edges. Every research patch is included, including incorrectly identified aperture proposals. The second scanner measures the effect on geometry and how much data the mesh leaves uncovered. [Depth, controls and data references](relief-protocol.md) · [Physical grader](grade_relief.py)

| Scene | Patches | Verified depth samples | Flat plane within 5 cm | 4 cm measured mesh within 5 cm | 4 cm triangles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Courtyard | 9 | 25,461 | 14,851 | 24,534 | 41,060 |
| Separate facade scene | 35 | 58,958 | 30,963 | 37,252 | 106,095 |

In the separate facade's second packet, the complete flat patch scored 7,667 correct sites versus 4,281 for the 4 cm surface. That fine mesh omitted many sites seen by the other scanner. Across all 35 patches, sampling the construction cloud on a 12 cm grid produced 39,823 correct sites using 13,095 triangles. The two surface grids can cover different locations. The 4 cm method reproduced depths within roughly 1–2 mm mean absolute error on the sites both surveys and the mesh could measure. The denominator excludes gaps; the table includes them. ETH3D prefilters its evaluation scans to retain points thought visible from multiple cameras, so even the single-station construction data have benchmark-dependent visibility. Some patches overlap physically. This evaluates local surface depth within one acquisition per site.

**F38.** Simplify the existing 4 cm mesh toward the triangle count of the actual 8 cm mesh. At the frozen 2 cm simplification tolerance, both the unlocked and locked-boundary versions retained the same numbers of correct 4 cm grade sites, including the same depth coverage on both scenes. Locked boundaries used 10,854 triangles instead of 41,060 on the courtyard and 32,011 instead of 106,095 on the separate facade. Unlocked used 8,884 and 30,940. Both satisfy the predeclared triangle, coverage and error criteria for these two scenes. [Per-fold physical results](surface-grades.json) This makes measured detail cheaper to draw. It cannot add evidence in a gap. [Thresholds and upstream simplifier](simplification-protocol.md)

**F39.** Keep the 4 cm measurement where supported, then try actual 8 and 12 cm surfaces in its gaps. This hierarchy increased correct depth sites from 24,534 to 24,665 in the courtyard and from 37,252 to **49,219** on the separate facade, including a gain in each of its two camera groups. On the separate facade, filling remaining holes with flat triangles brought the depth count up to 53,207 but placed an opaque face prematurely across **8,057 of 12,157** independently observed through-rays. The measured hierarchy blocked zero of those rays. A guarded flat fallback scored 50,361 correct and blocked 70. In the courtyard the corresponding premature blockage counts were 455, seven and 32. Signals from real beams can pass through transparent glass; the audit concerns premature opaque surfaces. [Frozen alternatives](fill-protocol.md) · [Surface counts by fold](surface-grades.json) · [Free-space auditor, controls and failure definitions](free-space-results.md)

**F40.** Freeze the measured hierarchy and simplify it with locked boundaries for rendering. The original simplifier produced 11 zero-area triangles on the external building. Removing those 11 produced the same physical grades. All measured surfaces and evaluated gaps are unchanged by that cleanup. The candidate is an offline study mesh; its 35 patches come from two disjoint camera groups at the same site. [Frozen choice and exporter repair](final-surface-protocol.md) · [Each mesh hash, fold, station and grader receipt](surface-grades.json)

| Independent check | Grade cells | Full flat within 5 cm | Measured hierarchy within 5 cm | Clean simplified hierarchy within 5 cm | Uncompressed / simplified triangles | Early opaque intersections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Courtyard, station 2 | 25,461 | 14,851 | 24,665 | 24,665 | 45,236 / 10,806 | 7 / 3,182 rays |
| Separate facade, station 2 | 58,958 | 30,963 | 49,219 | 49,217 | 151,139 / 34,834 | 0 / 12,157 rays |
| Separate facade, station 3 | 56,029 | 35,527 | 39,167 | 39,165 | 151,139 / 34,834 | 0 / 14,371 rays |

The third scanner supplied a fresh patch-depth and through-ray evaluation after the rule was fixed. It had participated in the earlier pooled perimeter test. The third station could grade 55,933 sites in camera group A and only 96 in group B. In group B the complete flat wall had 34 sites within 5 cm and the measured candidate had six. Of these two camera groups, only A provided qualifying through-rays to station three. On its 56,029 observed sites, the final mesh covered 39,217. Of those, 39,165 were within 5 cm. The remaining 16,812 observed sites were absent from that mesh, and 52 covered sites exceeded tolerance. Mean absolute depth error on covered sites was 2.7 mm. All three rows satisfied the registered compression thresholds. The unlocked alternative used 33,096 triangles and was within 5 cm at one more third-station site. Both variants are retained in the receipts. These results apply to exteriors with registered terrestrial coverage. The campus combines different measurements and has a separate source-coverage audit.

## Reproduce a trial

Run from the repository root in the frozen local geometry environment with `PYTHONPATH=.`. The original courtyard and separate facade source archives are indexed in their respective studies. The F31/F34 detector uses the single-pass mode from `research/transfer/eth3d-openings/detect_views.py` with the committed split JSONs; substitute `coverage` or `nearest` for F31 and `anchor-detector` for the two F34 photographs. Construction and grading are separate processes. The grading process reopens assets and checks their hashes. The full raw data and meshes remain local. [Original reconstruction and acquisition](../eth3d-openings/README.md) · [Separate scene protocol](../eth3d-facade/PROTOCOL.md)

```sh
s=research/transfer/facade-view-coverage
o=build/facade-view-coverage
g=/tmp/worldblox-env/bin/python
v=/tmp/worldblox-facade-vision/bin/python
export PYTHONPATH=. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$g" "$s/select_views.py"
for k in coverage nearest; do
  "$v" research/transfer/eth3d-openings/detect_views.py --stage construction --split "$s/$k-split.json" --output "$o/$k-boxes.json"
done
"$v" research/transfer/eth3d-openings/detect_views.py --stage construction --split "$s/anchor-detector-split.json" --output "$o/new-anchor-boxes.json"
"$g" "$s/experiment.py"
"$g" "$s/multiplane.py"
"$g" "$s/anchors.py"
"$g" "$s/observability.py"
"$g" "$s/layout.py"
"$g" "$s/site_transfer.py" seal
"$g" "$s/site_transfer.py" grade
for region in courtyard facade; do
  "$g" "$s/survey.py" "$region"
  "$g" "$s/grade_survey.py" "$region"
  "$g" "$s/relief.py" "$region"
  "$g" "$s/grade_relief.py" "$region"
  "$g" "$s/simplify.py" "$region"
  "$g" "$s/grade_relief.py" "$region" --root "$o/simplified" --compare relief4 --compare relief8
  "$g" "$s/fill.py" "$region"
  "$g" "$s/grade_relief.py" "$region" --root "$o/filled" --compare relief4 --compare relief12
  "$g" "$s/simplify.py" "$region" --hierarchy
  "$g" "$s/clean_edges.py" "$region"
  "$g" "$s/grade_relief.py" "$region" --root "$o/final-surface" --compare hierarchy
  "$g" "$s/grade_free_space.py" "$region" --root "$o/final-surface" --method full_flat --method relief4 --method hierarchy --method hierarchy_locked --method hierarchy_unlocked --method hierarchy_clean
done
"$g" "$s/grade_relief.py" facade --root "$o/final-surface" --compare hierarchy --station scan3.ply
"$g" "$s/grade_free_space.py" facade --root "$o/final-surface" --method full_flat --method relief4 --method hierarchy --method hierarchy_locked --method hierarchy_unlocked --method hierarchy_clean --station scan3.ply
"$g" "$s/surface_receipts.py" --final
```

For the optional simplifier, extract the official `meshoptimizer-1.3.0.tgz` under `build/facade-view-coverage/meshopt-tool`, leaving the original archive as `source.tgz`. The replay verifies its published SHA-512 integrity. [Official package release](https://www.npmjs.com/package/meshoptimizer/v/1.3.0)

The isolated geometry replay regenerated every final GLB and matched the original per-patch records for both scenes. The Khronos validator checked all 28 final candidate and control assets with zero errors or warnings. Correcting two aperture depths improved the separate photo/laser aperture score, while using those same edits to regenerate the relief gained 189 correct sites at station 3 and lost 52 at station 2. Keep the aperture and surface decisions independently scored. [Courtyard replay](replay-courtyard.json) · [Facade replay](replay-facade.json) · [Export validation](export-validation.json) · [Combined correction comparison](../eth3d-facade/depth-guard/composition/README.md)
