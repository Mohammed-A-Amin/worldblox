# Can two airborne surveys distinguish a roof edge from a real eave?

**The raw points locate a roof boundary considerably better than a mapped outline on eastern Berkeley. They did not establish an outward roof overhang on any tested edge.** The generation decision is to keep the current eave geometry. The signed edge estimate is suitable for testing roof-outline placement. Reconstructing an overhang requires a separate exterior wall position. [Frozen decision and measurement protocol](protocol.md) · [Every Berkeley edge](berkeley.json) · [Oakland transfer](oakland.json)

| Selection | Independent edges / parents | Mapped outline, 0 m offset | Blanket +0.45 m apron | Estimated from construction flight, 0 m fallback | Improved / worsened by >0.25 m versus mapped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berkeley west | 73 / 50 | 0.784 m | 0.723 m | 0.437 m | 33 / 6 |
| Berkeley east | 61 / 44 | 0.691 m | 0.755 m | 0.314 m | 31 / 3 |
| Berkeley, including buffer | 159 / 114 | 0.733 m | 0.716 m | 0.376 m | 75 / 11 |
| Oakland | 9 / 8 | 0.681 m | 0.775 m | 0.444 m | 3 / 1 |

These are equal-edge mean absolute discrepancies in the horizontal position of an observed roof-to-ground transition. The reference samples are from a separate flight, with station windows shifted halfway along the edge. West, east and the intervening buffer use complete mapped-parent extents. The 95% interval for the estimated change versus zero offset, resampling whole parents equally, was −0.51 to −0.29 m in eastern Berkeley and −0.48 to +0.14 m in Oakland. A sensitivity check keeping the older flight's stations aligned with construction stations yielded campus-wide estimated error of 0.366 m on 153 edges and 0.411 m on seven Oakland edges. Dates, oblique sampling, foliage, mapping accuracy and differing point densities limit interpretation. [Comparative grade and resampling](grade.py)

### Which buildings and which observations?

The rule considered complete, single-polygon, single-feature ordinary parents, excluding the two previously researched campus landmarks, standalone roof shelters and selection-boundary fragments. It selected at most the two longest isolated straight edges at least 16 m long per parent. It rejected sides where another mapped building enters a ±3 m strip or where the putative interior band cuts outside the building. This produced 284 edges on 164 Berkeley parents and 19 edges on 14 Oakland parents. The raw point extractions verified compressed node hashes. They contained 5,211,769 construction and 200,204 older Berkeley point assignments. Oakland's totals were 75,423 and 5,504. In each nonoverlapping 3 m station, interior and exterior first-return height bands, direct class-2 ground and horizontal coverage constrain a signed change point at 0.25 m resolution. The construction flight supported 173/284 Berkeley and 10/19 Oakland edges; both flights supported 138 and 8 respectively. Missing construction measurements kept the zero-offset prediction and still entered the reference score where measurable. [Selection and extraction](points.py) · [Band-based roof contour research](https://www.mdpi.com/2072-4292/16/1/190) · [Airborne roof outline uncertainty](https://www.mdpi.com/2072-4292/11/14/1727) · [Mapped building conventions](https://wiki.openstreetmap.org/wiki/Key:building)

We also looked for a repeatable narrow lateral cluster of intermediate-height returns spanning multiple heights in at least three longitudinal stations. In Berkeley 62 primary and 14 independent edge profiles supported this potential wall plane, with just **three** edges supported in both flights. Their roof-minus-wall widths across the two acquisitions were 0.159/0.349 m, 0.092/0.308 m and 0.053/0.586 m. No case met the registered 0.35 m minimum in both epochs. Oakland had three primary and zero independent wall-plane profiles. The evidence does not establish which mapped lines follow walls, roof edges or offsets introduced by georegistration. No physical apron or extension was emitted. The published 2.5D Roofer model has vertical-wall assumptions that also preclude ordinary overhangs. [Berkeley per-edge records](berkeley.json) · [Native Roofer model assumptions](https://innovation.3dbag.nl/roofer/reconstruct_params.html)

### Replay

Use the workspace Python environment and the original frozen 3DEP raw and OSM inputs. Berkeley uses Alameda work unit 3 and the Northern California wildfire survey; Oakland uses the distinct work unit 2 and the 2010 San Francisco coastal survey. Raw point crops are cached under build; the grader verifies their hashes, seals the construction predictions and then reads the older crop. A separate synthetic sanity check recovered a 0.50 m roof offset and a distinct 0.01 m wall-plane offset and abstained on a strip without ground returns. The accuracy results above come from the two real survey comparisons. This is a diagnostic trial on exterior geometry and it adds zero site overrides and zero paid calls. [California work units](https://www.fisheries.noaa.gov/inport/item/79240) · [Earlier Berkeley source](https://www.fisheries.noaa.gov/inport/item/58957) · [Earlier Oakland source](https://www.fisheries.noaa.gov/inport/item/50115)

```sh
export PYTHONPATH=.
study=research/berkeley/eave-edges
for region in berkeley oakland; do
    python "$study/points.py" "$region" --output "build/eave-edges/$region"
    python "$study/grade.py" --folder "build/eave-edges/$region" --report "$study/$region.json"
done
```

### G03 · Roof-only geometry from measured boundary strips

One source rule cut the horizontal outline error from **0.670 to 0.267 m in eastern Berkeley**. Each of the three previews has the same interior line, construction stations, fitted roof planes and triangle budget. For the outer line, the mapped control uses zero offset, the fixed alternative adds 0.45 m everywhere, and the measured method uses the signed construction-flight roof break from G01. This estimate can move the boundary inward or outward. A station becomes a physical roof patch only if its local break agrees with the proposed measured boundary within 0.50 m, the source contains nearby elevated returns and a robust roof plane fits. Thus this experiment measures reconstruction where the source supports a strip. Even the mapped control receives this availability filter. It is a controlled choice of roof boundary and does not compare against every building in the shipped campus. [Frozen design](preview-protocol.md) · [Physical mesh construction and audits](preview.py) · [Independent evaluator](preview_grade.py)

| Region | Independent stations with all three outlines / stations with an observed contour | Edges / parents scored | Mapped mean error | Fixed mean error | Measured mean error | Edges improved / harmed by >0.25 m, measured vs mapped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Berkeley west | 363 / 642 | 60 / 46 | 0.724 m | 0.733 m | 0.303 m | 31 / 4 |
| Berkeley east | 229 / 413 | 62 / 48 | 0.670 m | 0.741 m | 0.267 m | 34 / 1 |
| Berkeley, including buffer | 711 / 1,228 | 147 / 113 | 0.700 m | 0.727 m | 0.303 m | 76 / 7 |
| Oakland transfer | 42 / 56 | 10 / 8 | 0.692 m | 0.701 m | 0.398 m | 4 / 1 |

Each edge receives equal weight after averaging its independently measured station errors. The older flight tests longitudinal windows offset by 1.5 m. Thresholded win/loss counts exclude a 0.1 mm numerical tolerance. Across all 284 selected Berkeley and 19 Oakland edges the physical preview could emit at least one supported patch on 161 and 10 edges respectively. The Oakland result demonstrates transfer across two acquisition work units, with only eight independently scored parents. [Every Berkeley result and geometry hashes](berkeley-preview.json) · [Every Oakland result and geometry hashes](oakland-preview.json)

**Measured roof height and coverage.** Earlier-flight roof returns are grouped into 0.5 m plan cells in each shifted station. The height check requires observed exterior ground in both flights and at most 0.75 m difference between the local ground estimates. That difference registers the earlier heights to the construction flight. Of 18,606 interior Berkeley test cells, the mapped preview covered 10,023 and the measured preview covered 10,667, with 650 gained and six lost. On 10,017 cells all three cover, mapped/measured mean absolute top error was 0.1126/0.1127 m. The new interior coverage had p90 error 0.448 m, compared with 0.180 m on common interior. In the 0.20–0.75 m band inside the earlier outline, the measured preview gained 738 and lost 75. Its p90 on the gained cells was 0.439 m. Among 16,884 exterior ground cells the mapped, fixed and measured variants placed geometry over 500, 1,118 and 72. Oakland common interior error was 0.064 m for all three. The measured variant gained 34 and lost zero interior cells, but p90 on 25 newly covered near-outline cells reached 0.845 m. Oakland mapped and measured previews each covered 16 of 393 exterior ground cells. These figures distinguish additional surface from accurately observed height; gaps and epoch differences remain. [Campus measurements](berkeley-preview.json) · [Oakland measurements](oakland-preview.json)

**Junctions and extent.** Each Berkeley file contains 1,684 upward-facing triangles from 842 source stations. The reopened index buffers verify 547 within-edge joins share exactly the same two 3D vertices. Forty-four excessive height jumps have an approximately 0.20 m break. Cross-edge projected overlap on the same parent was zero. Only 13 of the 29 selected neighboring-edge pairs had both stubs. The ends of those stubs are 5.73–31.53 m apart, median 12.08 m, reflecting source extents and abstentions. Oakland had 86 triangles, 29 welded joins and no adjacent pair with two observed stubs. Neither geometry claims physical corners, walls or soffits. The renderable meshes are physical preview surfaces, exposed in the regional local east/up/south frame with survey heights. Whole perimeter replacement remains open pending direct evidence at corners and a safe interface to full roof topology. The six GLBs passed Khronos validation with zero warnings and errors. [Berkeley GLB validation](berkeley-preview-validation.json) · [Oakland GLB validation](oakland-preview-validation.json)

**Cross-section sensitivity.** The exact centerline used initially coincides with many ends of 3 m construction patches. A float32 GLB vertex can land a few micrometres to either side of that line, so the exact intersection sometimes cut partway across a strip. This made even the fixed mapped geometry appear metres short at some endpoints. After observing that numerical issue we intersected the same serialized triangles with a 2 mm-wide flat-ended section. The largest difference between any measured physical offset and its intended construction offset was 0.064 mm campus-wide, and deliberate 0.20 m gaps remain detectable. The zero-width method on the same immutable assets had 608 Berkeley and 37 Oakland common stations. It also favored the measured outline, but its absolute scores were contaminated by endpoint rounding. Both versions and the synthetic reproducer are available. There was no change to a generator rule or geometry in response to evaluation. [Berkeley exact-line result](berkeley-preview-exact-line.json) · [Oakland exact-line result](oakland-preview-exact-line.json) · [Regression tests](test_preview.py)

Run after the G01/G02 extraction. The construction command verifies the construction crop and freezes three GLB hashes before the separate grading command reads the older flight. Source-only inputs are identical for the Berkeley and Oakland rule. The GLBs remain under the build directory.

```sh
export PYTHONPATH=.
study=research/berkeley/eave-edges
for region in berkeley oakland; do
    source_dir="build/eave-edges/$region"
    preview_dir="$source_dir/roof-preview"
    python "$study/preview.py" "$source_dir" "$preview_dir"
    python "$study/preview_grade.py" "$source_dir" "$preview_dir" "$study/$region-preview.json"
    python "$study/preview_grade.py" "$source_dir" "$preview_dir" "$preview_dir/exact-line.json" --exact-line
    node research/berkeley/route-profile-trials/validate.cjs "$preview_dir" /tmp/worldblox-tools/node_modules/gltf-validator "$study/$region-preview-validation.json"
done
python -m pytest -q "$study/test_preview.py"
```

### G04 · What can enter a complete building shell?

**The measured height of the roof surface just inside the perimeter can improve the whole building mesh. Moving the footprint or its walls still needs more evidence.** We used the complete conservative campus as the control, including original textures, supplementary door meshes and the existing roof geometry. The rule considered all 164 ordinary parents from the buffered G01 selection. It intersected strictly interior vertices of their existing roofs with the construction-only G03 patches. It adjusted 1,183 distinct vertices on 114 buildings by at most 0.40 m, leaving the other 50 on the original geometry. The same rule ran in western and eastern Berkeley and the intervening buffer with zero building-specific overrides. [Frozen policy](shell-protocol.md) · [Construction script](shell_trial.py) · [Complete site results](berkeley-shell.json)

| Independent check | Common sites | Sites whose physical height changed | Original → candidate mean absolute error, all common | Original → candidate mean absolute error, physically changed | Changed sites improved / harmed by over 5 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berkeley, earlier raw returns near the roof outline | 19,942 | 8,538 | 0.400 → 0.369 m | 0.345 → 0.271 m | 4,430 / 873 |
| Eastern Berkeley raw returns | 7,282 | 2,864 | 0.434 → 0.403 m | 0.366 → 0.288 m | 1,606 / 231 |
| Berkeley, screened whole-roof survey lattice | 29,186 | 745 | 0.8242 → 0.8230 m | 0.496 → 0.446 m | 315 / 105 |
| Eastern Berkeley whole-roof lattice | 8,892 | 248 | 0.5109 → 0.5101 m | 0.725 → 0.699 m | 92 / 50 |

The first two rows use cell-balanced, locally ground-registered 2018 raw returns from the same physical roof band as G03. Of 22,647 eligible campus cells, the complete meshes covered 19,942 with identical coverage. The whole-roof lattice uses the existing interior and near-infrared vegetation mask, so most of its locations lie outside the altered band. The baseline reproduced the original independent site's count and p90 error for each scored feature. On earlier raw sites where a physical difference could be observed, 63 of 103 parents improved by more than 5 cm in mean absolute error, and one worsened by more than 5 cm. The whole-roof changed-site comparison had 43 of 107 parents improve and four worsen. The two samples use the same held-out acquisition. They represent different views of the evidence, not two independent replications. [Paired evaluator](shell_grade.py) · [Per-parent metrics and survey hashes](berkeley-shell.json)

**Can the roof edge move horizontally?** Of 284 construction profiles, 173 had a roof line, 62 had a candidate wall plane and 60 had both. Twenty-five had them within 0.25 m of one another and at least 0.35 m off the map. The original G01 profiles were trimmed by 2 m at each end, so we reread the underlying LAZ. We extracted up to 2.5 m along both the proposed side and the adjoining side, at both endpoints. Those 100 legs contained 164,552 construction-point assignments and 5,520 earlier-flight assignments. Only 17 legs had a construction-supported wall/roof joint and returns near the corner. The closest any side got was three of its four required legs. The older flight supported one leg, and no individual leg met the repeatability requirement in both acquisitions. This measures the limitation of this protocol and acquisition pair. Other views or a denser wall survey could establish corners that remain unresolved here. The actual original and candidate closed-shell outlines consequently had identical 0.791 m equal-edge mean error on 1,228 earlier stations across 220 edges. An open strip from G03 and a complete shell in G04 have different support and cannot share the same horizontal-accuracy claim. [Expanded corner protocol](shell-corners-protocol.md) · [Untrimmed LAZ extraction and tests](shell_corners.py) · [All 100 legs](berkeley-shell-corners.json)

**Physical integrity.** In the reopened GLB all 164 ordinary shells remained watertight, consistently wound and positive-volume after matching exact position duplicates at texture seams. Across the trial 118,094 wall or bottom render vertices kept their original XYZ. All triangle indices, horizontal coordinates, materials, images and UVs were preserved. Among 1,066 mesh resources only the 114 selected shells changed their position and normal streams. The original 82,319,916 binary bytes are intact at the beginning of the candidate buffer. The experimental asset passes Khronos validation. This supports transferring **interior roof height** when the scanner supports it. Physical wall relocation and cross-region replication of the complete-shell height rule are still open. [Candidate validator](berkeley-shell-validation.json) · [Shell audit](berkeley-shell.json)

The ignored physical GLB is at `build/eave-edges/berkeley/shell-trial/candidate.glb`, SHA-256 `972fe2e0d68da41fefd997baac05018de522efc408ea75df1f48090f47db94e3`. The original is `build/berkeley-campus-conservative/campus.glb`, SHA-256 `e0bfae03b8174dd365825ef256c2f9ec1586fbb3f637ed4bdce7127afa3c0266`. Run the following after G03. The two grading commands consume frozen construction products.

```sh
export PYTHONPATH=.
study=research/berkeley/eave-edges
out=build/eave-edges/berkeley/shell-trial
python "$study/shell_trial.py"
python "$study/shell_grade.py"
python "$study/shell_corners.py"
node research/berkeley/route-profile-trials/validate.cjs "$out" /tmp/worldblox-tools/node_modules/gltf-validator "$study/berkeley-shell-validation.json"
python -m pytest -q "$study/test_shell_trial.py" "$study/test_preview.py"
```

### G05 · The same complete-shell rule in Oakland

**Retain the rule for the height of well-observed roof strips.** It improved the independently measured surface on two disjoint grids without a site-specific correction. Comparing unchanged vertices across the whole roof shows how localized the effect is. Oakland supplies only five buildings with changed, independently sampled geometry. This test does not establish performance across cities with other acquisition types. [Frozen transfer protocol](transfer-protocol.md) · [Two exact runs, costs and source hashes](shell-transfer.json) · [Every Oakland parent](oakland-shell.json)

| Region and measure | Observed / hit / physically changed | Mean height error on hit sites, original → candidate | Mean height error on changed sites | Changed sites improved / harmed >5 cm | Adverse change, p95 / max across changed sites |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berkeley perimeter raw cells | 22,647 / 19,942 / 8,538 | 0.400 → 0.369 m | 0.345 → 0.271 m | 4,430 / 873 | 0.093 / 0.400 m |
| Oakland perimeter raw cells | 728 / 633 / 183 | 0.402 → 0.384 m | 0.198 → 0.137 m | 104 / 3 | 0.018 / 0.161 m |
| Berkeley screened whole-roof sites | 29,186 / 29,186 / 745 | 0.8242 → 0.8230 m | 0.496 → 0.446 m | 315 / 105 | 0.129 / 0.400 m |
| Oakland screened whole-roof sites | 725 / 725 / 13 | 0.4575 → 0.4566 m | 0.138 → 0.089 m | 5 / 0 | 0.003 / 0.007 m |

The original and candidate covered exactly the same sites in both regions. Adverse change means the increase in absolute error at a paired observation, with zero assigned to a gain. The p95 column is a percentile of that adverse change. Two Oakland raw sites worsened by over 10 cm, none over 25 cm. Berkeley recorded 376 raw sites exceeding 10 cm of harm and 56 exceeding 25 cm. Equal weight per affected Oakland parent gives −0.047 m mean change in raw near-edge error; the descriptive 95% parent-bootstrap interval is −0.072 to −0.021 m across five parents. On Oakland's whole-roof lattice only 13 physical observations changed, and the p90 error across all 725 sites stayed at 1.138 m. Its independent outline error stayed at 0.830 m at 56 stations on 15 edges. [Adverse distributions, extreme parents and intervals](shell-transfer.json)

| Region | Eligible / edited parents | Distinct roof vertices edited | Preserved wall or bottom render vertices | Construction CPU seconds across two runs | Paired evaluation CPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berkeley | 164 / 114 | 1,183 | 118,094 | 3.50 / 3.57 | 4.76 / 4.61 |
| Oakland | 14 / 5 | 30 | 4,222 | 0.127 / 0.156 | 0.141 / 0.137 |

CPU time covers fitting the G03 patches from cached raw point strips and updating the complete existing scene. Paired evaluation includes reopening the GLBs and auditing geometry. Reconstructing Oakland's original control review took an additional 0.096/0.087 CPU seconds; Berkeley already had its control review. Downloading surveys, extracting the strips and constructing the original scene are outside these timings. The Berkeley input used its conservative full-campus shell assembly. Oakland used the existing complete 36-feature four-tile scene. The two exact reruns reproduced both regions' G03 assets, complete candidate GLBs, construction manifests and paired evaluation output. All 164 and 14 test shells remained closed. Both runs of the new Oakland GLB passed Khronos validation. [Per-phase wall/CPU timings and fingerprints](shell-transfer.json) · [Oakland validator](oakland-shell-validation.json)

The 2021 Alameda work unit 2 supplied Oakland roof geometry. The independent 2010 coastal survey supplied its grade. The default global loader does not automatically choose this cached regional pair. For evaluation we used the B21 Oakland source adapter, which verifies the map, raw-node, raster, assembly and imagery hashes, then ran the project's original per-building grader and the same G04 ray tests. Oakland geometry construction used the G03 flight and the exact G04 update program. Running the transfer code twice requires no network with those original inputs present. [Oakland acquisition adapter](../../transfer/oakland-roofs/replay.py) · [Replay program](shell_transfer.py) · [Earlier coastal program](https://www.fisheries.noaa.gov/inport/item/50115)

```sh
export PYTHONPATH=.
study=research/berkeley/eave-edges
python "$study/shell_transfer.py"
node research/berkeley/route-profile-trials/validate.cjs build/eave-edges/oakland/g05/1 /tmp/worldblox-tools/node_modules/gltf-validator "$study/oakland-shell-validation.json"
python -m pytest -q "$study/test_preview.py" "$study/test_shell_trial.py"
```

### G06 · Combined campus for Studio

The opt-in, tile-consistent Berkeley result is `build/berkeley-walking-survey-v4/campus.glb` (56,562,352 bytes). Import it using the same scale convention as the source release. The asset uses the `walking-survey-v3` compiler building and canopy set. The separately placed detailed South Hall landmark belongs to another assembly. The outstanding visual check is a local Studio inspection. [Combined asset receipt](combined-berkeley.json) · [Opt-in compiler adapter](compile_shell_patches.py)

The adapter takes the actual v3 assembly `ee8fb66c…` and the frozen construction-flight G03 patch, applies the exact G04/G05 shell rule once, then copies the changed position and normal streams to the corresponding 48 owner tiles. Across all 66 tiles it reopens each asset to compare triangle indices, XYZ positions, coordinate transforms and recursive mesh/material/image/UV fingerprints with the assembled output. It preserves the original roof-fit, generation-policy, canopy and terrain source records. The new source and independent grade are recorded separately under `roof-edge/` in the output. The build keeps all 400 mapped building features, 1,030 mesh nodes, 1,539,314 triangles and the original measured canopy. It alters 1,183 roof vertices on 114 shells. All other 916 mesh resources, all 124 material and 124 image resources and every wall/underbody vertex of the 164 eligible shells are preserved. Both the old and new build have zero topology defects and match on all 115 terrain edge checks and on paved seam areas. The assembly, all tile GLBs and the scale witness pass the Khronos validator, 68 files with no errors or warnings. [Physical checks on v3 and v4](combined-berkeley.json)

On the reopened v4 assembly the 8,538 physically changed near-perimeter roof observations had mean error 0.271 m versus v3's 0.345 m; 4,430 improved and 873 worsened by over 5 cm. On all 29,186 screened whole-roof sites the means were 0.8230 m versus 0.8242 m. These grades confirm that combining the rule with the compiler canopy and roof fitting retained the measured effect. The v4 SHA-256 is `44b62cd53f903087c248d196bf275774c26262d7bf737c2213b08b027a2ac2f8`. [Independent grade and source fingerprints](combined-berkeley.json)

```sh
export PYTHONPATH=.
study=research/berkeley/eave-edges
python "$study/compile_shell_patches.py" build/berkeley-walking-survey-v3 build/berkeley-walking-survey-v4 \
  --crop build/eave-edges/berkeley --validator /tmp/worldblox-tools/node_modules/gltf-validator
python -m worldblox.verify build/berkeley-walking-survey-v4
```
