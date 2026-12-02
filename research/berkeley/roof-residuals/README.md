# Improving existing roof meshes with one shared fit

A single automatic fitting rule reduced the mean per-building 90th-percentile height discrepancy on the eastern Berkeley evaluation area from **1.546 m to 1.479 m**. The comparison uses 15,062 screened probes from a different airborne survey on 116 buildings. Seventy-three buildings improved by more than 5 cm and 18 worsened by more than 5 cm. The 13 buildings above 2 m stayed above 2 m. The research candidate requires zero per-building agent edits and keeps the original triangle count. [Machine-readable measurements](results.json) · [Reopened GLB checks](verification.json)

## What runs

1. Start with the actual delivered campus GLB. Keep the original footprint, topology, wall bases, UVs and materials. Sample the construction flight at roughly one site per square metre, up to about 8,000 per footprint. Use measured elevated returns at least 1 m inside the footprint with valid imagery and NDVI below 0.28. The rule abstains on fewer than 20 hits.
2. For each source site, cast a vertical ray and find its first visible roof triangle. Its three barycentric weights express the roof height as a linear function of the triangle's vertex heights. Fit displacements to these measurements with a Huber loss (0.5 m transition), an L2 penalty anchoring the old vertices (unit damping), and three iteratively reweighted least-squares solves. Clamp displacement at 1.5 m and preserve the shell's original 0.4 m clearance floor. Weld exactly coincident positions during fitting so material seams stay joined. Only the roof height is fitted. There are no IDs, regional templates, building names or earlier-flight elevations in this rule. This is a small fixed-topology adaptation of published surface fitting. [Hoppe et al., Mesh Optimization](https://hhoppe.com/proj/meshopt/) · [Huber, Robust Estimation of a Location Parameter](https://doi.org/10.1214/aoms/1177703732)
3. Compare every candidate to the same earlier-flight sites as the original mesh. The building score is its p90 absolute elevation difference on 20 or more screened probes. Each building has equal weight in the regional mean. The development area and evaluation area use the existing buffered west/east split. South Hall's specialist asset remains in the GLB and is excluded from this test. The comparison covers 399 automatic building features. The benchmark has previously been inspected. [Earlier routing experiment and geographic split](../refinement-routing/README.md) · [2021 construction survey](https://www.fisheries.noaa.gov/inport/item/71712) · [2018–19 comparison survey](https://www.fisheries.noaa.gov/inport/item/58957)

| Group | Measured buildings | Earlier-flight sites | Mean per-building p90 before → after | Buildings above 2 m before → after |
| --- | ---: | ---: | --- | --- |
| West development | 116 | 19,556 | 1.541 → 1.479 m | 19 → 17 |
| East evaluation | 116 | 15,062 | 1.546 → 1.479 m | 13 → 13 |
| Geographic buffer, reported separately | 43 | 8,021 | 1.867 → 1.822 m | 9 → 7 |

The eastern mean difference is −6.7 cm. A descriptive bootstrap resampling eight 2×2-tile blocks (10,000 replicates) gave a 95% interval from −9.9 to −4.9 cm. These are neighboring campus blocks. The interval measures within-campus variation and cannot establish accuracy in a different city. Occluded roofs and the 124 buildings with sparse or unavailable independent probes still need their evidence status shown.

## Which cases merit agent time

The construction flight also supplies a cheap signal for a queue. Compare each *original* mesh to the construction flight, then rank with the arithmetic mean of that error percentile and the existing roof-relief percentile. Learn the percentile scales in the west. If fewer than 20 source samples qualify, use relief alone. With the same 45/179 eastern review budget, the combined ranking found 12 of 13 old-flight discrepancies and the relief ranking found 11. The combined queue included 14 with inadequate independent labels, compared with four for relief. In a retrospective look at rank positions, inspecting the first 23 combined entries reached 11 known discrepancies, compared with 40 entries on relief alone. Those counts describe prioritization, without a measured per-agent repair time. Construction residual alone tied the combined signal on western detections (17/19 at 42 inspections), and found 11/13 in the east. The full scorecards preserve all three choices.

**Check the reference date before asking an agent to repair a roof.** Roofer's documented Dutch default flags a change when absolute height differs by more than 1.2 m across at least half the footprint. We applied those published cutoffs to Berkeley's earlier and later surface rasters, with ground registration, vegetation screening and at least 20 paired observations covering half the footprint lattice. Missing returns and vegetation cannot vote for a change. If registration or support is inadequate, the verifier records that outcome. This adaptation uses the upper-surface estimator available in our own rasters, while Roofer's native implementation compares max-height rasters. Inputs to the date screen come entirely from the surveys. No mesh residual enters its decision. This is a reference-quality check in the evaluation stage. [Roofer v1.0.0 settings](https://github.com/3DBAG/roofer/blob/v1.0.0/include/roofer/misc/select_pointcloud.hpp) · [Roofer's footprint change calculation](https://github.com/3DBAG/roofer/blob/v1.0.0/src/extra/misc/PointcloudRasteriser.cpp) · [Nationwide reconstruction quality assessment](https://isprs-archives.copernicus.org/articles/XLVI-4-W4-2021/17/2021/)

Of 399 features, **six** warranted a date review, **276** showed no majority conflict, and **117** lacked the required ground registration or paired coverage. The six represent five physical sites. The two flagged eastern features are exactly the cases missed by the original roof-relief queue. On all 116 adequately sampled eastern buildings the raw scores above still apply. On the 114 adequately sampled eastern buildings without majority conflict, the mean p90 fell from **1.386 to 1.312 m**, with 11 above 2 m both before and after.

| Flagged location | Footprint sites differing >1.2 m | Independent evidence |
| --- | ---: | --- |
| The Durant, 2631 Durant Ave | 76/100 | The builder records completion in May 2020, between the flights. The 76 comparable sites rose by a median 15.80 m. At the original 21 elevated grading sites the earlier-flight model discrepancy was 18.62 m p90 and the model-to-construction-flight discrepancy was 0.96 m p90. The older flight cannot grade the completed building. [Builder's project record](https://jsbuilders.com/the-durant/) |
| The Standard, 2580 Bancroft Way | 296/347 | Its developer records a 2021 build at this address. The 2018–19 flight predates the finished building. [Developer's record](https://www.landmarkproperties.com/property/the-standard-at-berkeley/) |
| Residence Inn, 2121 Center St, two mapped parts | 45/53 and 46/69 | The City records a December 2021 opening. There were only one and three eligible earlier elevated roof probes, respectively. Opening date alone cannot establish exact construction stage on the 2021 capture. [City annual report](https://berkeleyca.gov/sites/default/files/documents/annual-comprehensive-financial-report-fy2023.pdf) |
| The Gateway | 669/1,111 | UC Berkeley documents the predecessor's 2019 demolition and the new building's September 2022 groundbreaking. **Both airborne surveys predate construction of the current Gateway.** The current mapped polygon, a bare-site flight and a predecessor flight describe different objects. Independent current geometry is required here. [Demolition record](https://capitalstrategies.berkeley.edu/tolman-hall-demolition) · [UC construction timeline](https://cdss.berkeley.edu/news/cdss-celebrates-major-milestone-new-gateway-building-construction) |
| Mapped property at 2811–2815 Channing Way | 27/37 | The paired surveys differ by a median 2.57 m, while the modeled roof's p90 discrepancy to the construction flight is 0.17 m on those 27 sites. This establishes source disagreement. The cause remains unverified. |

As comparison cases, the detector counted 48/824 sites at Doe Memorial Library, 12/406 on Wheeler Hall's main footprint, and 44/588 at Hearst Memorial Mining Building. Hearst Mining still has a raw p90 discrepancy above 2 m despite passing the date screen. Localized remodels, small dormers, stable shared survey biases and unobserved roof surfaces can escape a majority test. With one flight, region transfers should report unavailable date comparison. A plausible mesh or good fit to its construction input cannot prove current physical accuracy.

## Is there a newer airborne survey for Berkeley?

A catalog check on November 30, 2026 returned 15 National Map matches in the campus rectangle. The API provided 13 downloadable tiles, from 2006, 2018–19 or 2021, and withheld two records lacking download URLs. The 2023 San Francisco survey's published EPT point extent lies outside the grid. The 2025 Bay-Delta survey has 16,256 published tile polygons. Zero intersect Berkeley's grid, and the nearest tile polygon is 2.20 km away. This check covers these public catalogs. Other municipal, university or commercial data may exist. A more recent publication year on an old acquisition does not supply an updated roof. [Spatial check and product titles](recent-surveys.json) · [USGS product query](https://tnmaccess.nationalmap.gov/api/v1/products?datasets=Lidar%20Point%20Cloud%20%28LPC%29&bbox=-122.267,37.8681,-122.2492,37.8754&max=100&outputFormat=JSON) · [NOAA 2023 record](https://www.fisheries.noaa.gov/inport/item/73386/full-list) · [NOAA 2025 Bay-Delta point-cloud index](https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/laz/geoid18/14673/index.html)

## Reproduce

From the Worldblox repository root, use the project's Python environment and pinned Berkeley inputs. The candidate assembly is a separate output under the ignored build directory. Each changed shell receives new position and normal accessors in the copied GLB. Other meshes, attributes, textures and the original binary payload are preserved. The research writer retains superseded accessors in this comparison asset, increasing its size. Measure before promoting the fitter to the compiler.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python research/berkeley/roof-residuals/evaluate.py \
  --output /tmp/worldblox-roof-fit.json \
  --assembly-output build/roof-residuals/reproduced.glb
cmp /tmp/worldblox-roof-fit.json research/berkeley/roof-residuals/results.json
python research/berkeley/roof-residuals/verify_assembly.py \
  --candidate build/roof-residuals/reproduced.glb \
  --results /tmp/worldblox-roof-fit.json \
  --output /tmp/worldblox-roof-fit-verification.json
cmp /tmp/worldblox-roof-fit-verification.json research/berkeley/roof-residuals/verification.json
python research/berkeley/roof-residuals/check_recent_surveys.py \
  --output /tmp/worldblox-recent-surveys.json
```

The independent verifier reopened the 1,066-node candidate, found all 355 adjusted shells closed and outward-facing with at least 0.40 m roof-to-floor clearance, and reproduced the candidate scores exactly at 43,477 earlier-flight sites across 399 automatic features including sparse cases. This experiment exercised geometry and data integrity. No Studio visual assessment or fresh outside-Berkeley flight was included.
