# Ground-level colonnades

From the repository root, rebuild the research assembly using the project environment and cached survey inputs. The first argument names the new output folder under build. The builder uses the same upstream campus research stages as the column-capitals control.

```sh
bash research/transfer/mapped-colonnades/build.sh berkeley-gallery-floor
export PYTHONPATH=.:research/transfer/mapped-columns:research/transfer/return-roofs
python research/transfer/mapped-colonnades/grade.py build/berkeley-column-capitals build/berkeley-gallery-floor /tmp/gallery-grade.json
python research/transfer/mapped-colonnades/strip_grade.py build/berkeley-gallery-floor /tmp/gallery-strips.json
```

A straight mapped ground-level colonnade, an explicitly open side, one containing building and repeated survey support are required. The fitter estimates the floor and pier stations from the airborne survey and subtracts the walking volume from the existing shell. P101 uses a constant floor; P102 fits longitudinal elevations from returns near the path and its exposed lip. The reference flight mainly observed the lip. Fixed cameras and mesh probes establish a change in the export. They cannot verify the hidden ceiling profile, pier depth, materials or exact interior floor elevation. The west approach remains discontinuous. [Full mesh comparison](fitted-floor-grade.json) · [Source-group holdouts](strip-grade.json)

## P105 measured west approach stair

The short-flight fitting experiment had screened out returns more than 1 m above the ground mesh. Here the walking surface is about 2.4 m higher. Use the median of directly observed nearby approach heights to screen the candidate returns. For a straight mapped two-step flight, search ordered break positions, fit each horizontal level with its own median, constrain signed riser heights and require enough returns on each tread or landing. Fit exclusively to the first flight. Score the reloaded candidate and campus control at the same coordinates from the second flight. Also leave out each primary flight strip in turn.

From the project environment at the repository root:

```sh
PYTHONPATH=.:research/transfer/return-roofs python research/transfer/mapped-colonnades/approach_stairs.py build/berkeley-gallery-floor research/transfer/mapped-colonnades/approach-grade.json build/berkeley-gallery-approach research/transfer/mapped-colonnades/approach-stair-grade.json CA_AlamedaCo_3_2021 USGS_LPC_CA_NoCAL_Wildfires_B5b_2018
```

The result has risers of 16 and 15 cm. The older flight supplied five within-footprint points, including one on the middle tread. Its average absolute errors were 2.40 m on the campus export, 10.8 cm for a single fitted level, 9.0 cm for a fitted ramp and 4.8 cm for the reloaded two-riser mesh. Leaving out one primary strip at a time produced errors of 1.4 and 2.2 cm and sampled all three levels. Width is inherited from the mapped path representation. The older survey alone is sparse for verifying exact break positions. This remains an experimental assembly until the upper approach and platform edges are reproduced. [Grade](approach-stair-grade.json)

## P106–108 surface surrounding the west stair

Sample compact neighborhoods on a 40 cm grid around each selected flight. Keep connected groups of low-spread returns near the measured stair elevations. P106 quantizes cell heights into 2.5 cm steps. P107 interpolates each corner from compatible neighboring cells. P108 additionally fills short gaps surrounded in two dimensions by cells supporting a common plane. Clip out the mapped stair footprint. The 14 m search radius bounds the experiment and does not define a physical platform perimeter.

```sh
PYTHONPATH=.:research/transfer/return-roofs python research/transfer/mapped-colonnades/landing_surface.py build/berkeley-gallery-floor build/berkeley-gallery-approach research/transfer/mapped-colonnades/approach-stair-grade.json build/berkeley-gallery-filled-landing research/transfer/mapped-colonnades/filled-landing-grade.json CA_AlamedaCo_3_2021 USGS_LPC_CA_NoCAL_Wildfires_B5b_2018 --smooth --fill
```

P108 recovers 198.98 m². It covers 596 of 817 older last returns within the evaluation elevation band and search area outside the stair footprint. At the same 596 points the new elevation error averages 0.081 m against 2.364 m for the existing pavement or ground. A separate check without any elevation-band screening found 574 older classified ground returns within the reconstructed footprint. Their mean absolute error was 0.082 m. The older observations may overlap across the two checks. The fixed street camera still reveals unsupported edges and gaps under the covered approach. The bottom of each experimental cell is a 14 cm modeling extrusion. It provides no measurement of platform thickness or edge construction. The mesh is a research overlay and has not been added to the tile exporter. [Raw cells](landing-grade.json) · [Smoothed edges](smooth-landing-grade.json) · [Bounded interpolation](filled-landing-grade.json)

## P109 two-flight landing fusion

Use the P108 command with a fresh output, grade destination and `--fusion 0`, then repeat with folds 1 and 2. Each fold withholds every third 1.2 m spatial block (diagonal checker pattern) in the older flight, including its points used for vertical alignment. In each training split, the median older-to-newer offset at coincident surfaces was +0.08 m. The extender requires local older points surrounding the proposed cell, a shallow planar fit with low residuals and connection to the existing landing. It can reach into areas occluded in the newer flight.

Across the three folds, 76 distinct withheld returns landed on newly reconstructed cells. Weighted mean absolute errors were 7.55 cm to the raw older elevations and 0.97 cm after applying the training-derived offset. These folds reuse one physical location and survey pair. The `--fusion -1` mesh is a full-data preview; its training-point errors are not validation. The added 24.96 m² brought the recovered surface to 223.94 m². The west connector gained support at 14 of 38 centerline probes spaced 10 cm apart. The other connector is outside this local patch. A fixed camera still shows holes near the stair. [Fold 0](fusion-0.json) · [Fold 1](fusion-1.json) · [Fold 2](fusion-2.json) · [Connector probes](fusion-connectors.json)
