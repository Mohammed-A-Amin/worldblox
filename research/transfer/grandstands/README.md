# Outdoor seating tiers

P113 selects full mapped grandstand or bleacher footprints with a single exported shell. In 8 × 5 m footprint-aligned sections, the fitter samples the median elevation every 5 cm across the stand. It searches for repeated rises and tread depths, accepts a stepped profile only when its median error improves over a linear fit on the construction flight, and clips geometry to the footprint. Boolean operations replace the selected shell sections. P114 fits a shared local incline within each tread using spatially balanced median residuals. The other campus nodes retain their names. The modified stands receive a neutral diagnostic material.

From the repository root with the project Python environment:

```sh
PYTHONPATH=.:research/transfer/return-roofs python research/transfer/grandstands/trial.py build/berkeley-gallery-floor build/berkeley-grandstand-sloped research/transfer/grandstands/tread-grade.json CA_AlamedaCo_3_2021 USGS_LPC_CA_NoCAL_Wildfires_B5b_2018 --tilt
```

Omit the final flag and use separate output paths to reproduce P113. Grade the reloaded assembly against older last returns inside the modified polygons, including high returns from clutter and other structures. The smooth comparator uses the same row pitch and rise with its discontinuities removed. Each building is scored separately. The four P114 host solids passed a volume check before export. The two largest outputs exceed 10,000 faces each. Preview integration does not establish tile packaging, Roblox collision or independent seat dimensions.

| Mapped way | Modified sections | Older points | Existing shell MAE | Flat tiers MAE | Inclined tiers MAE | Smooth slope MAE |
|---|---:|---:|---:|---:|---:|---:|
| w1068362916 | 2 | 233 | 1.362 m | 0.233 m | 0.228 m | 0.233 m |
| w109189907 | 4 | 484 | 5.685 m | 0.232 m | 0.190 m | 0.224 m |
| w109189909 | 72 | 8,161 | 0.652 m | 0.168 m | 0.166 m | 0.167 m |
| w109189912 | 57 | 7,549 | 0.112 m | 0.110 m | 0.115 m | 0.084 m |

Walking views show repeated physical risers, gaps in coverage between independently fitted sections, and abrupt joins with unchanged shell geometry. The black control image on w109189907 places the fixed camera within the old shell. The trial reconstructs the surfaces supporting rows; individual chairs, aisle interruptions and railings have not been recovered. [Flat tiers](grade.json) · [Inclined tiers](tread-grade.json)

## P115–117 construction-only selection and tile packaging

P115 fits tiers on the largest available point-source group, tests other groups within each section and requires a 5 cm median improvement over the existing shell plus a win over a continuous rake. P116 also tested alternating two-metre bands to rescue repeatable tiers with gross shell error and made identical selections. P117 allows a smooth plane if those tier tests fail but both spatial holdouts independently show at least 50 cm improvement and median errors below 20 cm. The older flight stays out of the selector. It has been used to evaluate previous experiments on these same stands, so these results do not constitute a blind geographic transfer test.

| Stand | Tier sections | Smooth sections | Existing sections retained | Older-flight MAE before | P117 MAE |
|---|---:|---:|---:|---:|---:|
| w1068362916 | 2 | 0 | 0 | 1.362 m | 0.228 m |
| w109189907 | 2 | 2 | 0 | 5.685 m | 0.121 m |
| w109189909 | 31 | 1 | 40 | 0.652 m | 0.168 m |
| w109189912 | 22 | 0 | 35 | 0.112 m | 0.117 m |

The denominator includes all 16,427 previously scored points, including points on retained sections. The point-weighted MAE fell from 0.562 m to 0.144 m. The fourth stand regressed by about 5 mm; the selector does not establish which physical details are correct there. P117 still lacks aisle and rail reconstruction. [Strip selection](gated-grade.json) · [Spatial holdouts](spatial-grade.json) · [Smooth fallback](bank-grade.json)

```sh
PYTHONPATH=.:research/transfer/return-roofs python research/transfer/grandstands/trial.py build/berkeley-gallery-floor build/berkeley-grandstand-banks research/transfer/grandstands/bank-grade.json CA_AlamedaCo_3_2021 USGS_LPC_CA_NoCAL_Wildfires_B5b_2018 --tilt --gate --spatial --banks
PYTHONPATH=.:research/berkeley/wall-observability python research/transfer/grandstands/package.py build/berkeley-gallery-floor build/berkeley-grandstand-banks research/transfer/grandstands/bank-grade.json build/berkeley-grandstand-bank-tiles
```

The packager keeps original node names, transforms and nearest original vertex colors. It replaces the four meshes in three owner tiles and the assembled scene. Verification reopened all 66 tiles, matched their geometry to the assembly and reported zero topology defects. An additional readback matched each changed face index to the graded preview and placed corresponding vertices within 0.008 mm per coordinate. Roblox Studio collision and rendering remain unverified.

## P118–119 curved rows

P118 screens full theatre, stadium, bleacher and grandstand footprints larger than 500 m². The circle fitter uses sampled outline positions and requires arc support over at least 1.6 radians. In each candidate annular sector, both angular halves must yield a repeated radial tread fit with compatible pitch. P119 adds an estimated local tilt within each row. The older flight supplies no construction points. Each result measures only the sections that were rebuilt.

| Site | Sections | Older returns | Original MAE | Flat tiers | Inclined tiers | Smooth radial slope |
|---|---:|---:|---:|---:|---:|---:|
| Hearst Greek Theatre | 44 | 7,581 | 1.831 m | 0.151 m | 0.141 m | 0.113 m |
| Stadium bowl | 72 | 24,374 | 0.748 m | 0.134 m | 0.122 m | 0.117 m |

The fixed walking views show curved rows and abrupt sector ends. The smooth comparator performed best on raw older-flight height error. Section-wise recovery is incomplete, particularly at aisle intersections and where the original shell intersects a new section. The control is the full 66-tile campus containing P117 straight stands. [Flat radial trial](radial-grade.json) · [Inclined radial trial](radial-tilt-grade.json)

```sh
PYTHONPATH=.:research/transfer/return-roofs python research/transfer/grandstands/radial_trial.py build/berkeley-grandstand-bank-tiles build/berkeley-radial-tilt research/transfer/grandstands/radial-tilt-grade.json CA_AlamedaCo_3_2021 USGS_LPC_CA_NoCAL_Wildfires_B5b_2018 --tilt
```

## P120 split-surface verification

The two trial meshes exceeded the existing per-mesh triangle limit. An initial single-precision manifold split passed the existing topology, bounds and tile checks but moved the top intersection by over 1 mm at 764 surveyed positions. P120 splits using double-precision vertices and a distinct face identifier for each input triangle, preserving the individual source triangles during the operation. Children keep the original transform, owner, palette and scene-tree attachment. On the resulting assembly, all 134,914 probe positions across the two entire mapped footprints agree with the trial within 0.023 mm. This verifies packaging fidelity at the sampled positions. [Initial split](radial-packed-grade.json) · [Corrected split](radial-exact-grade.json)

```sh
PYTHONPATH=.:research/berkeley/wall-observability python research/transfer/grandstands/package.py build/berkeley-grandstand-bank-tiles build/berkeley-radial-tilt research/transfer/grandstands/radial-tilt-grade.json build/berkeley-radial-exact-tiles --radial
PYTHONPATH=.:research/transfer/return-roofs python research/transfer/grandstands/packed_grade.py build/berkeley-radial-exact-tiles build/berkeley-radial-tilt research/transfer/grandstands/radial-tilt-grade.json research/transfer/grandstands/radial-exact-grade.json USGS_LPC_CA_NoCAL_Wildfires_B5b_2018
```

## P121–123 terrain interference

P121 casts rays into the assembled camera view and compares other campus surfaces with the bowl geometry at older-flight last returns. The Greek Theatre foreground included textured ground meeting or crossing the seating rows. The primary geometry alone therefore did not describe all visible surfaces. A coarse screen grid traces meshes within the venue neighborhood; its labels for distant background pixels are incomplete. [Source mesh audit](occlusion-grade.json)

P122 lowers terrain under the observed sector footprints, retaining the original horizontal positions, texture coordinates and triangle indices. Ground posts target the local fifth percentile of seating height minus 8 cm, capped at a 2 m lowering. The correction also affects terrain between posts. At the stadium it removed all 2,008 sampled terrain protrusions over 4 cm; at the theatre it left three of 263. The fixed camera shows the green slivers disappearing. The change also affected 866 sampled upper-surface positions elsewhere inside the two venues. At the theatre, the combined seat/terrain mean error on fitted sectors worsened by 1.7 mm. [Sector results](subgrade-grade.json) · [Full footprint and exterior readback](subgrade-readback.json)

P123 confines a changed post's entire adjacent mesh neighborhood to the fitted sector region. Relative to the prior package it reduced stadium protrusions from 2,008 to 659 and theatre protrusions from 263 to 162. The independent height MAE fell from 13.29 to 12.51 cm at the stadium and rose from 13.92 to 14.01 cm at the theatre. No sampled upper-surface height changed elsewhere inside either venue or in the surrounding 5 m band. Both packages passed the tile verifier. The composed grade measures seating and terrain, excluding overhead vegetation, railings and other unrelated objects. The small theatre regression, remaining protrusions and unfinished seating joins remain open. [Confined trial](confined-grade.json) · [Reopened campus measurements](confined-readback.json)

After regenerating the P119 sectors with the radial trial script, reproduce the confined pass with:

```sh
PYTHONPATH=.:research/transfer/return-roofs:research/berkeley/roof-residuals python research/transfer/grandstands/subgrade.py build/berkeley-radial-exact-tiles build/berkeley-radial-footprints/seating-sectors.json build/berkeley-seating-confined research/transfer/grandstands/confined-grade.json USGS_LPC_CA_NoCAL_Wildfires_B5b_2018 --confine
```
