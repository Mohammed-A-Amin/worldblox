# Can raw 3D laser returns improve a tree crown at fixed cost?

**A fixed 10% widening matched the directional fit on Berkeley's independent radial measurement.** The directional method improved the upper surface slightly and did a little better at reproducing asymmetry; the raw data did not justify its added complexity across regions. Keep the existing generator while the reference can grade only one Oakland crown. [Initial protocol](protocol.md) · [Prespecified placebo after the first trial](control-protocol.md) · [Every Berkeley crown](berkeley-control.json) · [Oakland coverage and errors](oakland-control.json)

| Region | Scored crowns / independent radial observations | Existing | Fixed widening | Three height layers | Three layers × eight directions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berkeley west | 46 / 579 | 1.342 m | 1.191 m | 1.188 m | 1.186 m |
| Berkeley east | 110 / 1,192 | 1.196 m | 1.059 m | 1.062 m | 1.063 m |
| Berkeley including central buffer | 172 / 1,926 | 1.248 m | 1.105 m | 1.106 m | 1.107 m |
| Oakland | 1 / 6 | 2.613 m | 2.280 m | 2.280 m | 2.292 m |

The metric is mean absolute horizontal radius error, averaged equally over eligible crowns. It compares triangulated horizontal extents with a cell-balanced outer-return percentile in an independent capture. On 158 Berkeley crowns with enough angular measurements to subtract the mean size discrepancy separately per height layer, absolute error after that subtraction was 0.409 m for existing, 0.408 m for fixed widening and 0.400 m for directional. Mean upper-surface errors on common independent cells were 1.958, 1.960 and 1.926 m. The directional method covered 4,703 of 5,913 eligible elevated older-raster sites, versus 4,533 existing and 4,732 fixed. On the one measured Oakland crown, directional moved the upper surface error from 2.144 to 2.261 m. [Initial three-way Berkeley run](berkeley.json) · [Initial Oakland run](oakland.json)

### Measurement and physical geometry

Source geometry came from the existing E11 compiled models, with 257 full footprints in Berkeley and 12 in Oakland. Every crown has the same 80 triangles. Each region keeps all original trunks, center anchors, vertical coordinates and a horizontal clearance envelope. The directional candidate estimates independent radii from the construction flight at 25%, 50% and 75% of crown height, around eight directions at each height. It interpolates these measured changes across the existing mesh vertices. The height-layer candidate uses a common scaling per layer. The fixed-widening comparison uses the maximum permitted outward scale at every layer without consulting any tree-specific points. All methods have the same constraints. [Source E11 geometry](../crown-fitting/README.md) · [Implementation](evaluate.py) · [Airborne crown-envelope study](https://doi.org/10.1080/01431161.2013.817715) · [Sliced laser crown geometry](https://doi.org/10.3390/rs11060623)

We verified and decoded overlapping raw 3DEP LAZ nodes separately for each flight. For Berkeley, 825 construction and 141 earlier nodes supplied 1,535,817 and 56,918 raw neighborhood returns. Oakland supplied 25,062 and 447. In both locations all eligible returns were **unclassified returns from pulses with multiple returns**. The criteria also permit labeled vegetation returns; none appeared inside the selected evidence. Sources and compressed input snapshot hashes are recorded. Points are attributed to the nearest fixed center within 1.5 crown radii. This cannot establish biological tree ownership or whether an unseen location is empty. Crowns grow, move in wind and overlap. [Raw extraction](returns.py) · [Construction capture](https://www.fisheries.noaa.gov/inport/item/71712) · [Earlier Berkeley survey](https://www.fisheries.noaa.gov/inport/item/58957) · [Oakland survey pair](../../transfer/oakland-roofs/README.md)

The grader registers height on nearby stable ground, uses a distinct flight and rotates the evaluation directions by 22.5°. A sector needs five returns distributed across at least three horizontal cells. A crown needs four supported sectors; 84 Berkeley crowns failed that test and one lacked ground registration. Only 1/12 Oakland crowns qualified. Existing/constant/directional mean signed radius errors were −1.165/−0.988/−1.006 m in Berkeley. The inferred models are conservative by design relative to this outer-return measurement. Limiting neighbors, unchanged map clearance and orbital sensing all affect that comparison. These returns provide no independent leaf, branch or species truth. The secondary height score is derived from earlier upper returns, hence it shares its acquisition with the radial labels. All eight exported crown/trunk assemblies passed Khronos validation. [Per-asset checks](validation.json)

### Replay

Use the project Python environment with the existing E11 GLBs and the pinned raw survey cache. The grader reads the evaluation point file only after writing three or four complete candidate GLBs. The first comparison is nested in the placebo run. Cross-checks against an analytic box measured horizontal ray exits and confirmed that duplicated points in one cell cannot create multi-cell support.

```sh
export PYTHONPATH=.
study=research/berkeley/crown-volume
for region in berkeley oakland; do
    python "$study/returns.py" "$region" --output "build/crown-volume/$region"
    python "$study/evaluate.py" "$region" --folder "build/crown-volume/$region" --report "$study/$region-control.json"
done
node "$study/validate.cjs" build/crown-volume "$study" /tmp/worldblox-tools/node_modules/gltf-validator
```
