# Mapped stone columns from airborne surveys

The map identifies two stone columns and provides a closed footprint for each. A footprint can include the capital and base, which are wider than the shaft. The generator selects valid, compact stone-column polygons, reads unwithheld returns around each one from the construction flight, and estimates rectangular sections in the footprint's local orientation. It requires returns on all four sides of a section. The first version found insufficient support in disjoint 30 cm bands. P99 pools neighboring heights for sparsely observed bands, retains the observed elevations of the accepted rings, and interpolates through gaps. P100 tests a straight shaft and stepped capital when mid-shaft sections agree and two distinct upper surfaces have enough observations. Flat normals retain the visible edges of stone surfaces.

The footprint, material class and primary returns are observations. The 20 cm buried extension, fascia thickness, bevel, connections across unobserved intervals, and stone color are estimates. The rule currently accepts only rectangular profiles that fit entirely inside one export tile. Unmapped columns, round columns, cross-tile columns and sparse or oblique scans need additional methods. No eligible stone-column footprint appeared in the existing Oakland, Cambridge, Kinderdijk or Nairobi test boxes.

### Reproduce the Berkeley experiment

Use the [combined campus build recipe](../world-feature-inventory/README.md#rebuild-the-combined-campus-experiment) in the project environment with the current shared generator. Add `research/transfer/mapped-columns` to its `PYTHONPATH`. Pass `--mapped-columns --masonry-profile --output build/berkeley-column-capitals-base` to `stair_trial.py` with the P97 flags, then run the existing wall-setback stage on that base to produce `build/berkeley-column-capitals`. The earlier profile uses `--mapped-columns` alone. The research adapter requires a cached metric airborne point cloud indexed by the region. The ordinary location-only entry point does not yet discover this source globally.

```sh
export PYTHONPATH=.:research/transfer/return-roofs
python research/transfer/mapped-columns/grade.py build/berkeley-supported-sills build/berkeley-column-capitals research/transfer/mapped-columns/final-grade.json
python research/transfer/mapped-columns/strip_grade.py build/berkeley-column-capitals research/transfer/mapped-columns/final-strips.json
python -m worldblox.verify build/berkeley-column-capitals
```

The independent comparison uses 2018 returns above the bottom metre and measures point-to-surface distance to the reloaded 2021-derived mesh. Its prism control has the original mapped footprint and the same overall height. Older points predominantly observe the upper surfaces. The separate source-group test removes each of four 2021 LAS point-source IDs in turn, refits the geometry and scores the omitted shaft returns. This checks dependence on the sampling perspective within the same survey. Neither check measures exact historical stone color or facade appearance. [P99 independent flight](campus-grade.json) · [P99 source groups](strip-grade.json) · [P100 independent flight](final-grade.json) · [P100 source groups](final-strips.json)
