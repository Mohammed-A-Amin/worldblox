# F39a · Would the mesh stop a beam that reached a deeper surface?

Use one observed ray per independently supported 4 cm cell. A blockage is an actual triangle intersection more than 8 cm before the second scanner's return. The direction must cross within the candidate patch; the surveyed endpoint must lie at least 15 cm behind its fitted facade plane. Nearby rays must corroborate it. A missing direction stays unmeasured. ETH3D specifies a local beam origin for each point cloud and provides station alignments. [Frozen thresholds and site selection](free-space-protocol.md) · [ETH3D documentation](https://www.eth3d.net/documentation) · [Original free-space evaluation](https://www.eth3d.net/data/schoeps2017cvpr.pdf)

| Region/fold | Qualifying measured rays | Full flat | 4 cm | 8 cm | 12 cm | Boundary-locked | Measured hierarchy | Flat fill | Guarded fill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Courtyard 307 | 865 | 865 | 0 | 2 | 4 | 0 | 4 | 131 | 13 |
| Courtyard 308 | 2,317 | 2,317 | 0 | 1 | 3 | 0 | 3 | 324 | 19 |
| External facade A | 8,314 | 8,314 | 0 | 0 | 0 | 0 | 0 | 5,011 | 35 |
| External facade B | 3,843 | 3,843 | 0 | 0 | 0 | 0 | 0 | 3,046 | 35 |

The 4 cm and boundary-locked surfaces produced zero early intersections on both sites. This result includes holes. Only 2,366 of the 12,157 externally supported ray directions intersected any emitted 4 cm triangle even when the ray was extended beyond the surveyed return. The measured hierarchy intersected 3,521 such directions and the guarded fill intersected 3,583. Relative to the flat fill, the guard reduced premature intersections from 8,057 to 70 on the external facade and from 455 to 32 in the courtyard. All 70 remaining external guard errors had endpoints 0.15–0.60 m behind the estimated plane. A separate group of 2,600 external assignments reached at least 0.60 m behind it. Flat fill blocked 2,074; guarded fill blocked zero. Courtyard supplied no qualifying deeper endpoints. The full-flat control must block every qualifying beam by the selection definition. [Per-fold counts, sensitivity thresholds and mesh hashes](free-space-results.json)

There were 33,244 courtyard and 161,445 external cells without any qualifying measured direction, in addition to observed but shallow/mixed/low-count cells. One external patch faced away from station two. The courtyard folds revisit the same wing; cells and neighboring patches can also occupy overlapping space. Laser transmission through transparent materials, registration uncertainty and the filtered ETH3D evaluation cloud affect interpretation. This measures premature occupation of the ray path by one generated patch. It does not verify visible glass, a usable opening or completeness. [Physical auditor](grade_free_space.py)

For both scans, the reloaded full-plane triangle intersections matched the independent analytic ray-plane ranges to 0.02 mm. A separate 3D R-tree ray implementation agreed on 878 deterministic patch/variant sample rays. With the sealed F39b candidates, execute the following from the project root. The JSON receipts include wall times, input hashes, unmeasured cells and ray denominators. The NPZ files contain the actual ray indices, directions, ranges and physical candidate intersections.

```sh
export PYTHONPATH=.
study=research/transfer/facade-view-coverage
for region in courtyard facade; do
    python "$study/grade_free_space.py" "$region" --root build/facade-view-coverage/filled \
      --method hierarchy --method fill_flat --method guarded
done
```
