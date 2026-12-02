# Can a survey-supported staircase height correction recover buried treads?

**Keep the conservative campus staircase geometry.** Lifting intersecting treads improves the visual contact score, but its height relative to the independent flight typically gets worse. Across all 401 mapped staircase ways, we tried three rules with zero per-way corrections or agent calls. Every candidate was physically exported and reloaded. [Original protocol](protocol.md) · [Stricter follow-up protocol](observed-surface-protocol.md) · [Original and all candidates on the same campus](berkeley-v2.json)

| Berkeley method | Raised treads / ways | Below terrain on centerline | Below terrain across width | Newly above 30 cm clearance, all routes |
| --- | ---: | ---: | ---: | ---: |
| Existing campus | 0 / 0 | 78 / 860 | 324 | — |
| Raise to highest terrain, capped at 18 cm | 1,642 / 189 | 27 / 860 | 120 | 70 |
| Require direct ground evidence, limit whole-tread clearance and adjacent riser change | 385 / 104 | 75 / 860 | 304 | 0 |
| Also require directly observed current top across the tread | 80 / 38 | 78 / 860 | 320 | 0 |

The unrestricted control opened 14 new centerline stair gaps, 55 offset stair gaps and one offset ordinary-road gap. The guarded rule recovered 23 unique probe observations, including 20 across-width observations on 19 distinct ways; the reference height worsened. At the 30 changed centerline probes that both flights covered, p90 absolute error rose from 0.388 to 0.412 m. At 109 changed offset probes it rose from 0.381 to 0.401 m. The third rule recovered four offset probes in the eastern half. All seven changed and independently observed centerline locations worsened by more than 1 cm. None of the three candidates changed the four buried centerline bridge probes. The reference is an older surface acquisition, with possible vegetation, occlusion and true temporal changes. The all-site numbers, changed-only denominators and geographic halves are in the receipt. [Independent survey metadata](https://www.fisheries.noaa.gov/inport/item/58957) · [First trial](berkeley.json) · [Every third-rule metric](berkeley-v2.json)

A second run applied the same rules to Oakland's three staircase ways. The unrestricted control resolved 16 of 36 buried samples but introduced 10 further gaps above 30 cm. The guarded rule recovered two offset probes, with only one independently observed changed offset; its absolute height error increased 1.9 cm. The third rule abstained everywhere, returning the exact original Oakland GLB. Oakland has no bridge in this grid. Both regions were already inspected during V1 when the third candidate was specified. [Oakland first trial](oakland.json) · [Oakland complete comparison](oakland-v2.json)

The constructor regenerated the original flat tread shapes from source way geometries and counts. It matched the resulting geometry against independently connected vertices in the existing material batches. Of 7,146 campus tile-clipped tread pieces, 7,111 were uniquely identified; ambiguous pieces retained their original heights. The new height choice uses exact intersections with all overlapping original terrain facets, a 0.299 m whole-tread clearance limit, a 2.5 cm bound on additional rise between adjacent steps and fixed end treads. The stricter version caps top height at the lower quartile of screened construction DSM observations over at least two distinct 1 m cells. The grading stage checks unchanged triangle indices, horizontal coordinates, transforms and rigid translation of each face across all 1,066 original nodes. [Builder](construct.py) · [Paired grader](grade.py) · [Native glTF validation](validation.json)

To replay, run from the project root. The candidate generator requires the pinned source GLB, source map and primary survey. A missing reference observation is excluded from the independent-height score. Every original road, bridge and stair probe is still checked for contact where both meshes can be read.

```sh
export PYTHONPATH=.
study=research/berkeley/route-profile-trials
out=build/route-profile-campus-replay
python "$study/construct.py" --output "$out"
python "$study/grade.py" --folder "$out" --report "$out/results.json"
node "$study/validate.cjs" "$out" /tmp/worldblox-tools/node_modules/gltf-validator "$out/validation.json"
```

For Oakland add `--build build/circulation-refinement/oakland-rigid-transfer/original` to both commands and supply `build/circulation-refinement/oakland-rigid-transfer/guarded-campus.glb` via `--asset` on construction, `--baseline` on grading. Set `--sha256` on construction to the input hash in the Oakland receipt. Shared-material rays can also hit overlapping concrete. These tests measure sampled visual contact and field height proxies; character movement, riser safety and individual tread survey ground truth remain untested.
