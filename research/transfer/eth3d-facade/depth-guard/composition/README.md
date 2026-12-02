# F42 · Do better window outlines produce better surface meshes?

**The two changes did not consistently improve surface coverage.** Rebuilding relief at the corrected window locations gained 189 sites against scanner 3 and lost 52 against scanner 2. Keep the frozen F40 result as the surface control. The F41 correction still has separate evidence for its two aperture outlines. Both measurements apply to the same two windows in ETH3D facade with a surveyed wall and known cameras. [Frozen comparison](PROTOCOL.md) · [Paired measurements and movements](results.json)

| Scanner and aperture | Fixed observed sites | F40 accurate within 5 cm | F41 then F40 accurate within 5 cm | Net |
| --- | ---: | ---: | ---: | ---: |
| Station 2, A16 | 1,977 | 1,111 | 1,371 | +260 |
| Station 2, A17 | 6,211 | 2,838 | 2,526 | −312 |
| Station 3, A16 | 2,315 | 1,261 | 1,428 | +167 |
| Station 3, A17 | 2,323 | 890 | 912 | +22 |

A16's estimated opening center moved 0.734 m; A17's moved 0.514 m. The new windows direct the generator to different sections of the same scanner-1 cloud. For A17 it used 29,892 raw returns, down from 35,454. On scanner 2 the new A17 patch recovered 792 previously unsupported accurate sites but lost 1,104 previously accurate sites. Depth error on the shared covered cells stayed small: across the two windows, mean absolute error moved from 1.92 to 2.69 mm on station 2 and 1.72 to 2.12 mm on station 3. Neither station had a common site whose error changed by more than 5 cm. These millimetre statistics are conditional on both meshes hitting the cell; many surveyed cells have no mesh coverage. [All new and lost cells, coverage and errors](results.json)

Both arms produced zero premature intersections at the 8 cm margin over 486 qualifying station-2 through-beams and 66 qualifying station-3 beams. The available rays came from A17 only at station 2 and A16 only at station 3. Beams that exactly reach a represented surface are allowed. Missing rays provide no evidence of transparency, and empty geometry can also avoid early blockages. These are comparisons of each isolated patch in its physical position. Other mesh geometry was checked for equivalence but no full-scene occlusion or whole-building score is inferred.

The full export went from 34,834 to 34,685 triangles. A16 went from 581 to 703 and A17 from 1,231 to 960. World-coordinate vertex bytes, face indices, transforms and material properties of all 33 other nodes matched those of the original export. The original scene hash is `d9050f4d3bb20e804953f06ca079e9b57602c5d00781979a2060bea5f8f2f381` and the composed scene hash is `596fdf0f82ae07aa94e4279f27bca430fcf6fd93be4236387213702cce9eadfc`. [Per-node fingerprints, original input hashes and composed asset seal](seal.json)

## Reproduction

With the F36, F40 and F41 inputs available, run the following from the repository root using the geometry environment.

```sh
export PYTHONPATH=.
scripts=research/transfer/eth3d-facade/depth-guard/composition
python "$scripts/build.py"
python "$scripts/grade_composition.py"
python "$scripts/verify.py"
```

The composed scene is `build/eth3d-facade/depth-guard/composition/final-surface/facade/hierarchy_clean.glb`. `scan2-world-sites.npz` and `scan3-world-sites.npz` under the composition build folder retain the shared world coordinates, both mesh samples, scanner point IDs and beam ranges. The verifier reopens both exports, reconstructs the fixed grids from world coordinates, checks raw station endpoints against the stored beam directions and ranges, and recomputes the table totals. Both stations share benchmark alignment and were exposed in earlier trials. Source license and attribution are unchanged. [ETH3D dataset, citation and CC BY-NC-SA 4.0 terms](https://www.eth3d.net/)
