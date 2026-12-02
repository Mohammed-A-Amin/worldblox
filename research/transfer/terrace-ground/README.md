# P220–223 • Reconstructing a terrace from two dated surveys

Two benches near a mapped wall had clearances up to 1.53 m in the previous campus GLB. At the worse seat centre the exported ground was 123.675 m, the 2021 classified ground cell was 125.187 m, and the 2018 cell was 125.137 m. Adjacent cells contain a roughly four-metre step between two relatively level surfaces. The terrain resolution and interpolation had rounded off that break.

We tested local plane fits to cell means, fits restricted to the nearest observed level, a finer subdivision with two-level blending, and interpolation of the original 2021 class-2 returns. All trials taper back to existing ground over the outer portion of the same seven-metre radius around the two seats. The raw variant triangulates the construction-flight points, uses supported samples within 0.75 m, and falls back to local planes elsewhere. The original selection and clipping at a mesh boundary left open edges in an early trial. Refining only edges shared by selected parent triangles and holding interface vertices fixed produced a closed terrain solid, preserving texture coordinates and the rest of the tile. Both tile and campus GLBs were reloaded and their modified vertex arrays checked against the candidate.

On the same 530 raw 2018 classified ground returns, mean absolute terrain-height error was 0.418 m originally, then 0.291 m, 0.211 m, 0.191 m and 0.180 m for the four candidates. Final p90 was 0.540 m versus 1.181 m originally. The 2018 survey was consulted during iteration. This is a local reconstruction comparison, not an untouched generalization set. See [all trial metrics](older-flight.json).

The fitted centre elevations are 125.184 m and 125.181 m. We moved two existing bench seats vertically and fitted the bottoms of their four supports to the changed surface. Among 20 serialized foot probes, the largest remaining air gap was 0.8 mm and the deepest penetration 11.3 cm. No independent measurements locate the real bench feet. The 1,214 quarter-metre samples on surrounding mapped circulation polygons changed by at most 0.07 mm. The terrain GLB gained 9,252 triangles in one tile. The exported texture remains an overhead image, including on steep slopes. Terrain cache .npy post grids remain the earlier coarse representation. Subsequent research edits requiring exact terrain should raycast the upgraded mesh.

Replay in the project Python environment:

```sh
PYTHONPATH=. python research/transfer/terrace-ground/terrace.py build/berkeley-campus-bench-soles build/bench-seat-contacts.json build/terrace-raw-fit --raw-flight
PYTHONPATH=. python research/transfer/terrace-ground/package.py build/berkeley-campus-bench-soles build/terrace-raw-fit build/bench-seat-contacts.json build/berkeley-campus-terrace-survey
PYTHONPATH=. python research/transfer/terrace-ground/check.py build/berkeley-campus-bench-soles build/berkeley-campus-terrace-survey build/bench-seat-contacts.json
```

The alternative fit options are the default, `--strata`, and `--strata --break-fit`. The controlled package targets this single affected tile and the two identified seat assemblies. Transfer to other terraces and Roblox Studio inspection remain open.

### P224–226 • Transfer away from the development terrace

Screened 664 mapped retaining-wall stations. Excluded the original development tile and stations within 11 m of a tile edge. At each station, compared the generated terrain with construction-flight cells at five offsets across the mapped wall. Required three measured positions clear of building and circulation footprints. Tested the strongest qualifying discrepancy above 18 cm per tile. This yielded 12 local five-metre-radius patches on ten mapped ways. The older survey was used for comparison after selecting the sites.

Two subdivisions per parent edge added 784 faces but moved the ground under mapped circulation by as much as 31 cm. Four subdivisions added 4,356 faces and reduced that maximum to 22 cm. Both interpolated across protected positions when a path crossed a triangle interior. The final variant fixes all three vertex heights of every new triangle intersecting a mapped building or circulation polygon. It kept all 10,161 path measurements within 0.004 mm of the previous terrain and passed the 20,000-triangle limit separately on every modified terrain mesh.

On 1,838 older ground returns the final pooled mean terrain error changed from 0.376 to 0.293 m. Ten local regions improved by more than one centimetre; none worsened by that amount. Adding the grass layer to the readback gave 0.376 to 0.291 m and p90 0.921 to 0.679 m. Nine older-return locations had grass more than 15 cm above the new terrain, versus zero previously. This is a remaining grass-to-soil seam issue. The current trials cover selected local sections in Berkeley, not entire wall lengths or arbitrary regions. The coarse terrain post caches predate these mesh refinements. [All three strategies](transfer-grade.json) · [Per-site grass and terrain checks](composed-grade.json)

```sh
PYTHONPATH=. python research/transfer/terrace-ground/transfer.py build/berkeley-campus-terrace-survey build/wall-terrain-transfer-locked --lock-triangles
PYTHONPATH=. python research/transfer/terrace-ground/package_transfer.py build/berkeley-campus-terrace-survey build/wall-terrain-transfer-locked build/berkeley-campus-wall-terraces
PYTHONPATH=. python research/transfer/terrace-ground/path_cameras.py build/berkeley-campus-terrace-survey build/berkeley-campus-wall-terraces
PYTHONPATH=. python research/transfer/terrace-ground/surface_transfer.py build/berkeley-campus-terrace-survey build/berkeley-campus-wall-terraces research/transfer/terrace-ground/composed-grade.json
```

Both the assembled campus and the individual tile GLBs were reloaded and their modified vertices, face indices and texture coordinates compared with the graded models. The whole export passed the 66-tile verifier. Walking-camera selection uses mapped routes and checks sightlines in the previous and updated tile geometry.

### P227–230 • Grass contact and pedestrian plazas

Across the twelve wall patches, one grass solid (362.866 m²) crossed the changed terrain. At 1,661 samples its signed top-to-ground spacing ranged from −9.3 to +44.0 cm. Moving just the original vertices left up to 11.0 cm of burial. Intersecting the original footprint with the actual refined ground triangles and rebuilding its top and underside recovered the original 8 mm spacing. The projected footprint symmetric difference was under 0.000061 m². The nine older-return locations with more than 15 cm of grass clearance dropped to zero. Comparing grass alone to the raw terrain does not validate the real planting boundary or its physical thickness.

The matched walking view exposed another surface error. A mapped brick area was classified as a pedestrian plaza, outside the previous road/step/bridge guard. 1,695 of 2,758 serialized brick samples were below the ground and 522 were more than 5 cm above it. Retain the construction-selected sites and protect mapped pedestrian area polygons too, then refit grass. All 2,758 samples return to the previous 16 mm pavement offset. Across the expanded circulation mask, the maximum ground change was under 0.004 mm over 10,966 probes. Older ground-only MAE was 0.295 m versus 0.376 m originally; incorporating grass gave 0.295 m versus 0.376 m originally and 0.291 m before plaza protection. The closer fit to the old survey at the expense of a floating plaza in the earlier candidate was rejected. The completed local package is build/berkeley-campus-plaza-grass. [Plaza readback](plaza-grade.json) · [Final older-flight comparison](plaza-composed-grade.json)

An exploratory wall-face detector checked cross-sections at 176 half-metre stations. Eight construction-flight profiles had a rapid rise flanked by level surfaces on the mapped high side. The older flight did not resolve any edge under the same dense profile criterion. When queried at the proposed edge, paired older side-band measurements were available for seven stations. Six adjacent stations on one wall corroborated the rise within 6 cm; one differed by 30.5 cm. These overlapping sections do not verify independent walls or the horizontal position of the exposed face. No new wall faces were installed from this trial. [Profile evidence](wall-profiles.json)

```sh
PYTHONPATH=. python research/transfer/terrace-ground/transfer.py build/berkeley-campus-terrace-survey build/wall-terrain-transfer-plazas --lock-triangles --plazas
PYTHONPATH=. python research/transfer/terrace-ground/package_transfer.py build/berkeley-campus-terrace-survey build/wall-terrain-transfer-plazas build/berkeley-campus-plaza-terraces
PYTHONPATH=. python research/transfer/terrace-ground/grass.py build/berkeley-campus-terrace-survey build/berkeley-campus-plaza-terraces build/berkeley-campus-plaza-grass
PYTHONPATH=. python research/transfer/terrace-ground/plaza_grade.py research/transfer/terrace-ground/plaza-grade.json build/berkeley-campus-terrace-survey build/berkeley-campus-wall-terraces build/berkeley-campus-plaza-grass
```

The final comparisons used the same two path cameras as the grass-only trial on tile r02_c04. These are exterior mesh checks in Blender. The default generator and Roblox Studio rendering have not been verified for this research postprocess.
