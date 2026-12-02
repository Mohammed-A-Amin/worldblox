# P231–233 • Walking-scale finish for mapped brick

The 14 brick scenery meshes in the previous campus all had a uniform vertex color. The exporter had no brick palette entry, so they inherited its generic surface color. Applying a procedural finish to the ordinary brick scenery path lets mapped plazas, approaches and stair treads show a consistent physical course scale across tile boundaries. The regional finish uses a shared projection in metres, a repeatable color texture and a tangent-space normal map. The assumed running bond has a 20 × 10 cm repeat per unit, with 2.5 mm of visual joint relief. Neither the bond, orientation nor recess depth was measured locally. The underlying solids still supply the physical geometry.

The color trial compared the old fallback, an uncalibrated red-brown brick prior and a color fitted to aerial observations. A 0.85 m inset, a vegetation screen based on near-infrared response, brightness bounds and a minimum of eight observations yielded seven eligible mapped brick features. Taking the median per feature before aggregating prevents the largest plaza from dominating. Leaving each feature out in turn, mean RGB Euclidean distance from the held-out feature median was 21.2 for the existing palette, 81.5 for the uncalibrated material and 12.3 for the regional estimate. On the featured plaza alone the previous palette scored 11.7 and the held-out regional estimate 13.5. Aerial appearance depends on lighting, exposure and obscuration. Aggregate color does not validate the appearance of individual pavers. The final Berkeley material uses RGB [168,159,161]. Regions without supported imagery use the uncalibrated prior.

P232 split UV corners by projection direction and failed topology verification on the plaza batch. For batches with coincident independent solids that cannot be welded back into a closed surface, P233 retains the original topology and uses continuous horizontal projection. The vertical edge wrapping in that fallback is approximate. The remaining batches use horizontal and vertical projections. The ordinary two-tile integration test reloads the color and normal map and checks phase across the tile seam. The accumulated campus packaging trial checks both embedded images, UVs and exact triangle coordinates on every changed mesh in both the tile and assembled GLBs. 7,568 brick triangles across 14 tiles retained their original positions. The assembled file grew by 399,228 bytes. All 66 tiles passed verification. Material appearance in Roblox Studio remains to be checked.

```sh
PYTHONPATH=. python research/transfer/paving-material/package.py build/berkeley-campus-plaza-grass build/berkeley-campus-brick-paving
PYTHONPATH=. python research/transfer/paving-material/camera.py build/berkeley-campus-plaza-grass build/berkeley-campus-brick-paving
blender -b -P research/berkeley/walking-detail/render.py -- build/berkeley-campus-plaza-grass build/berkeley-campus-brick-paving
PYTHONPATH=. python -m pytest -q tests
```

The shared generator applies the finish through the regular worldblox.build command. The comparison rerenders the previous and new campus from the same approach and a 1.65 m eye position inside the plaza.

## P234 • Native Studio readback

The walking-camera tile is r02_c04. The packed place reproduced all GLB triangle corners within 0.00000214 m per coordinate, with matching per-corner normal, color and texture coordinates. Studio 0.748.0.7481526 built 29 MeshParts with 48,988 faces and passed the assembled bounding-box check. Reopening the finished brick MeshPart through AssetService in that same session returned 1,616 faces and UV bounds of [368.812, 363.132] to [445.371, 503.225]. Reading the installed SurfaceAppearance returned exact pixels for the color and normal maps (512 × 256) and both scalar maps (1 × 1). The starting camera is 1.65 m above the plaza. This measures data transfer; screen appearance, saved-place persistence and campus-wide native performance still require separate tests.

Replay from the repository root on a Mac with Studio installed. Keep the place and builder together. The builder materializes the stored meshes when Studio opens.

```sh
d="$PWD/build/brick-studio-surface"
PYTHONPATH=. python research/transfer/paving-material/studio.py build/berkeley-campus-brick-paving r02_c04 "$d"
tile=$(find build/berkeley-campus-brick-paving -name r02_c04.glb)
PYTHONPATH=. python research/transfer/paving-material/verify_place.py "$tile" "$d/Berkeley Plaza.rbxlx"
/Applications/RobloxStudio.app/Contents/MacOS/RobloxStudio --task RunScript --localPlaceFile "$d/Berkeley Plaza.rbxlx" --runScriptFile "$d/preview.luau" --outputFile "$d/replay.log"
```
