# Reconstructing South Hall at walking distance

The standalone exterior contains 58 meshes and 174,084 triangles. The largest mesh has 17,856 triangles. The Studio preview measures 111.86 × 86.12 × 181.11 studs on the world X/Y/Z axes. The vertical extent includes the foundation below the entrance grade. The approach camera faces the main stairs.

## How the building was made

1. Place the OSM outline and 2021 Alameda County LiDAR in one metric frame. Fit three mansard roof sections with distinct upper and lower pitches. Use the scan and photographs to place the dormers, chimney breasts and cresting. Native Roofer provided a separate measured comparison. [2021 survey](https://www.fisheries.noaa.gov/inport/item/71712) · [Roof experiment](../south-hall-roof/README.md)
2. Register two 2013 photographs to the east wall. Triangulate common points on the porch canopy, piers and terrace. Fit arched surrounds, door leaves, open balustrades, stairs, mouldings and window sashes as solids. Cut actual apertures through the brick walls and recess the panes. The accessible door sits in the side of the raised entrance landing. [Photographic controls](../../../worldblox/data/facades/README.md) · [Berkeley accessibility guide](https://odac.berkeley.edu/wayfinding/campus-buildings/south-hall)
3. Use archival west-side photographs, Berkeley's retrofit documentation and the mapped west door to model the other elevations. Source records distinguish visible bay arrangements from repeated or occluded details. Dimensions of ironwork, tread profiles, some south-facing openings and current west-side finishes are estimates. [Elevation observations](../../../worldblox/data/facades/south-hall-elevations.json) · [Berkeley engineering archive](https://nisee.berkeley.edu/elibrary/getpkg?id=CR050008)
4. Assign materials at physical scale. The brick uses staggered courses, a normal map and roughness. Slate, glazing, painted surrounds, stone, wood and metal have separate appearances. The model is portable glTF with embedded maps. Studio reconstructs the local preview as anchored MeshParts with SurfaceAppearances. [Roblox PBR](https://create.roblox.com/docs/art/modeling/surface-appearance) · [Roblox mesh limits](https://create.roblox.com/docs/art/modeling/specifications)

Agents worked separately on the roof, elevations, and independent camera registration. The model combines those results with the entrance, materials and export checks. The 2018 east photograph was reserved before construction. It supplies evidence for the visible side. The rear and end elevations still need independent modern photographs or surveyed elevations. The campus-wide pilot used OpenEvolve for its roof rule; this detailed reconstruction also required landmark-specific architectural observations and human-readable modeling decisions.

## What improved

| Check | Original campus exterior | South Hall experiment |
| --- | ---: | ---: |
| Median roof-height error, 120 common earlier-flight points | 0.436 m | 0.150 m |
| 90th-percentile error, same points | 1.375 m | 1.081 m |
| Median roofline error, 51 columns in a withheld 1,000 px photo | 15 px | 2 px |
| Wall-window probes landing on a modeled aperture | 11 / 16 | 14 / 16 |
| Dormer-pane probes landing on a modeled aperture | 0 / 8 | 3 / 8 |

The remaining misses include five dormer-pane rays. The camera calibration itself has 2.87 px median reprojection error and the observations span multiple years. Berkeley restored the roof and cleaned the masonry in 2020–21. This experiment does not establish current paint colors or rear-window precision. [Per-photo measurements and images](photo-evaluation.md) · [Roof grade on the delivered GLB](assembly-roof-grade.json) · [Berkeley's restoration account](https://news.berkeley.edu/2021/03/01/spring-semester-2021-pandemic-era-berkeley-in-40-photos/)

## Generate and inspect

Run these commands from the repository root with its Python environment. Use a fresh output path for a new build. The original baseline campus directory must contain its manifest and the corresponding South Hall tile.

```sh
python -m worldblox.south_hall --campus build/berkeley-walking-scale --output build/my-south-hall
python scripts/grade_south_hall.py build/my-south-hall/south-hall.glb build/my-south-hall/manifest.json build/my-south-hall/photo-grade.json
PYTHONPATH=. python research/berkeley/south-hall-roof/check.py --building build/my-south-hall/south-hall.glb --out build/my-south-hall/roof-grade
```

The verified output is `build/south-hall-final/south-hall.glb`. To use it in another Studio place, choose **File → Import**, specify **Meter**, keep meshes separate and enable **Anchored**. For local inspection disable **Upload to Roblox**. The normalized project unit is 0.28 m per stud. [Studio importer](https://create.roblox.com/docs/studio/importer) · [Roblox units](https://create.roblox.com/docs/physics/units)

Double-click `build/south-hall-preview/Open South Hall.command` on the original Mac to recreate the local Studio preview, or unpack the portable Mac preview ZIP from `build/south-hall-final/`. The combined campus asset is `build/south-hall-final/campus-with-south-hall.glb`. The placement check preserved the 974 surrounding meshes and replaced the former landmark with 58 detailed components.
