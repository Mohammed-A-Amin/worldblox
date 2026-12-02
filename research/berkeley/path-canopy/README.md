# Measured foliage over pedestrian paths

The accepted construction rule lets a crown extend over a mapped footway when the trunk remains clear and the aerial measurements support the overhang. It preserves earlier crown placements first. It excludes roads carrying vehicles, bridges, steps, walls, buildings, water and occupied neighboring crowns. Each changed crown must have at least three supporting tall, green 1 m cells over the path and sufficient walking clearance on the local grade. The full-rectangle generator uses the same rule everywhere. [Frozen alternatives](protocol.md) · [Mosswood acquisition and revisions](mosswood-protocol.md)

| Region | Trees added / widened | New occupied 1 m sites across the whole area | New sites over paths | Earlier tall / low / missing over paths | Minimum sampled clearance |
| --- | ---: | ---: | ---: | --- | ---: |
| Berkeley, 66 tiles | 8 / 14 | 878 | 212 | 203 / 8 / 1 | 3.21 m |
| Oakland, Cleveland Cascade | 0 / 0 | 0 | 0 | 0 / 0 / 0 | No changed trees |
| Oakland, Mosswood Park | 4 / 3 | 262 | 55 | 51 / 1 / 3 | 3.33 m |

Removing the crown setback without checking the vertical clearance would place foliage as low as 1.19 m over Berkeley's paths. At 35 of 349 measured positions it would leave less than 2.5 m. The measured variant had no such locations across either affected region, no missing previously occupied cells, no changed tree trunks intersecting the tested paths and no changed crowns overlapping another inferred crown in plan. On the common earlier tall cells, Berkeley canopy-top mean absolute error was 1.889 m before and 1.890 m after. In Mosswood it was 1.755 m before and 1.752 m after. [Berkeley](berkeley.json) · [Cleveland Cascade](oakland.json) · [Mosswood Park](mosswood.json)

The denominator matters. Of 878 newly covered Berkeley cells, 843 had tall returns in the older flight, 26 had low returns and nine lacked measurements. Of the 843 tall sites, 189 also passed the higher green threshold. On the path subset that figure is 40. An elevated older return is evidence about height, not species, a specific trunk location, or branch shape. The city's 2013 field inventory listed 286 surviving-at-survey tree records within the grid after spatial clipping. Only three of those older mapped stems matched an inferred survey-tree center within 5 m, both before and after this change; this comparison excludes separately mapped trees and groves. The study establishes improved canopy extent at sampled locations, with unresolved individual tree identity. The two positive regions share the earlier flight; the older 2010 coastal survey had no returns at Mosswood. [City field inventory](https://gis.cityofberkeley.info/arcgis3/rest/services/PublicWorks/PubWorks/MapServer/9) · [USGS surveys](https://www.fisheries.noaa.gov/inport/item/71712) · [Earlier northern California survey](https://www.fisheries.noaa.gov/inport/item/58957) · [Related individual crown delineation](https://doi.org/10.1111/2041-210X.12575)

The opt-in compiler option is `--canopy-over-paths`. In the 66-tile release all 266 radii match the independent research calculation. The only 38 modified nodes contain bark or foliage. All other 992 nodes retain their geometry, material signatures and transformations. Its 68 GLBs passed Khronos validation with zero errors or warnings. Mosswood matched all 44 radii with 11 validated GLBs. A Nairobi run without a near-infrared band retained the exact control GLB. The full compiled campus asset is a generator output; separately placed landmark overlays are separate experiments. [Full compiler checks](compiled.json) · [Park compiler checks](park-compiled.json)

With the pinned data and Python environments used by the project, run the following from the repository root.

```sh
export PYTHONPATH=.
python research/berkeley/path-canopy/park.py
python research/berkeley/path-canopy/replay.py berkeley --output build/path-canopy
python research/berkeley/path-canopy/replay.py oakland --output build/path-canopy
python research/berkeley/path-canopy/replay.py mosswood --output build/path-canopy
python -m worldblox.build --canopy-over-paths --fit-ground-preserve-routes --roof-guides build/roofer-campus-decimated --policy worldblox/data/policies/roof-v1.json --output build/berkeley-walking-survey-v3
python -m worldblox.verify build/berkeley-walking-survey-v3
node scripts/validate_gltf.cjs build/berkeley-walking-survey-v3 /path/to/gltf-validator
python research/berkeley/path-canopy/verify_compiler.py build/berkeley-survey-guided build/berkeley-walking-survey-v3 build/path-canopy/berkeley.json build/path-canopy/compiler-check.json
```
