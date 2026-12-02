# Which existing 3D surveys can improve the Berkeley grid?

The two USGS LiDAR flights give us a ground surface across the campus grid and an independent way to check it. A second source, Berkeley's Video and Image Processing Lab, also has *actual textured 3D campus meshes*. We located its six automatic patches over about **46% of this project's grid** using the roof and terrain shapes alone. The archive gives a valuable historical comparison for landmarks. Its photographs and meshes have no identified redistribution grant, so the inspection used local research copies and contributed no geometry or texture to the deliverable. [VIP Lab model catalogue](https://www-video.eecs.berkeley.edu/~avz/aironly.htm) · [USGS Alameda survey](https://www.fisheries.noaa.gov/inport/item/71712) · [independent earlier flight](https://www.fisheries.noaa.gov/inport/item/58957)

## What the Berkeley lab actually published

The lab reconstructs surfaces from airborne laser scans, then registers oblique aerial photographs to the geometry. Its “manual” series uses manual photograph registration. It also offers an automatically registered series and a merged, postprocessed campus archive in OpenSceneGraph IVE format. The separately linked paper describes camera registration. Its camera-pose success rates measure recovered photograph poses and give no window-placement accuracy. A related paper documents a fall 2002 Berkeley acquisition, about four points per square metre and a 0.5 m height grid. The six individual ZIPs contain no per-tile capture timestamps or geodetic coordinate systems. [Lab downloads](https://www-video.eecs.berkeley.edu/~avz/aironly.htm) · [Ding, Lyngbaek and Zakhor camera-registration paper](https://www-video.eecs.berkeley.edu/papers/ding/cvpr-2008.pdf) · [Secord and Zakhor Berkeley survey description](https://www-video.eecs.berkeley.edu/papers/JSecord2/grsl.pdf)

We downloaded all six automatic VRML archives, resolved each texture URL against its ZIP members, parsed the indexed faces, removed zero-area faces from the counts and projected triangles to a 1 m height grid. The six files total **3,857,126 nondegenerate triangles**. Of those, 3,779,712 fall in shapes with linked photographs. This is a count of textured triangles, not a measurement of visible surface area or window-level detail. The JPEGs range up to 2,144 × 1,424 pixels. Each archive includes its mesh, photographs and a Windows thumbnail cache. None contained a license file. [Original catalogue and tile layout](https://www-video.eecs.berkeley.edu/~avz/aironly.htm)

| Automatic patch | Nondegenerate triangles | Referenced and present JPEGs | Modern vs. historical relief correlation |
| --- | ---: | ---: | ---: |
| [C3](https://www-video.eecs.berkeley.edu/~avz/c3_automatic.zip) | 658,006 | 10 | 0.808 |
| [C4](https://www-video.eecs.berkeley.edu/~avz/c4_automatic.zip) | 625,730 | 10 | 0.849 |
| [C5](https://www-video.eecs.berkeley.edu/~avz/c5_automatic.zip) | 609,108 | 14 | 0.752, fit tile |
| [C6](https://www-video.eecs.berkeley.edu/~avz/c6_automatic.zip) | 638,843 | 11 | 0.892 |
| [C7](https://www-video.eecs.berkeley.edu/~avz/c7_automatic.zip) | 686,616 | 19 | 0.601 |
| [C8](https://www-video.eecs.berkeley.edu/~avz/c8_automatic.zip) | 638,823 | 17 | 0.783 |

The files share local horizontal coordinates. A separate author-hosted KMZ includes a KML placemark with a geographic anchor at 37.8701295°, −122.2623131°, orientation, nonuniform scale and an embedded campus COLLADA model. Its authoring metadata records an August 2006 export, centimetre units and 373,847 declared triangles in 148 geometry elements. Its placement describes that model. Applying the same numbers directly to independent VRML vertices would mix coordinate frames. [Authors' KMZ archive](https://www-video.eecs.berkeley.edu/~avz/DowntownResidentialCampus.kmz)

## Automatic placement and independent evidence

We rasterized the topmost nonvertical triangle at each 1 m cell centre, then searched both handednesses, rotations and horizontal translations to match a central 225 m C5 patch against the recent LiDAR surface. Both height maps used a difference of Gaussian filters (2 m and 20 m) clipped to ±12 m so regional slope would not dominate. The refined C5 patch correlation was 0.771. The inferred local-to-WorldBlox transform is documented below to reproduce our estimate. Grid east and south are in metres relative to the northwest corner at −122.2670°, 37.8754°. The transform gives nominal scale 1.005, selected among three nearby trial scales. It is an empirical registration, with no claim to survey-control accuracy.

```text
east  = 490.5 + 0.105051106 (X − 1374.5) + 0.999494505 (Y − 4712.5)
south = 203.5 + 0.999494505 (X − 1374.5) − 0.105051106 (Y − 4712.5)
```

With this transform frozen, five separate tiles showed the correlations in the table. Each had roughly 6,000 common 4 m test sites. An additional local displacement search on each held-out tile found its correlation peak at most 2 m away along either axis. Across the six tiles, 582,947 of 1,268,460 campus 1 m centres have coverage (45.96%). Top-surface absolute differences at the 90th percentile range from 9.72 to 16.84 m on held-out tiles before vertical correction. Changes in buildings and tree crowns, registration error and occlusion all affect that measure.

For a narrower check, we compared historical and modern *surveys* in current roof footprints inset 2 m. We estimated a local vertical offset on exposed modern ground around each building, requiring the old local surface to be flat over adjacent 2 m samples and within 4 m of modern ground. For **South Hall**, 548 nearby ground pairs gave a +0.976 m modern-minus-historical offset. Its 533 shared roof sites had median and p90 absolute differences of **0.41 / 1.82 m** after correction. For **Doe Memorial Library**, 885 ground pairs gave +0.989 m, and 4,556 shared roof sites gave **0.23 / 1.08 m**. These comparisons cover roof envelopes. They do not score the exported WorldBlox mesh or validate a window, doorway, tree species or facade material. [South Hall footprint](https://www.openstreetmap.org/way/24024509) · [Doe Memorial Library footprint](https://www.openstreetmap.org/relation/21101411)

## Meadows without collecting photos

We queried the pinned source polygons and both flight rasters at 1 m cell centres. An exposed pair requires finite classified ground and surface-to-ground separation below 0.35 m in both flights. We used the unfilled primary ground values for counting observations. The independent p90 column reports absolute differences between flight measurements, without fitting a vertical offset.

| Area | Mapped area | Primary observed ground sites | Exposed ground pairs | Median / p90 between flights | Historical VIP coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Memorial Glade](https://www.openstreetmap.org/way/24026037) | 5,364 m² | 5,224 / 5,359 | 3,946 | 0.077 / 0.104 m | 5,359 / 5,359 |
| [Faculty Glade](https://www.openstreetmap.org/way/109190992) | 2,910 m² | 2,909 / 2,913 | 1,584 | 0.059 / 0.098 m | 2,145 / 2,913 |

The current generator can use classified ground for relief, the footprint to delineate mapped grass, contemporary colour and near-infrared aerial data for cover, and above-ground returns to shape canopy separately. The 2022 state catalogue specifies 60 cm ground sampling and four bands. Reds and near-infrared were present at every sampled cell in these polygons. Mixed canopy, seasonal changes and shadows make a single vegetation threshold unreliable. Neither the 60 cm photos nor these terrain comparisons measure grass blades or the geometry beneath every tree. [California four-band NAIP](https://publish.data.ca.gov/dataset/naip-2022-4-band-60cm-california) · [USGS combined survey metadata and use constraints](https://www.fisheries.noaa.gov/inport/item/71712) · [older-flight accuracy and acquisition metadata](https://www.fisheries.noaa.gov/inport/item/58957)

## Other sources and transfer to another region

- **Berkeley ROAR** confirms a driving circuit based on campus and hill-road LiDAR. Its download page supplies a compiled CARLA server, a reference waypoint list and an occupancy map. The listed modification permission concerns the reference files for driving-agent performance. We found no reusable campus-wide facade, meadow or terrain mesh released on that page. [ROAR map and distribution terms](https://roar.berkeley.edu/berkeley-major-map/)
- **OpenARK Atlas** describes a campus RGB, depth and LiDAR project and the goal of publishing raw observations and semantic labels. Its project page gives a contact but offers no downloadable campus dataset. [OpenARK Atlas](https://vivecenter.berkeley.edu/research1/openark-atlas/)
- **UC Facilities** maintains exterior landscape features, accessible paths and entrances, with named-access arrangements for its web maps. A grounds inventory exists, and its contractor reports recording 6,700 campus trees. We verified the inventories' existence. We found no openly licensed bulk exterior layer on those pages. [Facilities mapping and access](https://facilities.berkeley.edu/operating-units/fs-information-technology/gis-mapping-and-drawing) · [Campus Tree Inventory](https://tgif.berkeley.edu/campus-tree-inventory) · [ArborPro's collection report](https://arborprousa.com/our-clients/uc-berkeley/)
- **VIP terrestrial scans** show detailed ground-level downtown facades. The group specifically locates these captures on downtown blocks. The indoor branch has several Cory Hall corridor scans. Neither establishes photographed street-level coverage for every campus building. [Ground acquisition and downtown extent](https://www-video.eecs.berkeley.edu/~avz/3d/3d.html) · [VIP indoor datasets](https://www-video.eecs.berkeley.edu/research/indoor/)

For other grids, select by evidence type, geographic intersection, date, reuse terms and measured registration. Prefer a modern, licensed, semantically labelled 3D building survey when one exists. Pair its buildings with separately dated terrain and land cover. An unlicensed historical source can inform this private aggregate comparison without becoming an output mesh, texture or training image. The held-out flight stays independent of generation. Where a wall has no registered observations, agents can still assess roof shape, footprint and ground independently and should leave exact facade claims ungraded.
