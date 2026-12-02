# Can survey-driven tree crowns improve without editing individual trees?

Keep the existing crown shape for the campus release. We tested two ways to use more laser returns for every eligible tree at the same mesh cost. Both increased the mean height error on western Berkeley, the predeclared selection area. The existing shape also won across the independently located Oakland test. [Frozen protocol](protocol.md) · [Full Berkeley results](berkeley.json) · [Oakland transfer](oakland.json)

| Region | Crowns / cells with elevated earlier returns | Existing crown | Scale to disk p90 | Fit upper vertices locally |
| --- | ---: | ---: | ---: | ---: |
| Western Berkeley | 77 / 1,661 | 1.77 m | 1.85 m | 1.83 m |
| Eastern Berkeley | 145 / 2,978 | 1.96 m | 2.16 m | 1.96 m |
| Oakland | 11 / 219 | 2.16 m | 2.34 m | 2.22 m |

The numbers are mean absolute height error on common earlier-flight cells, averaged equally across crowns with at least four observations. The full receipts include the central Berkeley buffer. Using only locations with both green pixels and tall earlier returns favored the local fit in all three comparisons, though Oakland contributed just five crowns to that subset. The primary comparison includes the edges of crowns and darker vegetation as well. Filtering solely on aerial color would change what we promise to reconstruct.

The generator already places a small ellipsoid at each supported, unmapped canopy maximum. We kept its radius, horizontal silhouette, trunk and triangle indices fixed. Candidate 1 rescales the vertical distance above the crown bottom using the 90th percentile of primary-flight elevations. Candidate 2 tapers a clipped median local height correction from the top to the equator. Both require at least eight directly measured elevated primary cells under the crown. Independent older returns are used after exporting and reopening all three GLBs. The green subset uses the primary-era orthophoto, so its color is shared with generation. Different capture dates, growth, removal and occlusion also affect canopy heights. The test has no independent stem identities or detailed branch observations. [Implementation](evaluate.py) · [Korhonen et al. on crown geometry from laser observations](https://researchportal.helsinki.fi/en/publications/estimation-of-tree-crown-volume-from-airborne-lidar-data-using-co/)

Of 258 accepted crowns in Berkeley, one crossed the outer boundary, 221 qualified for a fit and 36 retained the original geometry. All 257 tested centers had a corresponding hit in the earlier compiled campus GLB, with a maximum difference under 0.013 mm. Berkeley retained 28,784 triangles in the isolated crowns and trunks. Oakland retained 1,344. All six GLBs passed the Khronos validator with zero errors and warnings. Rebuilding both regions reproduced the receipts and output hashes exactly.

From the repository root with the pinned project environment and source cache:

```sh
export PYTHONPATH=.
python research/berkeley/crown-fitting/evaluate.py berkeley --output build/crown-fitting/berkeley.json
python research/berkeley/crown-fitting/evaluate.py oakland --output build/crown-fitting/oakland.json
cmp build/crown-fitting/berkeley.json research/berkeley/crown-fitting/berkeley.json
cmp build/crown-fitting/oakland.json research/berkeley/crown-fitting/oakland.json
```
