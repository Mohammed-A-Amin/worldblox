# Berkeley roof calibration

The shared roof generator tried 12 local settings controlling the number of neighbors, distance weighting and local plane blending. On the eastern validation buildings, the development winner improved the typical sample and increased the error on the worst decile. The promotion rule retained the existing `r3-a6` policy.

| Validation measure | Handwritten | Released rule | Development winner |
| --- | ---: | ---: | ---: |
| Median absolute height error | 0.436 m | 0.418 m | 0.349 m |
| P90 absolute height error | 2.192 m | 2.203 m | 2.213 m |
| Building-balanced loss | 1.641 m | 1.616 m | 1.642 m |
| Coverage of held-out targets | 100% | 100% | 100% |
| Exported triangles across validation buildings | 59,140 | 59,140 | 59,140 |

Development used 48 western buildings, 21,820 fit sites and 10,784 withheld sites. Validation used 36 eastern buildings, 12,929 fit sites and 6,413 withheld sites. A 10 m corridor separated the eligible footprints. Each building withheld approximately one quarter of its 5 m patches and removed fit sites within 2 m of a held-out site. The grader intersected rays against reloaded GLB triangles. The confidence interval for the winner's change in building-balanced validation loss versus the released rule was −0.035 to +0.080 m, from a paired bootstrap over 16 spatial clusters. The released control had prior exposure to Berkeley through its original training experiment.

The only laser input here was the 2021 Alameda County construction flight. Its unclassified first-return surface can include vegetation over roofs. This experiment measures roof-height interpolation within the acquisition. It supplies no independent evidence for facade accuracy, vegetation discrimination, the separate landmark roof model, operational image masks, or other regions. [USGS construction flight](https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json) · [NOAA acquisition metadata](https://www.fisheries.noaa.gov/inport/item/71712) · [OpenStreetMap attribution](https://www.openstreetmap.org/copyright)

Run from the repository root with the project Python environment:

```sh
python -m worldblox.region_calibration --output research/berkeley/region-calibration
```

[profile.json](profile.json) records the area, data and generator digests, candidate programs, selection rule, per-building validation scores and promotion checks. [policy.json](policy.json) is the deployable winner of the promotion decision. For Berkeley it is the previously released program. A promoted local program carries its geographic and source scope, checked by `validate_scope(program, grid, survey.provenance)`. Refit a new profile for a new grid and suitable construction flight. The command accepts `--bounds W S E N`, `--dataset` for a compatible USGS EPT source, and `--cache`. Other providers can call `calibrate_region` with registered local ground and surface samplers, their source digests, and mapped footprints.

The eastern buildings have now been scored. A future round that changes the candidate family or thresholds in response to this report needs a newly reserved evaluation area for an independent sign-off.
