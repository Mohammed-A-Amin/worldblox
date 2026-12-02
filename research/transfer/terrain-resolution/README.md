# P65 terrain and building heights

The previous export used a nominal 30 m Copernicus surface model as ground. The Berkeley trial selects a 2021 USGS 1 m bare-earth DEM by bounding box, and the combined trial gives the existing roof generator above-ground observations from the cached 2021 USGS EPT survey. The England trial reads the Environment Agency's bare-earth and first-return surface mosaics by bounding box from the Rebalance Earth catalog. Materials retain the generator's defaults where their appearance is unknown. See the [Berkeley source receipt](berkeley-sources.json) and [Cambridge source receipt](cambridge-sources.json).

Run at the repository root using the project environment. The trial driver expects the P63 controls and the pinned survey caches. Output directories must be fresh.

```sh
export PYTHONPATH=.:research/transfer/terrain-resolution
python research/transfer/entrance-routes/stair_trial.py --gated --shared --full --clip-grass --distribute --dem --post-spacing 3.584 --dsm
python research/transfer/entrance-routes/stair_trial.py --cambridge --england-dem --gated --shared --full --clip-grass --distribute --dem --post-spacing 3.584 --dsm
```

Omit --dsm for the ground-only ablation. The Berkeley DEM selector currently requires a single USGS tile to cover the box and its halo. England uses a mosaic, filling ground gaps only within 2 m of a valid cell and preserving missing surface observations. Grader inputs come from the older 2018 Berkeley flight. The original vertical elevations were in EGM2008 and were compared as delivered to NAVD88 observations. The new Berkeley terrain and reference use NAVD88. Stair-climb measurements take elevation differences within each export. The site-wide error decrease should not be attributed solely to pixel size.

The roof-surface grade uses a common mask one metre inside footprints with an older above-ground return over 2 m above the 2021 bare-earth DEM. It tests the top surface at each site. A separate stricter mask requires both older surface and ground returns at the site. Building location, wall details, and roof edges require their own checks. England has a verified export and source receipt but no independent field accuracy grade in this trial. Two-times denser ground tessellation exceeded the per-mesh triangle limit during the Berkeley build. The 3.584 m nominal mesh spacing passed.
