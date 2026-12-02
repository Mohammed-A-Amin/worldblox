# Campus roof coverage

P72 uses the 400 mapped features in the 66-tile P68 reference export. Every feature enters the inventory, including pieces crossing the selected grid boundary. P70's three development sites and P71's twenty sampled sites are reported separately from the 377 remaining features. Grade the actual exported building shells. The older flight supplies a proxy for physical roof elevations wherever a planar patch can be recovered. Neither accuracy at unsampled sites nor the identity of every planar patch is known.

At the repository root, with the project environment active and the pinned raw LiDAR files available:

```sh
export PYTHONPATH=.:research/transfer/terrain-resolution:research/transfer/mapped-skylights:research/transfer/return-roofs
python research/transfer/return-roofs/campus.py
python research/transfer/entrance-routes/stair_trial.py --gated --shared --full --clip-grass --distribute --dem --post-spacing 3.584 --dsm --path-entries --skylights --mask-host --return-planes --campus-roofs --preserve-measured
```

The preparation script clips each source footprint to the grid, fits primary and evaluation cells independently and records coverage for both. The builder reads only primary cells for geometry. Each compiled polygon must have at least 20 cells and 12% area coverage. The existing surface reconstruction is used where the candidate falls through to a height prior. The comparison uses fixed cameras at Senior Hall and a mapped stairway. Run grade.py with the control and candidate folder and --campus, and campus_summary.py with the candidate folder. Run terrain-resolution/grade.py with the same folders and a separate output filename for a second check against unfiltered first-return elevations.

A follow-up tests one change after examining the six regressions. When the candidate's construction sample has no planar support within two metres, supply the original DSM to the existing roof fitter at that sample. Build with --fill-plane-gaps and run grade.py and campus_summary.py with --fillgaps. Treat this variant as exploratory because the campus regression reports motivated it. First returns can include vegetation above a roof.
