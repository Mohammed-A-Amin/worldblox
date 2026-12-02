# W09 · Can calibrated photos fill measured gaps in the Giannini entrance surface?

## Goal

Recover additional native exterior geometry in the fixed W06 entrance envelope using a wall-aligned calibrated plane sweep. Compare to W06 sparse relief, the support-matched flat and full map-flat. No change to the campus build.

## Requirements and acceptance checks

Keep every original sparse face. Add faces only in existing gaps with photometric support from at least four distinct construction views. Reopen and intersect all GLBs at every W06 held site, count actual added coverage, ≤5 cm and ≤25 cm hits, coarse independent laser, missing area, and physically premature intersections along camera rays. Check source hashes, geometric placement and triangle counts. Report all rejected and unresolved sites even if this fails.

## Constraints and assumptions

This is an assisted region chosen by W06. Keep the published shared SfM calibration, existing geographic frame and baselines. W09 geometry uses only construction point IDs modulo five unequal to zero; held track IDs and airborne comparisons are available only to the grader. Construction camera RGB is also the capture used to estimate the benchmark tracks; this is same-capture validation. No W06 or W09 grades were opened when freezing this plan. Camera coverage counts and image dimensions were inspected. Photo reuse status is unchanged.

## Approach and data flow

1. **Inputs and candidate pairs.** Use all pre-existing half-resolution images of the every-16th-frame sample. Rank pairs by count of jointly observed eligible construction tracks, restrict the angle between views to the facade-envelope center to 5–45°, require ≥40 common eligible tracks, and greedily take at most 12 pairs with no camera used in more than three. Use no site-specific camera picks.
2. **Depth evidence.** In the native W06 metric wall frame warp grayscale images to 5 cm XY grid at depths from −3 through +3 m in 5 cm increments using the source fisheye calibration. Compute 5×5-cell zero-mean normalized cross-correlation in fully visible textured patches (SD ≥3 gray units in each). Per pair keep a depth if NCC ≥0.80 and it beats all depths at least 25 cm away by ≥0.04. Require two camera-disjoint winning pairs within 10 cm and use their average depth, ranking agreements by their weaker NCC. Reject a pair if a construction track observed within 2 half-resolution source pixels gives conflicting line-of-sight depth by >0.25 m in either view, including obstruction or intrusion. Mesh only adjacent grid sites with a ≤0.20 m depth spread. Subtract the original projected triangles from new coverage, keeping their original geometry. This is a single proposed method; no grade-informed parameter search.
3. **Independent scoring.** The original W06 evaluator provides wall-normal intersections, same-capture pooled ID-0 holdout, and the original two unmodified airborne references. Count ≤5/25 cm hits per entire denominator, MAE on common/new support, and unsupported area over the whole fixed envelope. For each available construction image, use up to 100 eligible raw held tracks seen in it (sorted ID, evenly spaced), test actual camera-to-reference rays for new forward obstructions >25 cm. Preserve missing intersections separately.
4. **Verification and interpretation.** Seal the geometry and source IDs/hashes before accessing grades, reopen GLBs and verify sparse preservation. The method merits further testing only if it adds accurate held sites and acceptable new ray conflicts. Runtime, area, camera/annotation costs, geographic uncertainty and unvalidated surfaces travel with the result.

## Decisions and tradeoffs

A wall-normal depth field can model recesses, projecting shelves and tread fronts to the extent they project onto this plane. It cannot recover both back and front at the same XY, invisible regions, interiors or a full building. Pairwise agreement and sparse free-space checks favor precision over filling every hole. Use original W06 frame to keep denominators comparable. An independently refined geographic similarity can be composed uniformly for export without altering this comparison.

## Verification and limitations

Construction and grading receipts, geometry integrity checks and run commands are recorded alongside this plan after execution.
