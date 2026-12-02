# W12 · Assisted Giannini three-bay portal

## Goal

Build one complete continuous architectural surface for the signed Giannini Hall central portal and its three observed recesses. This tests a deliberately assisted upper bound for one façade.

## Requirements and acceptance checks

One pass, no held-image feedback. Freeze construction views 230, 193 and 241; reserve frame 225 for a separate blinded evaluator. Export W06 metric and W06-toe-fitted meshes, reopen and verify structural apertures, returns, component counts and <20k triangles per part. Grade visible aperture corners/boxes and held source tracks, plus airborne coverage where it exists. Render neutral clay from the exported geometry. Exclude textures, entire building, campus and inferred fine trim.

## Constraints and assumptions

Use existing calibrated RGB images, their published joint camera solution and W06 scale/axes. The shared calibration and earlier W06 region anchoring are prior inputs. Use W06 quality-filtered tracks with ID modulo 5 unequal to zero for construction depth support only. Prior source views and geometric alignment were seen in related trials. Reserve the raw W12 corner annotations in frame 225 before any W12 fitting. Do not view its labels during construction.

## Approach and data flow

1. Inspect only the three fixed construction images. Up to 32 identified source landmarks in frame 230, and up to 24 corresponding points in each of the two peer frames. Count all points in every image, occluded/ambiguous/omitted details and previously supplied controls separately. Freeze marks before fitting. The front stone panel boundaries, recessed openings and evidence for measured backing planes take priority.
2. Convert annotated rays to local coordinates. Multi-view triangulate matched points; where fine outlines have a single observation, intersect its camera ray with a group’s measured plane. Preserve only source-visible architecture. Allow straight horizontal/vertical lines, planar wall and returns as explicit priors; disclose every interpolated or capped surface. If physical opening depth or a rear surface cannot be supported by observed evidence, leave it unfilled. No dimensions guessed from a standard door.
3. Export exact outer stone surface with holes, supported jambs/sills/reveals and any observed door/window back surfaces. Write roles and source provenance, triangle counts, toe transform and neutral clay renders. Provide the whole object as its own local asset.
4. After sealing, project the actual exported openings to the withheld view and compare to independently marked geometry with counts and any landmark-definition mismatch. Compare reopened GLB versus old sparse/flat and guarded surfaces on available held track cells in the same portal footprint. Report independent laser caveats, limits and labor, then stop.

## Decisions and tradeoffs

Full source pictures may be shared with previous research; reserve held labels specifically for W12. The structural mesh can fill textureless masonry yet bias free space wherever a two-dimensional drawing constrains an unseen return. The pilot covers one assisted portal and does not qualify as an unattended campus-wide method.

## Verification and limitations

Run constructor, reopen geometry for grading and clay, and record measured results, costs and hashes after the single frozen fit.
