# Architecture walkthrough

The [published video and looping GIF](../../../report/site/assets/) run for 50.24 seconds. The introduction uses stored views of the original project. The second half comes from the Berkeley walk in the presentation.

To regenerate both formats and the WebP poster, run from a full repository clone with Python, Pillow, NumPy and FFmpeg with libx264:

```sh
python research/report-checks/walkthrough/render.py
```

Pass `--output /path/to/preview` to render into a different directory, or `--ffmpeg /path/to/ffmpeg` to select an encoder. The script uses the Builder fonts in the site assets and reads the historical gameplay track with Git. The movie uses 25 frames per second, the GIF uses 12.5, and the existing chapter boundaries apply to both.

## Sources

- The campus map and the South Hall inset use the Berkeley build's saved OpenStreetMap data. Way 24024509 is South Hall. The City Lights inset uses the saved North Beach footprint, way 32858754.
- The terrain, roads and full scene are identical camera crops from the Berkeley V22 geometry render. The stair, building, foliage and pavement details visible in the assembled shot belong to that exported scene.
- The two building examples use the original South Hall model render and the published North Beach storefront image. The TypeSafe symbol is the same mark used in the report.
- The Dogpatch shot uses case `0c63d4871487e4d1e2726313f6bd9f05fe8b22871f53ae58e0772737c639194b` from the [San Francisco holdout](../../transfer/san-francisco/jev-evaluation/holdout/). Its outline, area and height come from the blinded input. The five probabilities come directly from the recorded placement response. The frame identifies this as the December 13 follow-up.
- The recording starts at frame 619 of the previously published walkthrough at commit `c2c022b09856d0d22088757cbb574d8c0054b2dc`. Its original framing and 3× presentation speed carry through. The entrance blends over the assembled campus, and the last half-second returns to the opening map for a continuous loop.
