<div align="center">
  <h1><img src="report/site/assets/worldblox-wordmark.webp" alt="Worldblox" width="400"></h1>
  <p><strong>Turn a real place into a Roblox world you can explore on foot.</strong></p>
  <p>
    <a href="https://worldblox-cs180.vercel.app/">Project report</a> &nbsp; | &nbsp;
    <a href="https://worldblox-cs180.vercel.app/#generation-walkthrough">Watch the demo</a> &nbsp; | &nbsp;
    <a href="#quick-start">Quick start</a> &nbsp; | &nbsp;
    <a href="BUILD.md">Build guide</a>
  </p>
  <img src="docs/media/worldblox.gif" alt="Worldblox turns map outlines into streets and buildings, then a player walks past South Hall in Roblox." width="820">
</div>

Give Worldblox a set of map coordinates. It uses OpenStreetMap and elevation data to build streets, terrain and buildings at real scale. The result is a local Roblox Studio place that you can open and play.

We built Worldblox for UC Berkeley’s CS180 course. We tested it on the Berkeley campus, along San Francisco’s waterfront and around Gangnam Station in Seoul.

## Quick start

You need Python 3.12, Git and internet access. To explore the result, install [Roblox Studio](https://create.roblox.com/).

The commands below build a small area around South Hall. Run them in a macOS or Linux shell.

```sh
git clone https://github.com/Mohammed-A-Amin/worldblox.git
cd worldblox
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m worldblox.build \
  --bounds -122.2598 37.8707 -122.2580 37.8721 \
  --roblox-native --output build/berkeley-demo
```

Open `build/berkeley-demo/Roblox Studio/Worldblox Region.rbxlx` in Studio. Press **Play** to load the scene.

To try another area, replace the four coordinates with the **west, south, east and north** bounds in decimal degrees. Choose a new output directory for each build. Worldblox caches downloaded data in `.cache/`.

The quick start uses public map and elevation data. The demos below also use local designs and, in Berkeley, laser scans and street photos. See the [build guide](BUILD.md) for those options.

## City demos

| [Berkeley, California](https://worldblox-cs180.vercel.app/#berkeley) | [Gangnam, Seoul](https://worldblox-cs180.vercel.app/#seoul) |
| :--- | :--- |
| ![A flight over the Berkeley campus and the Campanile](docs/media/berkeley.gif) | ![A street-level flight past shops and towers near Gangnam Station](docs/media/seoul.gif) |
| We used a laser survey to fit roofs and two street photos to measure South Hall’s porch. | We started with roads and station entrances, then added lane markings and window patterns for nine landmarks. |

[San Francisco](https://worldblox-cs180.vercel.app/#san-francisco) let us test how much a map tells us about a building. A bookstore tag can tell us to add a storefront. When tags were sparse, we tested whether [Jev could predict the building’s use](https://worldblox-cs180.vercel.app/#jev-results) from its shape, height and other map data.

## How it works

1. **Map the area.** We clip streets and building outlines to the selected bounds. All tiles share one coordinate system, with 0.28 meters per Roblox stud.
2. **Shape the ground.** We fit roads and paths to the terrain. Where LiDAR is available, we can use it to refine the ground and roof heights.
3. **Add street detail.** Local designs set the window spacing and materials. For [South Hall](research/berkeley/south-hall/README.md), we matched SIFT features across photos and used RANSAC to align the wall. We triangulated the porch separately to recover its depth.
4. **Export the scene.** The compiler packages meshes and textures in a Roblox place. It can also export a GLB for inspection in a 3D editor.

## How accurate were the roofs?

We compared Worldblox V22 and Arnis-Roblox with an earlier laser survey of Berkeley. Both models covered the same 807 of 1,113 test points. We calculated errors at those 807 points.

| Roof height error | Worldblox V22 | Arnis-Roblox (Insane preset) |
| :--- | ---: | ---: |
| Median | 0.18 m | 3.71 m |
| 90th percentile | 2.70 m | 10.72 m |
| Within 1 m of the survey | 75.1% | 5.3% |

Worldblox used local LiDAR to fit the roofs. The [full comparison](https://worldblox-cs180.vercel.app/#benchmark) explains how the inputs differed and where both models missed roofs.

## Repository guide

| To explore | Start here |
| --- | --- |
| Generator and tests | [Python package](worldblox/) / [Tests](tests/) / [City profiles](worldblox/data/cities/) |
| Studio export and custom regions | [Build guide](BUILD.md) / [Regional generation](research/region-to-roblox.md) |
| Experiments | [Trial results](research/TRIALS.md) / [Jev evaluation](research/transfer/san-francisco/jev-evaluation/README.md) / [Experiment archive](research/experiment-archive/README.md) |
| Project report | [PDF](report/Worldblox-Team-52.pdf) / [Edit and deploy](report/README.md) / [Report checks](research/report-checks/README.md) |
| Development notes | [Handoff](HANDOFF.md) / [Visual comparisons](WORLDBLOX.md) / [Generator skill](.agents/skills/worldblox-generator/SKILL.md) |

**Team 52** | Mohammed Amin, Rohit Raman, Pranav Subbarayan and Sun Min Kim

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). See the [build guide](BUILD.md#build-with-a-city-facade-profile) for elevation, imagery and survey sources.
