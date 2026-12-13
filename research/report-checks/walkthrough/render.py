"""Render the architecture movie from its project plates and the saved Berkeley walk."""

import argparse
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ASSETS = ROOT / "report/site/assets"
HOLDOUT = ROOT / "research/transfer/san-francisco/jev-evaluation/holdout"
DOGPATCH = "0c63d4871487e4d1e2726313f6bd9f05fe8b22871f53ae58e0772737c639194b"
REFERENCE = "c2c022b09856d0d22088757cbb574d8c0054b2dc:report/site/assets/generation-walkthrough.mp4"
WIDTH, HEIGHT = 1120, 616
SIZE = (WIDTH, HEIGHT)
FPS, FRAME_COUNT, WALK_START = 25, 1256, 619
BACKGROUND, PANEL = "#121c28", "#1a2938"
WHITE, MUTED, BLUE = "#f2f6fb", "#b3c4d4", "#8cc9ff"


@lru_cache
def font(size, style="Regular"):
    family = "BuilderMono" if style == "Mono" else "BuilderSans"
    weight = "Regular" if style == "Mono" else style
    return ImageFont.truetype(str(ASSETS / f"{family}-{weight}.woff2"), size)


def plate(name):
    return Image.open(HERE / "plates" / f"{name}.webp")


def paired_view(inputs):
    im = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(im)
    source_images = ((plate("south-footprint"), plate("city-lights-footprint")) if inputs
                     else (plate("south-hall"), Image.open(ASSETS / "city-lights-north-beach.webp")))
    names = ["South Hall", "City Lights Booksellers"]
    places = ["Berkeley", "San Francisco"]
    notes = ["building=university", "shop=books"] if inputs else ["Arched masonry", "Street-level storefront"]
    for i, source in enumerate(source_images):
        x = 48 + 528 * i
        draw.text((x, 50), places[i], font=font(28), fill=MUTED)
        box = (x, 104, x + 496, 414)
        draw.rectangle(box, fill=PANEL)
        picture = ImageOps.contain(source, (496, 310), Image.Resampling.LANCZOS)
        pos = (x + (496 - picture.width) // 2, 104 + (310 - picture.height) // 2)
        im.paste(picture, pos, picture if picture.mode == "RGBA" else None)
        draw.text((x, 443), names[i], font=font(40, "SemiBold"), fill=WHITE)
        draw.text((x, 513), notes[i], font=font(27, "Mono" if inputs else "Regular"), fill=BLUE)
    return im


def recorded_case(filename):
    with (HOLDOUT / filename).open() as stream:
        return next(row for line in stream if (row := json.loads(line))["case_id"] == DOGPATCH)


def decision_view():
    building = recorded_case("blinded-inputs.jsonl")
    answer = recorded_case("placement-responses.jsonl")["response"]["answers"]["building_use"]
    im = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(im)
    draw.text((48, 41), "Dogpatch", font=font(45, "SemiBold"), fill=WHITE)
    draw.text((50, 103), "San Francisco, Dec 13 follow-up", font=font(25), fill=MUTED)
    draw.rounded_rectangle((48, 168, 496, 448), radius=8, fill=PANEL)
    scale = 6.35
    ring = building["footprint_m"]["coordinates"][0][0]
    points = [(271 + x * scale, 298 - y * scale) for x, y in ring]
    draw.polygon(points, fill="#365c7b", outline=BLUE, width=3)
    draw.line([(72, 406), (72, 416), (72 + 10 * scale, 416), (72 + 10 * scale, 406)], fill=MUTED, width=2)
    draw.text((147, 400), "10 m", font=font(20, "Mono"), fill=MUTED)
    draw.text((49, 477), f'building={building["tags"]["building"]}', font=font(29, "Mono"), fill=WHITE)
    draw.text((49, 527), f'{building["footprint_area_m2"]:,.2f} m², {building["height_m"]:g} m tall',
              font=font(25), fill=MUTED)

    logo = ImageOps.contain(plate("typesafe"), (44, 55), Image.Resampling.LANCZOS)
    im.paste(logo, (585, 46), logo)
    draw.text((636, 43), "Jev", font=font(43, "Bold"), fill=WHITE)
    draw.text((585, 108), "Building-use probabilities", font=font(27), fill=MUTED)
    bars = []
    for row, (name, value) in enumerate(sorted(answer["probabilities"].items(), key=lambda pair: -pair[1])):
        y = 174 + row * 78
        color = BLUE if name == answer["choice"] else "#8c9fb1"
        draw.text((585, y), name.capitalize(), font=font(31, "SemiBold"), fill=WHITE if row == 0 else MUTED)
        draw.text((1072, y), f"{value:.0%}", font=font(30, "Mono"), anchor="rt", fill=color)
        draw.rounded_rectangle((585, y + 46, 1072, y + 53), radius=4, fill="#2e3d4c")
        bars.append((y + 46, value, color))
    return im, bars


def ease(amount):
    u = min(1.0, max(0.0, amount))
    return u * u * (3 - 2 * u)


def reveal(a, b, fraction):
    # A broad, feathered front assembles surveyed layers on their shared camera.
    width = 0.60
    mix = (ease(fraction) * (1 + width) - SWEEP) / width
    mask = Image.fromarray((np.clip(mix, 0, 1) * 255).astype(np.uint8))
    return Image.composite(b, a, mask)


def dissolve(a, b, fraction):
    return Image.blend(a, b, ease(fraction))


# Each row gives the transition interval and the incoming image. Holds between them
# leave time to inspect each result, and the final dissolve joins the last frame to the first.
TRANSITIONS = [
    (2.36, .88, "terrain", dissolve),
    (4.85, 1.23, "roads", reveal),
    (7.74, .78, "inputs", dissolve),
    (12.64, .84, "decision", dissolve),
    (17.55, .84, "outputs", dissolve),
    (20.84, .78, "roads", dissolve),
    (21.62, 1.23, "scene", reveal),
    (24.36, .88, "game", dissolve),
    (49.72, .48, "map", dissolve),
]


def draw_bars(chart, bars, fraction):
    result = chart.copy()
    draw = ImageDraw.Draw(result)
    for y, value, color in bars:
        length = round(487 * value * ease(fraction))
        if length:
            draw.rounded_rectangle((585, y, 585 + length, y + 7), radius=4, fill=color)
    return result


def build_frame(views, chart, bars, time, game):
    def shot(key):
        if key == "game":
            return game
        if key == "decision" and time < 13.75:
            return draw_bars(chart, bars, (time - 12.65) / 1.1)
        return views[key]

    current = "map"
    for start, duration, incoming, transition in TRANSITIONS:
        if time < start:
            break
        if time < start + duration:
            return transition(shot(current), shot(incoming), (time - start) / duration)
        current = incoming
    return shot(current)


# Monotone sweep with a slight diagonal keeps the terrain registered with its completed scene.
yy, xx = np.ogrid[:HEIGHT, :WIDTH]
SWEEP = (.78 * xx / (WIDTH - 1) + .22 * yy / (HEIGHT - 1)).astype(np.float32)


def render(ffmpeg, source, output):
    views = {key: plate(key).convert("RGB") for key in ["map", "terrain", "roads", "scene"]}
    views["inputs"], views["outputs"] = paired_view(True), paired_view(False)
    chart, bars = decision_view()
    views["decision"] = draw_bars(chart, bars, 1.0)

    prefix = [ffmpeg, "-nostdin", "-loglevel", "error", "-y"]
    with subprocess.Popen(prefix + ["-ss", str(WALK_START / FPS), "-i", str(source), "-f", "rawvideo",
                                    "-pix_fmt", "rgb24", "-an", "pipe:1"], stdout=subprocess.PIPE) as decode:
        with subprocess.Popen(prefix + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
                                        "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
                                        "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-g", "50",
                                        "-movflags", "+faststart", str(output / "generation-walkthrough.mp4")],
                              stdin=subprocess.PIPE) as encode:
            game = None
            for index in range(FRAME_COUNT):
                if index == 0 or index > WALK_START:
                    data = decode.stdout.read(WIDTH * HEIGHT * 3)
                    if len(data) != WIDTH * HEIGHT * 3:
                        raise RuntimeError(f"Missing gameplay frame at {index / FPS:.2f} s")
                    game = Image.frombytes("RGB", SIZE, data)
                frame = build_frame(views, chart, bars, index / FPS, game)
                encode.stdin.write(frame.tobytes())
            encode.stdin.close()
            if encode.wait() or decode.wait():
                raise RuntimeError("ffmpeg failed to render the walkthrough.")
    views["scene"].save(output / "generation-layers.webp", quality=91, method=6)
    graph = ("fps=25/2,scale=640:352:flags=lanczos,split[a][b];"
             "[a]palettegen=max_colors=144:stats_mode=diff[p];"
             "[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run(prefix + ["-i", str(output / "generation-walkthrough.mp4"), "-filter_complex", graph,
                             "-loop", "0", str(output / "generation-layers.gif")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    parser.add_argument("--output", type=Path, default=ASSETS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        source = Path(temp) / "reference.mp4"
        with source.open("wb") as stream:
            subprocess.run(["git", "show", REFERENCE], cwd=ROOT, stdout=stream, check=True)
        render(args.ffmpeg, source, args.output)
