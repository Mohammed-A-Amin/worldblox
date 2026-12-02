"""Download fixed camera and image subsets from the authors' pinned public Git and LFS objects."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import requests
from PIL import Image, ImageDraw

COMMIT = "572aadac799f2ed3b05f5a9aeb2e8e9abb7da908"
RAW = f"https://raw.githubusercontent.com/jingweim/campanile-data/{COMMIT}/"
MEDIA = f"https://media.githubusercontent.com/media/jingweim/campanile-data/{COMMIT}/"
OUT = Path("build/campanile-views")
FRAMES = [10, 40, 70, 100, 130, 160, 190, 220, 250, 280, 300]


def byte_range(url, begin, end):
    r = requests.get(url, headers={"Range": f"bytes={begin}-{end}"}, timeout=60)
    r.raise_for_status()
    if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(
        f"bytes {begin}-{end}/"
    ):
        raise ValueError("Range download unavailable")
    return r.content


class ZipRange(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        return self.position

    def read(self, n=-1):
        n = min(self.size - self.position, n if n >= 0 else self.size)
        if n <= 0:
            return b""
        data = byte_range(self.url, self.position, self.position + n - 1)
        self.position += n
        return data


def run():
    receipt = json.loads((Path(__file__).with_name("source.json")).read_bytes())
    OUT.mkdir(parents=True, exist_ok=True)
    for name, p, base in (
        ("points", "models/instant-ngp/train_colmap_sparse/0/points3D.bin", RAW),
        ("intrinsics", "models/instant-ngp/train_colmap_sparse/0/cameras.bin", RAW),
        ("images.bin", "models/instant-ngp/train_colmap_sparse/0/images.bin", MEDIA),
        ("poses", "models/instant-ngp/train_transforms.json", RAW),
        ("panorama", "extra-drone-videos/PANORAMA/DJI_0073.JPG", RAW),
    ):
        target = OUT / name
        expected = receipt["source_files"][name]["sha256"]
        if (
            target.exists()
            and hashlib.sha256(target.read_bytes()).hexdigest() == expected
        ):
            continue
        src = requests.get(RAW + p, timeout=120)
        src.raise_for_status()
        if base == MEDIA:
            expected = src.text.split("sha256:")[1].split()[0]
            if expected != receipt["source_files"][name]["sha256"]:
                raise ValueError("Release pointer does not match the recorded file")
            src = requests.get(base + p, timeout=120)
            src.raise_for_status()
            if hashlib.sha256(src.content).hexdigest() != expected:
                raise ValueError("Invalid LFS object")
        if (
            hashlib.sha256(src.content).hexdigest()
            != receipt["source_files"][name]["sha256"]
        ):
            raise ValueError("Source asset changed")
        target.write_bytes(src.content)
    p = "drone-video/images-undistorted.zip"
    expected_frames = receipt["frames"]
    missing = [
        i
        for i in FRAMES
        if not (OUT / f"{i:04d}.jpeg").exists()
        or hashlib.sha256((OUT / f"{i:04d}.jpeg").read_bytes()).hexdigest()
        != expected_frames[f"{i:04d}.jpeg"]
    ]
    if missing:
        ptr = requests.get(RAW + p, timeout=30)
        ptr.raise_for_status()
        if ptr.text.strip().splitlines() != receipt["archive_lfs_pointer"]:
            raise ValueError("Changed source frame archive")
        total = int(ptr.text.split("size ")[1])
        with zipfile.ZipFile(ZipRange(MEDIA + p, total)) as archive:
            for i in missing:
                fname = f"{i:04d}.jpeg"
                match = [
                    n
                    for n in archive.namelist()
                    if n.endswith("/" + fname) and not n.startswith("__MACOSX")
                ]
                if len(match) != 1:
                    raise ValueError(
                        f"Unexpected release names {archive.namelist()[:6]}"
                    )
                dst = OUT / fname
                raw = archive.read(match[0])
                if hashlib.sha256(raw).hexdigest() != expected_frames[fname]:
                    raise ValueError("Changed drone frame")
                dst.write_bytes(raw)
    preview = Image.new("RGB", (480 * 3, 300 * 4), "white")
    draw = ImageDraw.Draw(preview)
    for j, i in enumerate(FRAMES):
        with Image.open(OUT / f"{i:04d}.jpeg") as src:
            src.thumbnail((480, 270))
            xy = (480 * (j % 3), 300 * (j // 3))
            preview.paste(src, xy)
            draw.text((xy[0] + 5, xy[1] + 270), str(i), fill="black")
    preview.save(OUT / "contact.jpg")


if __name__ == "__main__":
    run()
