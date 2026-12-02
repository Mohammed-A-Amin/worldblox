"""Fetch the pinned camera solution and the construction photograph without the full archive."""

import hashlib
from pathlib import Path

import requests

ROOT = Path("build/giannini-views")
REV = "ba2938ee53ed123b179e1fc1b1adad58ae83c97e"
BASE = f"https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/resolve/{REV}/giannini-hall/"
FILES = {
    "images/frame_00230.jpeg": "bbd88fcb5f85baca0e88393ad7705af3a7ea63b571de31d5a156a7b442078ad9",
    "colmap/sparse/0/cameras.bin": "a67f2823fe53cd7f722ffaed17282d404a21764334644f5ddb147a15a902d0ee",
    "colmap/sparse/0/images.bin": "9fa4a6c987b64faacc33b158ed7de48e1f584f477a2685e083730e1c1ce4c2c5",
    "colmap/sparse/0/points3D.bin": "a514413a7a81891d833fa0cd3faab019d7354ebd41282d3c90a0d612b5554f44",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch():
    for key, expected in FILES.items():
        dst = ROOT / key
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            partial = dst.with_suffix(".partial")
            with requests.get(BASE + key, timeout=60, stream=True) as r:
                r.raise_for_status()
                with partial.open("wb") as target:
                    for block in r.iter_content(1024 * 1024):
                        target.write(block)
            if digest(partial) != expected:
                raise ValueError(f"Unexpected download for {key}")
            partial.replace(dst)
        if digest(dst) != expected:
            raise ValueError(f"Changed file {dst}")


if __name__ == "__main__":
    fetch()
