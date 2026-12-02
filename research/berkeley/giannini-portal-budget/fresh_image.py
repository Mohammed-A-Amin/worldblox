"""Retrieve only the pre-declared additional evaluation frame and pin its original geometry."""

import hashlib
import sys
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "giannini-views"))
from fetch import BASE

out = Path("build/giannini-portal-budget")
path = out / "frame_00218.jpeg"
if not path.exists():
    r = requests.get(BASE + "images/" + path.name, timeout=50)
    r.raise_for_status()
    path.write_bytes(r.content)
im = Image.open(path)
im.thumbnail((1050, 698), Image.Resampling.LANCZOS)
im.save(out / "mark-218.jpg")
print(hashlib.sha256(path.read_bytes()).hexdigest(), im.size)
