"""The stable split and original image locations for this single-facade experiment."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("build/giannini-openings")
DATA = Path("build/giannini-views")
TRAIN = (138, 184, 230, 276, 322)
AUDIT = (204, 251)


def name(i):
    return f"frame_{i:05}.jpeg"


def file(i):
    return (
        DATA / "images"
        if i in TRAIN
        else (
            OUT / "supplement"
            if (OUT / "supplement" / name(i)).exists()
            else OUT / "audit"
        )
    ) / name(i)


def read(name):
    return json.loads((HERE / name).read_bytes())


def write(name, data):
    (HERE / name).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    import requests
    from PIL import Image

    sys.path.insert(0, str(HERE.parent / "giannini-views"))
    from fetch import BASE

    receipt = {}
    for i in (*TRAIN, *AUDIT):
        p = file(i)
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            url = BASE + "images/" + name(i)
            r = requests.get(url, timeout=40)
            r.raise_for_status()
            p.write_bytes(r.content)
        photo = Image.open(p)
        assert photo.size == (3008, 2000)
        receipt[i] = {
            "path": "images/" + name(i),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "size": photo.size,
            "role": "construction" if i in TRAIN else "audit",
        }
        if i in AUDIT:
            photo.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
            photo.save(OUT / ("audit-" + str(i) + ".jpg"))
    write("views.json", receipt)
