"""Fetch exactly the four already selected KartaView frames, preferring original process geometry."""

import hashlib
import io
import json
import sys
from pathlib import Path
from urllib.error import URLError
from PIL import Image
from metadata import HERE, OUT

sys.path.append(str(HERE.parent / "kartaview-facades"))
from fetch import fetch


def main():
    bridge = "--bridge" in sys.argv
    prefix = "bridge" if bridge else "street"
    file = "bridge-split.json" if bridge else "anchored-shortlist.json"
    shortlist = json.loads((HERE / file).read_bytes())
    receipt = HERE / (prefix + "-observations.json")
    prior = (
        {r["id"]: r for r in json.loads(receipt.read_bytes())}
        if receipt.exists()
        else {}
    )
    names = {
        p["id"]: p
        for p in json.loads(
            (HERE.parent / "kartaview-facades/retrieval.json").read_bytes()
        )["photos"]
    }
    root = OUT / "street"
    root.mkdir(exist_ok=True)
    records = []
    for i, r in enumerate(shortlist["chosen"]):
        ident = r["id"]
        mp = root / (ident + ".json")
        target = root / (ident + ".jpg")
        if not mp.exists():
            mp.write_bytes(
                fetch("https://api.kartaview.org/2.0/photo/" + ident, 300000)
            )
        data = json.loads(mp.read_bytes())["result"]["data"]
        seq = data.get("sequence") or {}
        if str(data["id"]) != ident or str(data["sequenceId"]) != str(r["sequence"]):
            raise ValueError("Frame changed")
        previous = names.get(ident, {})
        old = Path(".cache/kartaview-facades") / (
            previous.get("sha1", "missing") + ".jpg"
        )
        source = previous.get("original", "cached_manifest")
        errors = []
        if not target.exists():
            if old.exists():
                raw = old.read_bytes()
                assert hashlib.sha256(raw).hexdigest() == previous["sha256"]
                target.write_bytes(raw)
            else:
                for k in ("imageProcUrl", "imageLthUrl", "fileurlProc"):
                    if not data.get(k):
                        continue
                    try:
                        raw = fetch(data[k], 20_000_000)
                        im = Image.open(io.BytesIO(raw))
                        im.verify()
                    except (ValueError, URLError, OSError, TimeoutError) as error:
                        errors.append([k, str(error)[:150]])
                        continue
                    source = k
                    target.write_bytes(raw)
                    break
        else:
            record = prior.get(ident)
            if record:
                assert (
                    hashlib.sha256(target.read_bytes()).hexdigest()
                    == record["frame_sha256"]
                )
                source = record["source"]
            elif not old.exists():
                raise ValueError("Untracked cached photo")
        if not target.exists():
            records.append({"id": ident, "errors": errors, "source_missing": True})
            continue
        raw = target.read_bytes()
        im = Image.open(io.BytesIO(raw))
        size = im.size
        ex = im.getexif()
        im.thumbnail((1000, 700), Image.Resampling.LANCZOS)
        im.save(OUT / (prefix + str(i) + ".jpg"))
        records.append(
            {
                "id": ident,
                "metadata": "https://api.kartaview.org/2.0/photo/" + ident,
                "frame_sha256": hashlib.sha256(raw).hexdigest(),
                "source": source,
                "size": size,
                "sequence": data["sequenceId"],
                "shotDate": data.get("shotDate"),
                "heading": data.get("heading"),
                "gpsAccuracy": data.get("gpsAccuracy"),
                "fieldOfView": data.get("fieldOfView"),
                "camera_or_device": seq.get("deviceName") or seq.get("device"),
                "exif_focal_mm": str(ex.get(37386)) if ex.get(37386) else None,
                "errors": errors,
            }
        )
    receipt.write_text(json.dumps(records, sort_keys=True, indent=1) + "\n")
    print([(r["id"], r.get("size"), r.get("source")) for r in records])


if __name__ == "__main__":
    main()
