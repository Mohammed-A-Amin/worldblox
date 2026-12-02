"""Fetch only the images preselected in split.json and retain the bytes and source receipts in the local cache."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from PIL import Image

from worldblox.export import write_json

HERE = Path(__file__).resolve().parent
CACHE = Path(".cache/kartaview-facades")


def fetch(url, limit):
    with urlopen(
        Request(url, headers={"User-Agent": "Worldblox-UC-Berkeley-CS180/0.1"}),
        timeout=20,
    ) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("response size exceeded limit")
    return data


def retrieve(frame):
    photo = frame["id"]
    api = f"https://api.kartaview.org/2.0/photo/{photo}"
    audit = {
        "id": photo,
        "sequence": frame["sequenceId"],
        "metadata_url": api,
        "errors": [],
    }
    try:
        metadata = json.loads(fetch(api, 200_000))["result"]["data"]
        assert (metadata["id"], metadata["sequenceId"], metadata["sequenceIndex"]) == (
            photo,
            frame["sequenceId"],
            frame["sequenceIndex"],
        )
        audit["attribution"] = {
            k: (metadata.get("sequence") or {}).get(k)
            for k in ("username", "id", "userId", "obdUserId")
            if (metadata.get("sequence") or {}).get(k)
        }
    except (ValueError, KeyError, URLError, TimeoutError) as e:
        audit["errors"].append(f"metadata: {e}")
        return audit
    for key in ("imageProcUrl", "fileurlProc", "imageLthUrl"):
        url = metadata[key]
        if not url:
            continue
        try:
            data = fetch(url, 8_000_000)
            with Image.open(io.BytesIO(data)) as image:
                size = list(image.size)
                image.verify()
            digest = hashlib.sha1(data).hexdigest()
            (CACHE / (digest + ".jpg")).write_bytes(data)
            audit.update(
                {
                    "original": url,
                    "retrieved_via": key,
                    "file": photo + ".jpg",
                    "sha1": digest,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size_bytes": len(data),
                    "size_px": size,
                }
            )
            break
        except (URLError, TimeoutError, ValueError, OSError) as e:
            audit["errors"].append(f"{key}: {e}")
    return audit


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    split = json.loads((HERE / "split.json").read_text())
    frames = [
        f for s in split["sites"].values() for g in s["groups"] for f in g["frames"]
    ]
    receipt = HERE / "retrieval.json"
    previous = (
        {r["id"]: r for r in json.loads(receipt.read_bytes())["photos"]}
        if receipt.is_file()
        else {}
    )

    def cached_or_retry(frame):
        old = previous.get(frame["id"], {})
        if "sha256" in old:
            local = CACHE / (old["sha1"] + ".jpg")
            data = (
                local.read_bytes()
                if local.exists()
                else fetch(old["original"], 8_000_000)
            )
            if hashlib.sha256(data).hexdigest() != old["sha256"]:
                raise ValueError(f"Source or cached bytes changed for {old['id']}")
            if not local.exists():
                local.write_bytes(data)
            return old
        result = retrieve(frame)
        if old:
            result["prior_errors"] = old.get("prior_errors", []) + old["errors"]
        return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        audits = list(pool.map(cached_or_retry, frames))
    write_json(
        HERE / "retrieval.json",
        {
            "provider": "KartaView and its contributors",
            "terms": "https://kartaview.org/terms",
            "photos": audits,
        },
    )
    print(
        "retrieved", sum("sha256" in r for r in audits), "of", len(audits), flush=True
    )
